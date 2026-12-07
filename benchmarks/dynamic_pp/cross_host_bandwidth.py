# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrate 4090 bandwidth contention and measure static cross-host PP."""

import argparse
import asyncio
import contextlib
import functools
import hashlib
import json
import math
import os
import shlex
import signal
import statistics
import subprocess
import tarfile
import uuid
from pathlib import Path

from benchmarks.dynamic_pp import cross_host as host
from benchmarks.dynamic_pp.calibrate import PROFILE_ENV
from benchmarks.dynamic_pp.cross_host_profile import (
    diagnose,
    probe,
    timeline,
    workloads,
)
from benchmarks.dynamic_pp.cross_host_report import (
    best_diagnostic,
    calibration_report,
    serving_report,
)
from benchmarks.dynamic_pp.gpu_control import interrupt
from benchmarks.dynamic_pp.oracle_analysis import rows_from
from benchmarks.dynamic_pp.partition_search import (
    commit,
    has_result,
    load_json,
    locked_directory,
    start_attempt,
    write_json,
)
from benchmarks.overheads.molink_matrix import cache_capacity
from benchmarks.overheads.molink_serving import measure

WORKLOADS = {
    "W1": (128, 256, 8),
    "W2": (128, 256, 32),
    "W3": (1024, 256, 16),
    "W4": (3072, 256, 8),
    "W5": (3072, 256, 32),
    "W6": (128, 1024, 8),
    "W7": (3072, 32, 16),
}
PARTITIONS = (16, 14, 18, 12, 20, 10, 22, 8, 24)
PAIRS = {
    "primary": ("W1", "W4"),
    "extremes": ("W6", "W7"),
    "main": ("W1", "W2", "W3", "W4", "W5"),
}
FILES = (
    "benchmarks/dynamic_pp/cross_host_resources.sh",
    "benchmarks/dynamic_pp/gpu_microbench.py",
    "benchmarks/dynamic_pp/memory_stream.py",
)


def copy_rate(row):
    return statistics.median(
        b["gb_s"] for b in row["bandwidth"] if b["operation"] == "copy"
    )


def choose_settings(pilots, clients, mps=50):
    baseline = pilots[0.0]
    remaining = {duty: value for duty, value in pilots.items() if duty}
    settings = {
        "H0": {
            "mps": mps,
            "clients": clients,
            "duty": 0.0,
            "target": 1.0,
            "pilot_ratio": 1.0,
        }
    }
    for name, target in (("H3", 0.30), ("H2", 0.50), ("H1", 0.70)):
        setting = min(
            remaining, key=lambda key: abs(remaining[key] / baseline - target)
        )
        ratio = remaining.pop(setting) / baseline
        settings[name] = {
            "mps": mps,
            "clients": clients,
            "duty": setting,
            "target": target,
            "pilot_ratio": ratio,
        }
    return {name: settings[name] for name in sorted(settings)}


def clock_settings(pilot):
    modes = {
        int(path.stem.split("-")[-1]): load_json(path)
        for path in sorted(pilot.glob("mhz-*.json"))
    }
    baseline = modes[0]
    baseline_copy = copy_rate(baseline)
    baseline_gemm = large_gemm(baseline)
    controls = {}
    for request, row in modes.items():
        loaded = statistics.median(
            float(b["gpu"]["clocks.mem"]) for b in row["bandwidth"]
        )
        if loaded not in controls or request in (0, loaded):
            controls[loaded] = {
                "memory_clock_mhz": request,
                "loaded_mhz": loaded,
                "pilot_ratio": copy_rate(row) / baseline_copy,
                "pilot_gemm_retention": min(
                    rate / baseline_gemm[shape]
                    for shape, rate in large_gemm(row).items()
                ),
            }
    choices = {}
    retained = [
        setting
        for setting in controls.values()
        if setting["pilot_gemm_retention"] >= 0.8
    ]
    base = next(
        setting for setting in controls.values() if not setting["memory_clock_mhz"]
    )
    half = min(retained, key=lambda s: abs(s["pilot_ratio"] - 0.50))
    for name, target, eligible in (
        ("H0", 1.00, [base]),
        ("H1", 0.70, [s for s in retained if s["loaded_mhz"] > half["loaded_mhz"]]),
        ("H2", 0.50, [half]),
        ("H3", 0.30, [s for s in retained if s["loaded_mhz"] < half["loaded_mhz"]]),
    ):
        setting = min(eligible or [half], key=lambda s: abs(s["pilot_ratio"] - target))
        equivalent = next(
            (
                name
                for name, prior in choices.items()
                if prior["loaded_mhz"] == setting["loaded_mhz"]
            ),
            None,
        )
        choices[name] = {
            **setting,
            "target": target,
            "equivalent_to": equivalent,
        }
    return choices


def large_gemm(row):
    return {
        (g["m"], g["k"], g["n"]): g["tflops"]
        for g in row["gemm"]
        if g["m"] in (512, 1024, 2048) and g["k"] == 4096
    }


@contextlib.contextmanager
def clock_limit(args, setting, directory):
    mhz = setting.get("memory_clock_mhz")
    if not mhz:
        yield
        return
    host.wait_idle(args, (1,))
    device = host.gpu_uuid(args, 1)
    command = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--read-only",
        "--gpus",
        f"device={device}",
        "--cap-add",
        "SYS_ADMIN",
        "--entrypoint",
        "nvidia-smi",
        "molinkv1:0.4",
        "-i",
        device,
    ]
    out = start_attempt(directory / "clock-control") / "commands.log"
    persistence = host.check(
        args,
        1,
        [
            "nvidia-smi",
            "-i",
            device,
            "--query-gpu=persistence_mode",
            "--format=csv,noheader",
        ],
    )

    def control(*options):
        result = host.check(args, 1, [*command, *options])
        with out.open("a") as stream:
            stream.write(f"{shlex.join(options)}\n{result}\n")

    try:
        if persistence == "Disabled":
            control("-pm", "1")
        control("-lmc", f"{mhz},{mhz}")
        yield
    finally:
        try:
            control("-rmc")
        finally:
            if persistence == "Disabled":
                control("-pm", "0")


def sync_peer(args):
    with subprocess.Popen(
        ["tar", "-cf", "-", *FILES], cwd=host.ROOT, stdout=subprocess.PIPE
    ) as archive:
        subprocess.run(
            [
                *host.ssh(args, 1),
                shlex.join(["tar", "-xf", "-", "-C", str(host.PEER_ROOT / "runtime")]),
            ],
            stdin=archive.stdout,
            check=True,
            timeout=30,
        )
        if archive.wait():
            raise RuntimeError("Could not archive the peer benchmark scripts")


def mounts(args, directory):
    remote = (
        host.PEER_ROOT
        / "bandwidth-artifacts"
        / args.run_id
        / (directory.relative_to(args.out))
    )
    peer = remote / "rank1"
    if args.dual_4090:
        head = remote / "rank0"
        host.check(args, 1, ["mkdir", "-p", str(head), str(peer)])
    else:
        head = Path(args.overlay) / str(directory).lstrip("/")
        host.check(args, 1, ["mkdir", "-p", str(peer)])
    return head, peer


def monitor_mounts(args, directory):
    bind = mounts(args, directory)
    if args.dual_4090:
        host.check(args, 1, ["mkdir", "-p", *(str(p / "snapshots") for p in bind)])
    else:
        (directory / "snapshots").mkdir()
        host.check(args, 1, ["mkdir", "-p", str(bind[1] / "snapshots")])
    return bind


async def snapshots(args, directory, bind):
    ranks = []
    if not args.dual_4090:
        for local in sorted(
            (directory / "snapshots").glob("molink-resources-*/0.json")
        ):
            if local.exists():
                ranks.append(load_json(local))
                break
    for rank in (0, 1) if args.dual_4090 else (1,):
        name = "stage-0-monitor.log" if rank == 0 else "1.json"
        remote = await asyncio.to_thread(
            host.check,
            args,
            rank,
            [
                "sh",
                "-c",
                'if test -s "$1"; then tail -n 2 "$1"; fi',
                "sh",
                str(bind[rank] / "snapshots" / name),
            ],
        )
        for line in reversed(remote.splitlines()):
            try:
                ranks.append(json.loads(line))
                break
            except json.JSONDecodeError:
                continue
    return ranks


def collect_traces(args, run, bind, cell):
    output = run / cell
    output.mkdir()
    if not args.dual_4090 and (trace := run / "trace").exists():
        trace.rename(output / "rank0")
        trace.mkdir()
    for rank in (0, 1) if args.dual_4090 else (1,):
        remote = bind[rank] / "trace"
        archive = bind[rank] / cell
        result = host.check(
            args,
            rank,
            [
                "sh",
                "-c",
                'if test -d "$1"; then mv "$1" "$2"; mkdir "$1"; echo yes; fi',
                "sh",
                str(remote),
                str(archive),
            ],
        )
        if result == "yes":
            with subprocess.Popen(
                [
                    *host.ssh(args, rank),
                    shlex.join(["tar", "-cf", "-", "-C", str(archive), "."]),
                ],
                stdout=subprocess.PIPE,
            ) as stream:
                with tarfile.open(fileobj=stream.stdout, mode="r|") as compressed:
                    compressed.extractall(output / f"rank{rank}", filter="data")
                if stream.wait():
                    raise RuntimeError(f"Failed to collect rank {rank} CUDA timeline")
    return output


def environment(args, name, settings):
    limit = {"H4": 75, "H5": 50}.get(name, 100)
    peer_env = {"CROSSHOST_MPS_PERCENTAGE": "100"}
    if "memory_clock_mhz" not in settings:
        peer_env.update(
            CROSSHOST_STREAM_MPS=str(settings["mps"]),
            CROSSHOST_STREAM_CLIENTS=str(settings["clients"]),
            CROSSHOST_STREAM_DUTY=str(settings["duty"]),
        )
    return argparse.Namespace(
        **vars(args),
        resources=(
            {"CROSSHOST_MPS_PERCENTAGE": str(limit)},
            peer_env,
        ),
        resource_setting=settings,
    )


def hardware(args, name, unit, rank, bandwidth_only=False):
    path = unit / f"gpu{rank}.json"
    if path.exists():
        return load_json(path)
    host.wait_idle(args, (rank,))
    directory = start_attempt(unit / f"gpu{rank}")
    bind = mounts(args, directory)[rank]
    container = f"molink-bw-{uuid.uuid4().hex[:12]}"
    command = [
        host.resource_entrypoint(),
        ".venv/bin/python",
        "-m",
        "benchmarks.dynamic_pp.gpu_microbench",
        "--environment",
        name,
        "--commit",
        args.revision,
        "--output",
        "/experiment/gpu.json",
        "--rounds",
        "9" if bandwidth_only else "3",
    ]
    if bandwidth_only:
        command.append("--bandwidth-only")
    command = host.docker_command(
        args, rank, container, args.overlay, args.resources[rank], command, bind
    )
    process = host.start(
        [*host.ssh(args, rank), shlex.join(command)], directory / f"rank{rank}.log"
    )
    try:
        if process.wait(timeout=240):
            raise RuntimeError(f"GPU {rank} microbench failed in {directory}")
        artifact = directory / "gpu.json"
        if rank or args.dual_4090:
            artifact.write_text(host.check(args, rank, ["cat", str(bind / "gpu.json")]))
        result = load_json(artifact)
        expected = host.gpu_uuid(args, rank)
        if result["uuid"] != expected:
            raise RuntimeError(f"Expected {expected}, got {result['uuid']}")
        if rank == 1 and args.resource_setting.get("memory_clock_mhz"):
            loaded = statistics.median(
                float(row["gpu"]["clocks.mem"]) for row in result["bandwidth"]
            )
            if abs(loaded - args.resource_setting["loaded_mhz"]) > 30:
                raise RuntimeError(f"Unexpected measured memory frequency {loaded} MHz")
        write_json(path, result)
        print(f"{name} rank {rank}: {copy_rate(result):.1f} GB/s copy", flush=True)
        return result
    finally:
        if process.poll() is None:
            host.stop_rank(args, rank, container, process, directory)


def profile_layers(args, name, unit, *, exact_phase=None):
    cooked = unit / "transformer.json"
    extra_options = ()
    cases = None
    retained = []
    if exact_phase:
        phase_cases = [work for work in workloads() if work["phase"] == exact_phase]
        if exact_phase == "decode":
            # With a 2048-token budget every one of the 64 admitted requests
            # can advance the same 32-token chunk before the first decode step.
            extra_options = ("--long-prefill-token-threshold", "32")
            # The monitor counts the token being executed in the KV context.
            phase_cases = [
                {**work, "prompt_context": work["context"] - 1} for work in phase_cases
            ]
        else:
            # Finish all initial prompts in one batch while leaving room to
            # add the full mixed Prefill at the unchanged 2048-token budget.
            phase_cases = [
                {**work, "context": 64, "output": 128} for work in phase_cases
            ]
        previous = load_json(cooked) if cooked.exists() else []
        if previous and not args.retry_failed:
            return
        retained = [row for row in previous if row["status"] == "ok"]
        cases = [
            work
            for work in phase_cases
            if not any(r["workload"] == work for r in retained)
        ]
        if not cases:
            return
    elif cooked.exists():
        return
    host.wait_idle(args)
    directory = start_attempt(unit / "transformer")
    print(f"Profiling {name} at 16/16: {directory}", flush=True)
    bind = monitor_mounts(args, directory)
    options = argparse.Namespace(
        **vars(args),
        mode="manual",
        server_env=PROFILE_ENV,
        gpu_memory_utilization=0.90,
        server_options=("--no-async-scheduling", *extra_options),
        mounts=bind,
    )

    with host.servers(options, 16, directory, args.overlay) as url:
        write_json(directory / "smoke.json", host.smoke(url))
        capacity = cache_capacity(
            directory / "rank0.log",
            host.MODEL,
            "molink-static",
            directory / "rank1.log",
        )
        write_json(directory / "kv.json", capacity)
        result = asyncio.run(
            probe(
                url,
                host.MODEL.name,
                directory / "shapes.json",
                lambda: snapshots(args, directory, bind),
                cases=cases,
                exact=exact_phase is not None,
            )
        )
        write_json(cooked, [*retained, *result])
    print(f"{name} Llama timings saved", flush=True)


def test_environment(args, name, settings):
    runtime = environment(args, name, settings)
    unit = args.out / "calibration" / name
    if (unit / "transformer.json").exists():
        return
    with clock_limit(args, settings, unit):
        hardware(runtime, name, unit, 0)
        hardware(runtime, name, unit, 1)
        profile_layers(runtime, name, unit)


def run_cell(args, directory, cell, cfg, measure_needed):
    boundary = cfg["boundary"]
    fixed_blocks = cfg["fixed_blocks"]
    host.wait_idle(args)
    run = start_attempt(directory / f"servers-b{boundary}-blocks{fixed_blocks}")
    trial = start_attempt(cell)
    bind = monitor_mounts(args, run)
    profiler = json.dumps(
        {
            "profiler": "torch",
            "torch_profiler_dir": "/experiment/trace",
            "torch_profiler_with_stack": False,
            "torch_profiler_dump_cuda_time_total": False,
        }
    )
    options = argparse.Namespace(
        **vars(args),
        fixed_blocks=fixed_blocks,
        mode="manual",
        mounts=bind,
        server_options=("--profiler-config", profiler),
    )
    result_path = trial / "result.json"
    source = str(run.relative_to(args.out))
    status = "diagnostics retry"
    try:
        with host.servers(options, boundary, run, args.overlay) as url:
            write_json(run / "smoke.json", host.smoke(url))
            capacity = cache_capacity(
                run / "rank0.log", host.MODEL, "molink-static", run / "rank1.log"
            )
            if capacity["blocks"] != fixed_blocks:
                raise RuntimeError(f"Unexpected fixed KV capacity {capacity}")
            bench = argparse.Namespace(
                **cfg,
                diagnostics=False,
                url=url,
                request_timeout=240,
                temperature=0,
                top_k=-1,
                top_p=1,
            )
            if measure_needed:
                metrics = asyncio.run(
                    measure(bench, sample_gpu=lambda: host.samples(args))
                )
                worst = (
                    cfg["concurrency"]
                    * math.ceil((cfg["input_len"] + cfg["output_len"]) / 16)
                    + 1
                )
                reasons = []
                if not metrics["output_tokens"]:
                    reasons.append("no output tokens")
                if metrics["failed_requests"]:
                    reasons.append("failed requests")
                if metrics["preemptions"]:
                    reasons.append("KV preemption")
                if capacity["blocks"] < worst:
                    reasons.append(f"{worst} KV blocks required")
                status = "invalid" if reasons else "ok"
                write_json(
                    result_path,
                    {
                        "config": cfg,
                        "status": status,
                        "reason": ", ".join(reasons) or None,
                        "metrics": metrics,
                        "kv_capacity": capacity,
                        "server": source,
                    },
                )
                if reasons:
                    return
            try:
                diagnostics = asyncio.run(
                    diagnose(bench, functools.partial(snapshots, args, run, bind))
                )
            except Exception as error:
                diagnostics = {"status": "failed", "reason": repr(error)}
            try:
                traces = collect_traces(args, run, bind, cell.name)
                diagnostics["timeline"] = timeline(traces)
            except Exception as error:
                diagnostics["timeline_error"] = repr(error)
            diagnostics["server"] = source
            write_json(trial / "diagnostics.json", diagnostics)
    except Exception as error:
        failed = {"status": "failed", "reason": repr(error), "server": source}
        write_json(run / "failure.json", failed)
        if measure_needed and not result_path.exists():
            status = "failed"
            write_json(result_path, {"config": cfg, **failed})
        elif not (trial / "diagnostics.json").exists():
            write_json(trial / "diagnostics.json", failed)
    finally:
        print(f"{cell.name}: {status}", flush=True)


def run_cell_grid(args, names, boundaries, directory, seconds, repeats, eligible=None):
    for boundary in boundaries:
        for repeat in range(repeats):
            for name in names:
                if eligible is not None and (boundary, name) not in eligible:
                    continue
                input_len, output_len, concurrency = WORKLOADS[name]
                cfg = {
                    "name": name,
                    "input_len": input_len,
                    "output_len": output_len,
                    "concurrency": concurrency,
                    "repeat": repeat,
                    "boundary": boundary,
                    "seconds": seconds,
                    "warmup": 30,
                    "seed": 1234,
                    "fixed_blocks": 6912 if name == "W5" else 4096,
                    "model": host.MODEL.name,
                    "mode": "molink-static",
                    "slo_ttft_ms": 1500,
                    "slo_tpot_ms": 100,
                    "launcher_mode": "manual",
                    "resource_setting": args.resource_setting,
                    "commit": args.revision,
                    "resources": list(args.resources),
                }
                cell = directory / f"b{boundary}-{name}-r{repeat}"
                if not has_result(cell, cfg, args.retry_failed):
                    run_cell(args, directory, cell, cfg, measure_needed=True)
                elif args.retry_failed and any(
                    load_json(path)["status"] == "ok"
                    for path in cell.glob("attempt-*/result.json")
                ):
                    observation = best_diagnostic(cell)
                    if not (
                        observation.get("stage_timings") and observation.get("timeline")
                    ):
                        # Kineto can crash on the second capture in the same worker.
                        run_cell(args, directory, cell, cfg, measure_needed=False)


def static_search(args, name, settings):
    environment_args = environment(args, name, settings)
    directory = args.out / "serving" / name
    rounds = {
        "coarse": directory / "coarse",
        "formal": directory / "formal",
    }
    coarse = rounds["coarse"]
    run_cell_grid(environment_args, PAIRS["primary"], PARTITIONS, coarse, 60, 1)
    coarse_oracle = serving_report(coarse, PAIRS, 1, PARTITIONS)
    edges = {8: 6, 24: 26}
    primary = coarse_oracle["primary"]
    extension = set(
        edges[b] for b in primary.get("best_per_workload", {}).values() if b in edges
    )
    if primary.get("oracle_static_boundary") in edges:
        extension.add(edges[primary["oracle_static_boundary"]])
    boundaries = (*PARTITIONS, *sorted(extension))
    run_cell_grid(environment_args, PAIRS["primary"], sorted(extension), coarse, 60, 1)
    coarse_oracle = serving_report(coarse, PAIRS, 1, boundaries)
    names = PAIRS["primary"]
    diagnostic = ()
    if (coarse_oracle["primary"].get("oracle_gain") or 0) < 0.10:
        diagnostic = PAIRS["extremes"]
        run_cell_grid(environment_args, diagnostic, boundaries, coarse, 60, 1)
        coarse_oracle = serving_report(coarse, PAIRS, 1, boundaries)
    if (coarse_oracle["primary"].get("oracle_gain") or 0) >= 0.05 or (
        coarse_oracle["extremes"].get("oracle_gain") or 0
    ) >= 0.05:
        names = PAIRS["main"]
        run_cell_grid(environment_args, ("W2", "W3", "W5"), boundaries, coarse, 60, 1)
        coarse_oracle = serving_report(coarse, PAIRS, 1, boundaries)
    additional = {
        edges[b]
        for result in coarse_oracle.values()
        for b in (
            *result.get("best_per_workload", {}).values(),
            result.get("oracle_static_boundary"),
        )
        if b in edges
    } - set(boundaries)
    if additional:
        run_cell_grid(
            environment_args, (*names, *diagnostic), sorted(additional), coarse, 60, 1
        )
        boundaries += tuple(sorted(additional))
        coarse_oracle = serving_report(coarse, PAIRS, 1, boundaries)
    eligible = {
        (row["config"]["boundary"], row["config"]["name"])
        for row in rows_from(coarse)
        if row["status"] == "ok"
    }
    formal = rounds["formal"]
    run_cell_grid(environment_args, names, boundaries, formal, 180, 3, eligible)
    groups = {group: work for group, work in PAIRS.items() if set(work) <= set(names)}
    serving_report(formal, groups, 3, boundaries)


def run(args):
    args.out = args.out.resolve()
    args.revision = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", "vllm", "scripts/serve.sh"],
        cwd=host.ROOT,
        text=True,
    ).strip()
    args.run_id = hashlib.sha256(os.fsencode(args.out)).hexdigest()[:12]
    with locked_directory(args.out):
        if args.exact_shapes and not (args.out / "settings.json").is_file():
            raise ValueError("Exact-shape calibration requires an existing campaign")
        sync_peer(args)
        args.overlay = None
        if not args.dual_4090:
            args.overlay = host.check(
                args,
                0,
                [
                    "docker",
                    "inspect",
                    "--format",
                    "{{.GraphDriver.Data.MergedDir}}",
                    "zyf-molink",
                ],
            )
            if not args.overlay.startswith("/"):
                raise RuntimeError("The head workspace bind mount is unavailable")
        settings_file = args.out / "settings.json"
        if settings_file.exists():
            settings = load_json(settings_file)
            if settings["revision"] != args.revision:
                raise ValueError(
                    "The campaign revision changed. Use a new result directory"
                )
            if bool(settings.get("dual_4090")) != args.dual_4090:
                raise ValueError("The topology changed. Use a new result directory")
            settings = settings["environments"]
        elif args.clock_pilot:
            settings = clock_settings(args.clock_pilot)
        else:
            pilot = {}
            for duty in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
                path = args.out / "pilot" / f"clients{args.stream_clients}-d{duty}"
                run_args = environment(
                    args,
                    "pilot",
                    {
                        "mps": args.stream_mps,
                        "clients": args.stream_clients,
                        "duty": duty,
                    },
                )
                pilot[duty] = copy_rate(hardware(run_args, path.name, path, 1, True))
            settings = choose_settings(
                pilot,
                args.stream_clients,
                args.stream_mps,
            )
        if not settings_file.exists():
            settings.update(
                H4={**settings["H2"], "equivalent_to": None},
                H5={**settings["H3"], "equivalent_to": None},
            )
            write_json(
                settings_file,
                {
                    "revision": args.revision,
                    "experiment_revision": commit(),
                    "dual_4090": args.dual_4090,
                    "gpu_uuids": [host.gpu_uuid(args, rank) for rank in range(2)],
                    "environments": settings,
                    "workloads": WORKLOADS,
                    "oracle_time_weights": {
                        key: {w: 1 / len(v) for w in v} for key, v in PAIRS.items()
                    },
                },
            )
        try:
            if args.exact_shapes:
                calibrated = {
                    settings[name].get("equivalent_to") or name
                    for name in args.exact_shapes
                }
                for name in sorted(calibrated):
                    if not (
                        args.out / "calibration" / name / "transformer.json"
                    ).is_file():
                        raise ValueError(
                            f"{name} has no existing Transformer calibration"
                        )
                    unit = args.out / "calibration-exact" / name
                    with clock_limit(args, settings[name], unit):
                        runtime = environment(args, name, settings[name])
                        for phase in ("decode", "mixed"):
                            profile_layers(
                                runtime, name, unit / phase, exact_phase=phase
                            )
                return
            for name in ("H0", "H1", "H2", "H3"):
                if settings[name].get("equivalent_to"):
                    continue
                unit = args.out / "calibration" / name
                if not (unit / "gpu1.json").exists():
                    with clock_limit(args, settings[name], unit):
                        hardware(environment(args, name, settings[name]), name, unit, 1)
                calibration_report(args.out, settings)
            for name in ("H0", "H1", "H2", "H3"):
                if not settings[name].get("equivalent_to"):
                    test_environment(args, name, settings[name])
                calibration_report(args.out, settings)
            calibrated = calibration_report(args.out, settings)
            if not any(
                (r.get("r_stable_prefill") or 0) >= 1.30
                for r in calibrated
                if r["environment"] in ("H1", "H2", "H3")
            ):
                for name in ("H4", "H5"):
                    test_environment(args, name, settings[name])
                    calibrated = calibration_report(args.out, settings)
            candidates = sorted(
                (r for r in calibrated if r["stable_reversal"]),
                key=lambda r: (
                    r["eligible"],
                    r["estimated_layer_difference"],
                ),
                reverse=True,
            )
            selected = [r for r in candidates if r["eligible"]][:2] or candidates[:1]
            write_json(args.out / "selected.json", selected)
            for candidate in selected:
                name = candidate["environment"]
                with clock_limit(args, settings[name], args.out / "serving" / name):
                    static_search(args, name, settings[name])
        finally:
            calibration_report(args.out, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--identity", required=True, type=Path)
    parser.add_argument("--stream-clients", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--dual-4090", action="store_true")
    parser.add_argument("--clock-pilot", type=Path)
    parser.add_argument(
        "--exact-shapes",
        nargs="+",
        choices=("H0", "H1", "H2", "H3", "H4", "H5"),
        help="Measure exact Decode and Mixed batches using existing GPU settings",
    )
    parser.add_argument(
        "--stream-mps", type=int, default=50, choices=range(1, 101), metavar="PERCENT"
    )
    parser.add_argument("--api-port", type=int, default=18053)
    parser.add_argument("--local-port", type=int, default=18053)
    parser.add_argument("--master-port", type=int, default=29344)
    parser.add_argument("--load-timeout", type=float, default=480)
    parser.add_argument("--idle-timeout", type=float, default=1800)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    run(args)


if __name__ == "__main__":
    main()
