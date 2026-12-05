# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wait for both local GPUs and run the sequential heterogeneous PP campaign."""

import argparse
import asyncio
import datetime
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import aiohttp

from benchmarks.dynamic_pp.calibrate import PROFILE_ENV, layer_probe, plan_for
from benchmarks.dynamic_pp.dynamic_evaluation import (
    METHODS,
    event_summary,
    run_evaluation,
)
from benchmarks.dynamic_pp.gpu_control import inspect, interrupt, query, stop_child
from benchmarks.dynamic_pp.oracle_analysis import rows_from, summarize
from benchmarks.dynamic_pp.partition_search import (
    PARTITIONS,
    WORKLOADS,
    commit,
    common_arguments,
    current_settings,
    load_json,
    locked_directory,
    recovered,
    run_search,
    server,
    signature,
    start_attempt,
    write_json,
)
from benchmarks.dynamic_pp.pipeline_probe import run_probe
from benchmarks.dynamic_pp.summarize import save as save_summary
from benchmarks.overheads.molink_migration_check import main as check_migration
from vllm.distributed.pp_reconfigure import profile

MODULE = "benchmarks.dynamic_pp"
SHORT_LONG = (128, 2048)
COARSE_REPS = 1
FORMAL_REPS = 3
ORACLE_GATE = 0.10
GEMM_MS = (512, 1024, 2048)
PORT = 8000


def utc():
    return datetime.datetime.now(datetime.UTC).isoformat()


def checked(command, log, env=None):
    with log.open("x") as stream:
        child = subprocess.Popen(
            command,
            env=env,
            stdout=stream,
            stderr=stream,
            start_new_session=True,
        )
        try:
            status = child.wait()
        finally:
            if child.poll() is None:
                stop_child(child)
    if status:
        raise RuntimeError(f"Exit {status}. See {log}")


def cell_args(args, **kwargs):
    return argparse.Namespace(**{**vars(args), **kwargs})


def paired_microbench(args, settings, out):
    out.mkdir(parents=True, exist_ok=True)
    for joint, ranks in ((False, (0,)), (False, (1,)), (True, (0, 1))):
        children = []
        count = len(ranks)
        rendezvous = start_attempt(out / "joint-rendezvous") if joint else None
        try:
            for rank in ranks:
                suffix = f"{'joint' if joint else 'isolated'}-rank{rank}.json"
                path = out / suffix
                if path.exists():
                    continue
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": settings["gpu_uuids"][rank],
                    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(settings["limits"][rank]),
                }
                command = [
                    sys.executable,
                    "-m",
                    f"{MODULE}.gpu_microbench",
                    "--environment",
                    args.environment,
                    "--device",
                    "0",
                    "--seed",
                    str(args.seed),
                    "--output",
                    str(path),
                ]
                if joint:
                    command += ["--rendezvous", str(rendezvous), "--rank", str(rank)]
                log = start_attempt(out / suffix.removesuffix(".json")) / "command.log"
                with log.open("x") as stream:
                    child = subprocess.Popen(
                        command,
                        env=env,
                        stdout=stream,
                        stderr=stream,
                        start_new_session=True,
                    )
                children.append((child, log))
            for child, log in children:
                if child.wait():
                    raise RuntimeError(f"Microbenchmark failed: {log}")
        except BaseException:
            for child, _ in children:
                if child.poll() is None:
                    stop_child(child)
            # A partial concurrent trial does not identify a simultaneous run.
            if joint:
                for rank in ranks:
                    path = out / f"joint-rank{rank}.json"
                    if path.exists():
                        path.rename(start_attempt(out / "partial-joint") / path.name)
            raise
        if joint and 0 < len(children) < count:
            raise RuntimeError("Inconsistent simultaneous calibration output")
    rows = [load_json(out / f"joint-rank{rank}.json") for rank in range(2)]

    def rank_metrics(row):
        return {
            "uuid": row["uuid"],
            "sm": row["visible_sm_count"],
            "gemm_tflops": statistics.median(
                g["tflops"] for g in row["gemm"] if g["m"] in GEMM_MS
            ),
            "copy_gb_s": statistics.median(
                b["gb_s"] for b in row["bandwidth"] if b["operation"] == "copy"
            ),
            "memory_mib": int(row["bandwidth"][0]["gpu"]["memory.total"]),
        }

    for lock in settings["requested_clock_locks"]:
        row = rows[lock["rank"]]
        key = {"mem": "clocks.mem", "sm": "clocks.sm"}[lock["kind"]]
        observed = [float(r["gpu"][key]) for r in (*row["gemm"], *row["bandwidth"])]
        if abs(statistics.median(observed) - lock["mhz"]) > 25:
            raise RuntimeError(f"Calibration clock lock outside tolerance: {lock}")
    return [rank_metrics(row) for row in rows]


def calibrate(args, settings):
    root = args.output_dir
    out = root / "microbenchmark" / args.environment
    result = out / "summary.json"
    if result.exists() and (
        load_json(result)["status"] == "ok" or not args.retry_failed
    ):
        return load_json(result)
    try:
        metrics = paired_microbench(args, settings, out)
        directory = start_attempt(out / "transformer")
        bench = cell_args(args, fixed_blocks=None)
        with server(bench, settings, 16, "manual", directory, PROFILE_ENV) as info:
            calibrated = asyncio.run(
                layer_probe(info[0], args.model.name, directory / "shapes.json")
            )
        recovered(settings)
        row = {**calibrated, "settings": settings, "gpu": metrics}
        write_json(directory / "shapes.json", row)
    except (RuntimeError, OSError, ValueError) as error:
        row = {"status": "failed", "reason": repr(error)}
    if result.exists():
        result.rename(start_attempt(out / "prior") / result.name)
    write_json(result, row)
    if row["status"] == "failed":
        raise RuntimeError(row["reason"])
    return row


def do_search(args, settings, directory, **kwargs):
    bench = cell_args(args, output_dir=directory, **kwargs)
    run_search(bench, settings)
    return list(rows_from(directory))


def ratio_summary(rows):
    if not rows:
        return {}
    result = {}
    for length, mode in product(
        SHORT_LONG,
        ("native", "native-matched", "molink-static", "monitor-only", "observe"),
    ):
        samples = [
            r["metrics"]["output_tokens_per_s"]
            for r in rows
            if r["status"] == "ok"
            and r["config"]["input_len"] == length
            and r["config"]["mode"] == mode
        ]
        if samples:
            result.setdefault(length, {})[mode] = {
                "mean": statistics.fmean(samples),
                "std": statistics.stdev(samples) if len(samples) > 1 else None,
                "values": samples,
            }
    for modes in result.values():
        for field, sub, total in (
            ("config_loss", "native-matched", "native"),
            ("runtime_loss", "molink-static", "native-matched"),
            ("monitor_loss", "monitor-only", "molink-static"),
            ("observe_loss", "observe", "monitor-only"),
        ):
            if sub in modes and total in modes:
                modes[field] = 1 - modes[sub]["mean"] / modes[total]["mean"]
    return result


def existing_profile(args, settings, location):
    source = location / "profile.json"
    match = signature(args, settings, profile_plan=args.plan)
    provenance = location / "provenance.json"
    if source.exists() and provenance.exists():
        if load_json(provenance)["config"] != match:
            raise ValueError(f"Existing profile provenance differs: {location}")
        return source
    directory = start_attempt(location / "server")
    network = directory / "network.json"
    checked(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            "2",
            "-m",
            f"{MODULE}.calibrate",
            "--output",
            str(network),
        ],
        directory / "network.log",
        {**os.environ, "VLLM_BATCH_INVARIANT": "1"},
    )
    cfg = directory / "plan.json"
    write_json(cfg, args.plan)
    with server(args, settings, 16, "manual", directory, PROFILE_ENV) as info:
        url, capacity = info
        asyncio.run(
            profile.run(
                argparse.Namespace(
                    url=url,
                    out=str(directory),
                    model=str(args.model.resolve()),
                    stack=2,
                    alpha=0.2,
                    force=False,
                    config=str(cfg),
                )
            )
        )
    recovered(settings)
    write_json(
        location / "provenance.json",
        {
            "config": match,
            "kv_capacity": capacity,
            "runtime": settings["commit"],
            "rank_resources": load_json(directory / "workers.json"),
            "calibration_source": str(directory),
            "layer_and_migration_timing": event_summary(directory),
            "measured_dram": load_json(
                args.output_dir / "microbenchmark" / args.environment / "summary.json"
            ).get("gpu"),
        },
    )
    write_json(location / "network.json", load_json(network))
    write_json(source, load_json(directory / "profile.json"))
    return source


def diagnostics(args, settings, root, fixed_blocks):
    from benchmarks.overheads.molink_serving import measure

    for mode in ("native-matched", "molink-static"):
        directory = start_attempt(root / mode)
        with server(
            cell_args(args, fixed_blocks=fixed_blocks),
            settings,
            16,
            mode,
            directory,
            {"VLLM_PP_RECONFIGURE_DIAGNOSTICS": "1"},
        ) as info:
            result = asyncio.run(
                measure(
                    cell_args(
                        args,
                        url=info[0],
                        model=args.model.name,
                        input_len=128,
                        output_len=256,
                        concurrency=8,
                        seconds=15,
                        warmup=5,
                        diagnostics=True,
                        temperature=0,
                        top_k=-1,
                        top_p=1,
                    )
                )
            )
            before = result["diagnostics_before"]
            after = result["diagnostics_after"]
            counters = {}
            for key in ("generation_full_scans", "generation_payload_bytes"):
                counters[key] = after["scheduler"].get(key, 0) - before[
                    "scheduler"
                ].get(key, 0)
            for old, new in zip(before["workers"], after["workers"]):
                for key in (
                    "migration_mutex_acquisitions",
                    "migration_event_synchronizations",
                    "migration_handle_waits",
                ):
                    counters[f"rank{new['stage']}_{key}"] = new.get(key, 0) - old.get(
                        key, 0
                    )
            write_json(
                directory / "diagnostic.json",
                {
                    "diagnostics": result,
                    "idle_counter_deltas": counters,
                    "idle_passed": all(value == 0 for value in counters.values()),
                },
            )
        recovered(settings)


def overhead(args, settings):
    root = args.output_dir / "runtime_overhead"
    # Probe each mode's uncapped blocks on the actual model before choosing a
    # matched block count. A failed Native startup remains visible in the probe.
    rows = do_search(
        args,
        settings,
        root / "capacity_probe",
        modes=("native", "native-matched", "molink-static"),
        partitions=(16,),
        input_lengths=(128,),
        concurrencies=(8,),
        repeats=1,
        warmup=5,
        duration=10,
        fixed_blocks=None,
    )
    capacities = [r["kv_capacity"]["blocks"] for r in rows if r["status"] == "ok"]
    block_count = min([6144, *capacities]) if capacities else None
    if block_count is not None and block_count < 4609:
        block_count = None
    write_json(
        root / "capacity.json", {"observed": capacities, "fixed_blocks": block_count}
    )
    for policy, blocks in (("fixed_budget", None), ("fixed_blocks", block_count)):
        if policy == "fixed_blocks" and blocks is None:
            continue
        path = root / policy
        kwargs = dict(
            partitions=(16,),
            input_lengths=SHORT_LONG,
            concurrencies=(32,),
            repeats=FORMAL_REPS,
            duration=120,
            warmup=30,
            fixed_blocks=blocks,
        )
        do_search(
            args,
            settings,
            path,
            modes=("native", "native-matched", "molink-static"),
            **kwargs,
        )
        do_search(args, settings, path, modes=("monitor-only",), **kwargs)
        try:
            prof_args = cell_args(
                args, fixed_blocks=blocks, plan=plan_for((12, 16, 20))
            )
            prof = existing_profile(
                prof_args,
                settings,
                args.output_dir / "profiles" / args.environment / policy,
            )
            do_search(args, settings, path, modes=("observe",), profile=prof, **kwargs)
        except (RuntimeError, ValueError, OSError) as error:
            write_json(path / "observe-error.json", {"error": repr(error)})
        write_json(path / "summary.json", ratio_summary(list(rows_from(path))))
    diagnostic = root / "diagnostics"
    if not diagnostic.exists():
        diagnostics(args, settings, diagnostic, block_count)


def oracle(args, source, tag, lengths, concurrency, repeats):
    weights = dict.fromkeys(lengths, 1 / len(lengths))
    return summarize(
        source,
        args.output_dir / "oracle" / args.environment / f"{tag}-c{concurrency}",
        lengths,
        weights,
        concurrency,
        repeats,
    )


def coarse(args, settings):
    path = args.output_dir / "partition_search" / "coarse" / args.environment
    parts = (14, 16, 18) if args.environment == "H0" else PARTITIONS
    kwargs = dict(
        fixed_blocks=None,
        repeats=COARSE_REPS,
        duration=60,
        warmup=30,
        input_lengths=SHORT_LONG,
        modes=("molink-static",),
    )
    rows = do_search(
        args, settings, path, partitions=parts, concurrencies=(16,), **kwargs
    )
    oracle(args, path, "coarse", SHORT_LONG, 16, COARSE_REPS)
    check = do_search(
        args, settings, path, partitions=(16,), concurrencies=(32,), **kwargs
    )
    base = {
        r["config"]["input_len"]: r["metrics"]["output_tokens_per_s"]
        for r in rows
        if r["status"] == "ok"
        and r["config"]["boundary"] == 16
        and r["config"]["concurrency"] == 16
    }
    increased = any(
        r["status"] == "ok"
        and r["config"]["concurrency"] == 32
        and r["metrics"]["output_tokens_per_s"]
        > 1.05 * base.get(r["config"]["input_len"], 0)
        for r in check
    )
    if increased:
        do_search(args, settings, path, partitions=parts, concurrencies=(32,), **kwargs)
    selected = 32 if increased else 16
    oracle(args, path, "coarse", SHORT_LONG, selected, COARSE_REPS)
    write_json(path / "concurrency.json", {"selected": selected})
    return selected


def refined(args, settings):
    root = args.output_dir
    tag = root / "partition_search" / "coarse" / args.environment
    selected = load_json(tag / "concurrency.json")["selected"]
    source = root / "oracle" / args.environment / f"coarse-c{selected}" / "summary.json"
    preliminary = load_json(source)
    boundaries = set(PARTITIONS)
    if preliminary["status"] == "ok":
        optima = set(preliminary["best_per_workload"].values())
        if min(optima) == min(PARTITIONS):
            boundaries.update((6, 8))
        if max(optima) == max(PARTITIONS):
            boundaries.update((24, 26))
    path = root / "partition_search" / "refined" / args.environment
    do_search(
        args,
        settings,
        path,
        fixed_blocks=None,
        repeats=FORMAL_REPS,
        duration=120,
        warmup=30,
        input_lengths=WORKLOADS,
        modes=("molink-static",),
        partitions=tuple(sorted(boundaries)),
        concurrencies=(8, 16, 32, 64),
    )
    for concurrency, lengths in product((8, 16, 32, 64), (WORKLOADS, SHORT_LONG)):
        label = "refined" if lengths == WORKLOADS else "refined-pure"
        oracle(args, path, label, lengths, concurrency, FORMAL_REPS)


async def rollback_probe(url, model):
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=240)
    ) as session:
        control = profile.HTTPController(session, url)
        control.model_name = model
        try:
            await control.reconfigure(12)
        except RuntimeError as error:
            if "rolled_back_and_resumed" not in str(error):
                raise
        else:
            raise RuntimeError("Expected injected background migration failure")
        state = await control.state()
        if state["boundary"] != 16 or state["paused"]:
            raise RuntimeError(
                f"Rollback did not restore the original execution state: {state}"
            )
        await profile.generate(control, 8, 128, 64)
        return await control.reconfigure(12)


def validate(args, settings, boundaries):
    out = args.output_dir / "migration_validation" / args.environment
    status = out / "passed.json"
    if status.exists():
        return
    common = ("VLLM_PP_RECONFIGURE_DIAGNOSTICS", "1")
    directory = start_attempt(out / "rollback")
    extra = dict((common, ("MOLINK_EXPERIMENT_FAIL_PROGRESS_ONCE", "1")))
    with server(args, settings, 16, "manual", directory, extra) as info:
        row = asyncio.run(rollback_probe(info[0], args.model.name))
        assert row["status"] == "resumed"
        write_json(directory / "verified.json", row)
    recovered(settings)
    for pressure in (False, True):
        bench = cell_args(args, fixed_blocks=5120 if pressure else None)
        directory = start_attempt(
            out / ("high-pressure" if pressure else "bidirectional")
        )
        with server(bench, settings, 16, "manual", directory, dict((common,))) as info:
            if pressure:
                workloads = [(2048, None, 32, True)]
            else:
                workloads = list(
                    product((128, 2048), (None,), (8, 16, 32), (False, True))
                )
                workloads.extend(
                    (128, 2048, c, gate)
                    for c, gate in product((8, 16, 32), (False, True))
                )
            for input_len, mixed, concurrency, gate in workloads:
                loaded = [20, 16] if not pressure else [12, 16]
                if not pressure:
                    loaded = list(dict.fromkeys([*loaded, *boundaries, 16]))
                    if loaded[-1] != 16:
                        loaded.append(16)
                repeat = argparse.Namespace(
                    url=info[0],
                    model=args.model.name,
                    input_len=input_len,
                    mixed_input_len=mixed,
                    output_len=256,
                    concurrency=concurrency,
                    empty_boundaries=[12, 16],
                    loaded_boundaries=loaded,
                    resize=not pressure,
                    gate=gate,
                    diagnostics=True,
                )
                # The existing checker prints all migration events and the idle counter
                # assertions. Campaign stdout is persisted per controller attempt.
                print(f"Migration correctness: {vars(repeat)}", flush=True)
                asyncio.run(check_migration(repeat))
        recovered(settings)
    write_json(
        status, {"status": "passed", "timestamp": utc(), "boundaries": boundaries}
    )


def make_serving_choices(args, settings, reference):
    root = args.output_dir
    summary = load_json(root / "microbenchmark" / args.environment / "summary.json")
    rates = summary["gpu"]
    feasible = reference["feasible_boundaries"]
    gemm = [r["gemm_tflops"] for r in rates]
    memory = [r["copy_gb_s"] for r in rates]
    gemm_time = [max(gemm) / value for value in gemm]
    bw_time = [max(memory) / value for value in memory]
    combined = [(c + m) / 2 for c, m in zip(gemm_time, bw_time)]
    compute = min(
        feasible, key=lambda b: max(b * gemm_time[0], (32 - b) * gemm_time[1])
    )
    compute_memory = min(
        feasible, key=lambda b: max(b * combined[0], (32 - b) * combined[1])
    )
    return {
        "default": 16,
        "compute": compute,
        "compute_memory": compute_memory,
        "best": reference["oracle_static_boundary"],
    }


def design(args, settings):
    root = args.output_dir
    source = (
        root / "partition_search" / "coarse" / args.environment / "concurrency.json"
    )
    concurrency = load_json(source)["selected"]
    reference = {
        label: load_json(
            root
            / "oracle"
            / args.environment
            / f"{label}-c{concurrency}"
            / "summary.json"
        )
        for label in ("refined", "refined-pure")
    }
    if any(row["status"] != "ok" for row in reference.values()):
        raise RuntimeError("Refined results contain no complete candidate matrix")
    config = {
        "concurrency": concurrency,
        "reference": reference,
        "boundaries": make_serving_choices(args, settings, reference["refined"]),
        "open_rates": [
            load * min(reference["refined-pure"]["best_rates"].values()) / 256
            for load in (0.35, 0.65, 0.90)
        ],
    }
    return config


def dynamic_args(
    args,
    path,
    trace,
    methods,
    *,
    period,
    concurrency=None,
    rate=None,
    repeats=FORMAL_REPS,
    profile_path=None,
):
    return cell_args(
        args,
        output_dir=path,
        trace=trace,
        methods=methods,
        period=period,
        duration=period * {"calibration": 2, "mixed": 6}.get(trace, 4),
        concurrency=concurrency,
        rate=rate,
        repeats=repeats,
        profile=profile_path,
        fixed_blocks=None,
        warmup=30,
    )


def prepare(args, settings):
    root = args.output_dir
    destination = root / "dynamic_evaluation" / args.environment
    result = design(args, settings)
    reference = result["reference"]["refined-pure"]
    run_probe(
        cell_args(args, fixed_blocks=None),
        settings,
        {
            16,
            reference["oracle_static_boundary"],
            *reference["best_per_workload"].values(),
        },
        result["concurrency"],
        root / "partition_search" / "diagnostics" / args.environment,
    )
    if reference["oracle_gain"] < ORACLE_GATE:
        write_json(
            destination / "gate.json",
            {
                "status": "oracle_below_threshold",
                "gain": reference["oracle_gain"],
                "boundary_difference": reference["boundary_difference"],
                "cross_workload_loss": reference["cross_workload_loss"],
            },
        )
        return
    profile_location = root / "profiles" / args.environment / "fixed_budget"
    optima = sorted(set(reference["best_per_workload"].values()))
    prof = existing_profile(
        cell_args(args, fixed_blocks=None, plan=plan_for(optima)),
        settings,
        profile_location,
    )
    validate(args, settings, optima)
    candidates = {}
    boundaries = result["boundaries"]
    for boundary in reference["feasible_boundaries"]:
        directory = destination / "best_static_calibration" / f"boundary-{boundary}"
        bench = dynamic_args(
            args,
            directory,
            "calibration",
            ("best-static",),
            period=60,
            concurrency=result["concurrency"],
            repeats=1,
        )
        bench.seed += 10000
        run_evaluation(bench, settings, {**boundaries, "best": boundary})
        for row in rows_from(directory):
            if row["status"] == "ok":
                candidates[boundary] = row["metrics"]["summary"]["output_tokens_per_s"]
    if len(candidates) != len(reference["feasible_boundaries"]):
        raise RuntimeError(
            "Independent Best Static trace did not cover all feasible splits"
        )
    boundaries["best"] = max(candidates, key=candidates.__getitem__)
    result.update(calibration_trace_rates=candidates, profile=str(prof.resolve()))
    write_json(destination / "design.json", result)
    pilot_dir = destination / "pilot"
    pilot = dynamic_args(
        args,
        pilot_dir,
        "pure",
        ("best-static", "dynamic-naive", "molink-full"),
        period=60,
        concurrency=result["concurrency"],
        repeats=1,
        profile_path=prof,
    )
    run_evaluation(pilot, settings, boundaries)
    pilot_rows = list(rows_from(pilot_dir))
    if len(pilot_rows) != 3 or any(row["status"] != "ok" for row in pilot_rows):
        raise RuntimeError("Dynamic pilot failed. See the preserved pilot results")
    write_json(destination / "gate.json", {"status": "ready", "timestamp": utc()})


def formal(args, settings):
    root = args.output_dir / "dynamic_evaluation" / args.environment
    if load_json(root / "gate.json")["status"] != "ready":
        return
    design = load_json(root / "design.json")
    concurrency = design["concurrency"]
    prof = Path(design["profile"])
    methods = tuple(METHODS)
    for trace in ("pure", "mixed"):
        bench = dynamic_args(
            args,
            root / "closed_loop" / trace,
            trace,
            methods,
            period=300,
            concurrency=concurrency,
            profile_path=prof,
        )
        run_evaluation(bench, settings, design["boundaries"])
        for load, rate in zip(
            ("low", "medium", "near-saturation"), design["open_rates"]
        ):
            bench = dynamic_args(
                args,
                root / "open_loop" / trace / load,
                trace,
                methods,
                period=300,
                rate=rate,
                profile_path=prof,
            )
            run_evaluation(bench, settings, design["boundaries"])
    for trace, period in (("pure", 60), ("pure", 180), ("stable", 300)):
        bench = dynamic_args(
            args,
            root / "robustness" / f"{trace}-{period}",
            trace,
            ("best-static", "dynamic-naive", "molink-full"),
            period=period,
            concurrency=concurrency,
            profile_path=prof,
        )
        run_evaluation(bench, settings, design["boundaries"])


STAGES = {
    "calibrate": calibrate,
    "overhead": overhead,
    "coarse": coarse,
    "refined": refined,
    "prepare": prepare,
    "formal": formal,
}


def wait_for_idle(poll_seconds, samples):
    count = 0
    while count < samples:
        processes = query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
        if processes:
            count = 0
            statuses = ", ".join(f"{p['gpu_uuid']} PID {p['pid']}" for p in processes)
            print(f"{utc()} waiting for idle GPUs. {statuses}", flush=True)
        else:
            count += 1
        if count < samples:
            time.sleep(poll_seconds)


def stage(args, environment, name):
    root = args.output_dir
    path = root / "logs" / f"{environment}-{name}"
    completed = path / "completed.json"
    if completed.exists() and not args.retry_failed:
        return True
    directory = start_attempt(path)
    wait_for_idle(args.poll_seconds, args.idle_samples)
    state = root / "hardware" / environment / f"{name}-{directory.name}"
    command = [
        sys.executable,
        "-m",
        f"{MODULE}.gpu_control",
        "apply",
        "--environment",
        environment,
        "--state-dir",
        str(state),
        "--default-clocks",
        "--",
        sys.executable,
        "-m",
        f"{MODULE}.campaign",
        "--inside",
        name,
        "--environment",
        environment,
        "--model",
        str(args.model.resolve()),
        "--output-dir",
        str(root),
        "--port",
        str(args.port),
        "--seed",
        str(args.seed),
        "--slo-ttft-ms",
        str(args.slo_ttft_ms),
        "--slo-tpot-ms",
        str(args.slo_tpot_ms),
        "--request-timeout",
        str(args.request_timeout),
        "--load-timeout",
        str(args.load_timeout),
    ]
    if args.retry_failed:
        command.append("--retry-failed")
    if args.shm_dir:
        command = ["proot", "-b", f"{args.shm_dir.resolve()}:/dev/shm", *command]
    print(f"{utc()} {environment} {name} -> {directory / 'command.log'}", flush=True)
    write_json(directory / "command.json", {"command": shlex.join(command)})
    try:
        checked(command, directory / "command.log")
    except RuntimeError as error:
        write_json(
            directory / "failure.json", {"reason": str(error), "timestamp": utc()}
        )
        save_summary(root)
        return False
    write_json(
        completed, {"timestamp": utc(), "commit": commit(), "log": str(directory)}
    )
    save_summary(root)
    return True


def complement(row):
    samples = row.get("ratio_samples", {})
    return row.get("status") == "ok" and all(
        len(samples.get(phase, ())) >= minimum
        and sum(value > 1 for value in samples[phase]) >= 0.75 * len(samples[phase])
        for phase, minimum in (("prefill", 3), ("decode", 9))
    )


@contextmanager
def pid_file(root):
    pid = root / "campaign.pid"
    pid.write_text(f"{os.getpid()}\n")
    try:
        yield
    finally:
        pid.unlink(missing_ok=True)


def campaign(args):
    root = args.output_dir
    with locked_directory(root), pid_file(root):
        meta = root / "campaign.json"
        initial = {
            "commit": commit(),
            "model": str(args.model.resolve()),
            "seed": args.seed,
            "slo_ttft_ms": args.slo_ttft_ms,
            "slo_tpot_ms": args.slo_tpot_ms,
            "shm_dir": str(args.shm_dir) if args.shm_dir else None,
            "port": args.port,
        }
        if meta.exists() and load_json(meta) != initial:
            raise ValueError(
                "Campaign configuration changed. Choose a new --output-dir"
            )
        write_json(meta, initial)
        save_summary(root)
        wait_for_idle(args.poll_seconds, args.idle_samples)
        initial_path = root / "hardware" / "campaign_initial.json"
        if not initial_path.exists():
            write_json(initial_path, inspect())
        candidates = ["H0", "H1", "H2", "H3"]
        calibration = {}

        def collect(environment):
            if stage(args, environment, "calibrate"):
                source = root / "microbenchmark" / environment / "summary.json"
                calibration[environment] = load_json(source)

        for environment in candidates:
            collect(environment)
        if not any(complement(calibration.get(env, {})) for env in ("H2", "H3")):
            candidates += ["H4", "H2-stream", "H3-stream"]
            for environment in candidates[4:]:
                collect(environment)
            if not any(complement(calibration.get(env, {})) for env in candidates[2:]):
                candidates.append("H4-stream")
                collect("H4-stream")
        write_json(
            root / "hardware" / "qualification.json",
            {
                env: {
                    "status": calibration.get(env, {}).get("status", "failed"),
                    "complement": complement(calibration.get(env, {})),
                    "r_prefill": calibration.get(env, {}).get("r_prefill"),
                    "r_decode": calibration.get(env, {}).get("r_decode"),
                }
                for env in candidates
            },
        )
        if calibration.get("H0", {}).get("status") == "ok":
            stage(args, "H0", "overhead")
        coarse_results = {}
        for environment in (
            "H3",
            "H2",
            "H4",
            "H3-stream",
            "H2-stream",
            "H4-stream",
            "H1",
            "H0",
        ):
            row = calibration.get(environment, {})
            if row.get("status") != "ok":
                continue
            if "-stream" in environment and not complement(row):
                continue
            if stage(args, environment, "coarse"):
                source = (
                    root
                    / "partition_search"
                    / "coarse"
                    / environment
                    / "concurrency.json"
                )
                concurrency = load_json(source)["selected"]
                coarse_results[environment] = load_json(
                    root
                    / "oracle"
                    / environment
                    / f"coarse-c{concurrency}"
                    / "summary.json"
                )
        eligible = {
            env: row["oracle_gain"]
            for env, row in coarse_results.items()
            if env not in ("H0", "H1")
            and complement(calibration[env])
            and row["status"] == "ok"
        }
        write_json(
            root / "oracle" / "selection.json",
            {
                "eligible": eligible,
                "coarse": coarse_results,
                "selected": max(eligible, key=eligible.__getitem__)
                if eligible
                else None,
            },
        )
        if eligible:
            chosen = max(eligible, key=eligible.__getitem__)
            if stage(args, chosen, "refined") and stage(args, chosen, "prepare"):
                gate = root / "dynamic_evaluation" / chosen / "gate.json"
                if gate.exists() and load_json(gate)["status"] == "ready":
                    stage(args, chosen, "formal")
        save_summary(root)
        if not any(row["status"] == "ok" for row in coarse_results.values()):
            raise RuntimeError(
                f"No usable static serving results. See the stage logs in {root}"
            )
        print(
            f"{utc()} campaign finished. See stage logs and summaries in {root}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser, default_environment="H0")
    parser.set_defaults(port=PORT)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--idle-samples", type=int, default=3)
    parser.add_argument("--inside", choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.poll_seconds <= 0 or args.idle_samples < 1:
        parser.error("Idle confirmation settings must be positive")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    os.environ.setdefault("NCCL_BUFFSIZE", "1048576")
    os.environ.setdefault("NCCL_SHM_DISABLE", "0")
    os.environ.setdefault("VLLM_MQ_MAX_CHUNK_BYTES_MB", "1")
    if args.inside:
        STAGES[args.inside](args, current_settings(args.environment))
    else:
        campaign(args)


if __name__ == "__main__":
    main()
