# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run resumable static serving measurements under an active GPU controller."""

import argparse
import asyncio
import datetime
import fcntl
import itertools
import json
import math
import os
import random
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from benchmarks.dynamic_pp.gpu_control import interrupt, verify
from benchmarks.overheads.molink_matrix import cache_capacity, serve
from benchmarks.overheads.molink_serving import measure

WORKLOADS = (128, 256, 1024, 2048)
PARTITIONS = (10, 12, 14, 16, 18, 20, 22)
MODES = ("native", "native-matched", "molink-static", "monitor-only", "observe")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, default=str)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_json(path):
    return json.loads(path.read_text())


def commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def current_settings(environment):
    settings = load_json(Path(os.environ["MOLINK_EXPERIMENT_STATE"]))
    if environment != settings["environment"] or commit() != settings["commit"]:
        raise ValueError(
            "Active GPU controller is for a different environment or commit"
        )
    return settings


def signature(args, settings, **extra):
    return {
        "commit": settings["commit"],
        "environment": settings["environment"],
        "gpu_uuids": settings["gpu_uuids"],
        "limits": settings["limits"],
        "clock_locks": settings["requested_clock_locks"],
        "background": settings.get("background"),
        "model": str(args.model.resolve()),
        "max_num_seqs": getattr(args, "max_num_seqs", 64),
        "block_size": 16,
        "stack": 2,
        "max_model_len": 4096,
        "max_batched_tokens": 2048,
        "dtype": "bfloat16",
        "tp": 1,
        "pp": 2,
        "gpu_memory_utilization": 0.8,
        "prefix_caching": False,
        "chunked_prefill": True,
        "temperature": 0,
        "ignore_eos": True,
        "seed": args.seed,
        "fixed_blocks": args.fixed_blocks,
        "output_len": args.output_length,
        "warmup": args.warmup,
        "seconds": args.duration,
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "request_timeout": args.request_timeout,
        "link_environment": {
            k: v
            for k, v in os.environ.items()
            if k.startswith("NCCL_")
            or k in ("VLLM_MQ_MAX_CHUNK_BYTES_MB", "LD_PRELOAD")
        },
        **extra,
    }


@contextmanager
def locked_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def start_attempt(path):
    index = 0
    while (attempt := path / f"attempt-{index:03}").exists():
        index += 1
    attempt.mkdir(parents=True)
    return attempt


def has_result(path, expected, retry_failed):
    for result in sorted(path.glob("attempt-*/result.json"), reverse=True):
        row = load_json(result)
        if row["config"] != expected:
            raise ValueError(
                f"Resume configuration changed for {result}. "
                "Use a new output directory."
            )
        if row["status"] == "ok" or (
            row["status"] != "interrupted" and not retry_failed
        ):
            return True
    return False


@contextmanager
def server(args, settings, boundary, mode, directory, extra=None, profiler=None):
    env = {
        **os.environ,
        "MOLINK_MODE": mode,
        "MOLINK_PORT": str(args.port),
        "VLLM_PP_LAYER_PARTITION": f"{boundary},{32 - boundary}",
        "VLLM_PP_RECONFIGURE_STACK_SIZE": "2",
        "VLLM_PP_RECONFIGURE_KV_TRANSPORT": "pp",
        "VLLM_PP_RECONFIGURE_LOG_DIR": str((directory / "migration").resolve()),
        "VLLM_PP_RECONFIGURE_DIAGNOSTICS": "0",
        "VLLM_PP_ADAPTIVE_LOG_DIR": str((directory / "adaptive").resolve()),
        "HETVLLM_RESOURCE_MONITOR_LOG": str((directory / "monitor").resolve()),
        "MOLINK_RUNNER_V2": "1",
        "MOLINK_BATCH_INVARIANT": "1",
        "MOLINK_FLASHINFER_SAMPLER": "0",
    }
    if mode == "native":
        for key in ("MOLINK_EAGER", "MOLINK_ATTENTION_BACKEND"):
            env.pop(key, None)
    else:
        env.update(MOLINK_EAGER="1", MOLINK_ATTENTION_BACKEND="TRITON_ATTN")
    env.update(extra or {})
    command = [
        "bash",
        "scripts/serve.sh",
        str(args.model.resolve()),
        "--served-model-name",
        args.model.name,
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(getattr(args, "max_num_seqs", 64)),
        "--max-num-batched-tokens",
        "2048",
        "--block-size",
        "16",
        "--gpu-memory-utilization",
        "0.8",
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--worker-cls",
        "benchmarks.dynamic_pp.worker.ExperimentWorker",
    ]
    if args.fixed_blocks:
        command += ["--num-gpu-blocks-override", str(args.fixed_blocks)]
    if profiler:
        command += [
            "--profiler-config",
            json.dumps(
                {
                    "profiler": "torch",
                    "torch_profiler_dir": str(profiler.resolve()),
                }
            ),
        ]
    if args.shm_dir:
        command = ["proot", "-b", f"{args.shm_dir.resolve()}:/dev/shm", *command]
    url = f"http://127.0.0.1:{args.port}"
    log = directory / "server.log"
    with serve(command, env, log, url, timeout=args.load_timeout):
        rows = verify(
            log, settings["environment"], settings["gpu_uuids"], settings["limits"], ()
        )
        capacity = cache_capacity(log, str(args.model), mode)
        write_json(directory / "workers.json", rows)
        yield url, capacity


def verify_loaded(settings, telemetry):
    for lock in settings["requested_clock_locks"]:
        field = "memory_clock_mhz" if lock["kind"] == "mem" else "clock_mhz"
        device_id = settings["initial"]["gpus"][lock["rank"]]["index"]
        values = [
            gpu[field]
            for row in telemetry
            for gpu in row["gpus"]
            if gpu["index"] == int(device_id)
            and gpu["utilization_pct"] >= 20
            and gpu[field] is not None
        ]
        if (
            not values
            or sum(abs(v - lock["mhz"]) <= 25 for v in values) / len(values) < 0.9
        ):
            raise ValueError(
                f"Loaded GPU clock did not hold {lock} across samples {values}"
            )


def recovered(settings):
    from benchmarks.dynamic_pp.gpu_control import resources

    before = {
        gpu["uuid"]: int(gpu["memory.free"]) for gpu in settings["initial"]["gpus"]
    }
    for _ in range(12):
        current = resources()
        # MPS keeps one server context per device until the controller exits.
        if all(
            int(gpu["memory.free"]) >= before[gpu["uuid"]] - 1400 for gpu in current
        ):
            return
        time.sleep(2)
    raise RuntimeError(
        f"VRAM did not recover after stopping the serving process: {current}"
    )


def cells(args, settings, boundary, mode):
    constraints = list(
        itertools.product(args.input_lengths, args.concurrencies, range(args.repeats))
    )
    random.Random(args.seed + boundary).shuffle(constraints)
    for length, concurrency, repeat in constraints:
        cfg = signature(
            args,
            settings,
            boundary=boundary,
            mode=mode,
            input_len=length,
            concurrency=concurrency,
            repeat=repeat,
        )
        cell = (
            args.output_dir / f"{mode}-b{boundary}-i{length}-c{concurrency}-r{repeat}"
        )
        if not has_result(cell, cfg, args.retry_failed):
            yield cell, cfg


def run_search(args, settings):
    if args.model.joinpath("config.json").is_file() is False:
        raise ValueError("A local model configuration is required")
    partitions = list(args.partitions)
    random.Random(args.seed).shuffle(partitions)
    with locked_directory(args.output_dir):
        for boundary, mode in itertools.product(partitions, args.modes):
            pending = list(cells(args, settings, boundary, mode))
            if not pending:
                continue
            directory = start_attempt(args.output_dir / f"servers-{mode}-b{boundary}")
            extra = {}
            if mode == "observe":
                extra["VLLM_PP_ADAPTIVE_PROFILE"] = str(args.profile.resolve())
            try:
                with server(args, settings, boundary, mode, directory, extra) as info:
                    url, capacity = info
                    for cell, cfg in pending:
                        attempt = start_attempt(cell)
                        row = {
                            "config": cfg,
                            "timestamp": datetime.datetime.now(
                                datetime.UTC
                            ).isoformat(),
                            "server": str(directory),
                        }
                        try:
                            worst = (
                                cfg["concurrency"]
                                * math.ceil((cfg["input_len"] + cfg["output_len"]) / 16)
                                + 1
                            )
                            bench = argparse.Namespace(
                                **cfg,
                                url=url,
                                diagnostics=False,
                                model_name=args.model.name,
                                top_p=1,
                                top_k=-1,
                            )
                            bench.model = args.model.name
                            output = asyncio.run(measure(bench))
                            verify_loaded(settings, output["telemetry"])
                            status = (
                                "invalid"
                                if output["failed_requests"]
                                or output["preemptions"]
                                or output["output_tokens"] <= 0
                                or capacity["blocks"] < worst
                                else "ok"
                            )
                            row.update(
                                status=status,
                                metrics=output,
                                kv_capacity=capacity,
                                kv_blocks_worst_case=worst,
                            )
                        except Exception as error:
                            row.update(status="failed", reason=repr(error))
                        write_json(attempt / "result.json", row)
                        print(f"{cell.name}: {row['status']}", flush=True)
            except (
                RuntimeError,
                ValueError,
                OSError,
                subprocess.SubprocessError,
            ) as error:
                for cell, cfg in pending:
                    if not has_result(cell, cfg, False):
                        write_json(
                            start_attempt(cell) / "result.json",
                            {
                                "config": cfg,
                                "status": "failed",
                                "reason": repr(error),
                                "server": str(directory),
                            },
                        )
                print(f"{mode} {boundary}/{32 - boundary}: {error}", flush=True)
            finally:
                recovered(settings)


def partition(value):
    try:
        first, second = map(int, value.replace("/", ",").split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Enter a partition like 14/18") from error
    if min(first, second) < 2 or first % 2 or first + second != 32:
        raise argparse.ArgumentTypeError(
            "Partitions must sum to 32 and align to stack 2"
        )
    return first


def common_arguments(parser, *, default_environment=None):
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--environment",
        required=default_environment is None,
        default=default_environment,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--fixed-blocks", type=int)
    parser.add_argument("--output-length", type=int, default=256)
    parser.add_argument("--warmup", type=float, default=30)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--slo-ttft-ms", type=float, default=1500)
    parser.add_argument("--slo-tpot-ms", type=float, default=100)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--load-timeout", type=float, default=600)
    parser.add_argument("--shm-dir", type=Path)
    parser.add_argument("--retry-failed", action="store_true")


def main():
    import signal

    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--partitions", type=partition, nargs="+", default=PARTITIONS)
    parser.add_argument("--input-lengths", type=int, nargs="+", default=(128, 2048))
    parser.add_argument("--concurrencies", type=int, nargs="+", default=(16,))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=("molink-static",))
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if (
        min(args.input_lengths) < 1
        or max(args.input_lengths) + args.output_length > 4096
    ):
        parser.error("Input length and output length must fit the context limit")
    if not 0 < min(args.concurrencies) <= max(args.concurrencies) <= 64:
        parser.error("Each concurrency must be in 1..64")
    if min(args.duration, args.output_length, args.repeats) <= 0 or args.warmup < 0:
        parser.error("Invalid timing, repeats or output length")
    if "observe" in args.modes and (args.profile is None or not args.profile.is_file()):
        parser.error("Observe requires a matching --profile")
    signal.signal(signal.SIGTERM, interrupt)
    run_search(args, current_settings(args.environment))


if __name__ == "__main__":
    main()
