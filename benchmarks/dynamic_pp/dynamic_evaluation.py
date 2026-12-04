# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run static and adaptive baselines on the same phased PP workloads."""

import argparse
import asyncio
import datetime
import hashlib
import json
import signal
from builtins import ExceptionGroup
from pathlib import Path

from benchmarks.dynamic_pp.gpu_control import interrupt
from benchmarks.dynamic_pp.partition_search import (
    common_arguments,
    current_settings,
    has_result,
    load_json,
    locked_directory,
    recovered,
    server,
    signature,
    start_attempt,
    verify_loaded,
    write_json,
)
from benchmarks.dynamic_pp.workload_trace import (
    make_open_trace,
    measure_trace,
    phases_for,
)

METHODS = {
    "native-default": ("native", "default"),
    "native-compute": ("native", "compute"),
    "native-compute-memory": ("native", "compute_memory"),
    "molink-static": ("molink-static", "default"),
    "compute-static": ("molink-static", "compute"),
    "compute-memory-static": ("molink-static", "compute_memory"),
    "best-static": ("molink-static", "best"),
    "dynamic-naive": ("adaptive", "best"),
    "molink-full": ("adaptive", "best"),
}
ADAPTIVE = {
    "horizon": 60,
    "cooldown": 30,
    "min_gain": 0.05,
    "confirm_windows": 2,
    "admission_control": True,
}


def events(directory):
    for path in sorted(directory.rglob("*.log")):
        for line in path.read_text().splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # The independent monitor may be writing its final sample.
                continue


def event_summary(directory):
    boundary = []
    migrations = []
    for row in events(directory / "adaptive"):
        phase = row.get("phase")
        if phase == "decision" and "state" in row:
            boundary.append(row)
        if phase == "outcome":
            migrations.append(row)
    migrations.sort(key=lambda row: row["time"])
    by_run = {
        row["result"]["run_id"]: row
        for row in migrations
        if row.get("status") == "resumed"
    }
    transactions = []
    for row in events(directory / "migration"):
        if row.get("phase") != "transaction" or row.get("status") != "resumed":
            continue
        times = row["timings_ms"]
        cost = row.get("metrics", {}).get("cost_ms", {})
        enter = sum(
            times.get(k, 0)
            for k in ("pause_for_live_enter", "enter_live", "start_live", "resume_live")
        )
        counter = row["output_counters"]
        before = counter["start"]
        final = counter["end"]
        outcome = by_run.get(row["run_id"], {})
        state = outcome.get("prediction", {}).get("state", {})
        reference = state.get("observed_throughput")
        loss = None
        if reference and before["tokens"] is not None and final["tokens"] is not None:
            loss = reference * (final["time"] - before["time"]) - (
                final["tokens"] - before["tokens"]
            )
        transactions.append(
            {
                "boundary": row["boundary"],
                "migration_enter_pause_ms": enter,
                "migration_commit_pause_ms": row["pause_ms"],
                "migration_total_pause_ms": enter + row["pause_ms"],
                "migration_time_ms": row["total_ms"],
                "history_ms": cost.get("history"),
                "patch_ms": cost.get("patch"),
                "weight_load_ms": cost.get("weight"),
                "kv_resize_ms": sum(
                    times.get(k, 0) for k in ("resize_before", "resize_after")
                ),
                "cleanup_ms": times.get("cleanup"),
                "migrated_kv_bytes": row.get("metrics", {}).get("communication_bytes"),
                "output_counters": [before, final],
                "lost_output_tokens_estimate": loss,
                "run_id": row["run_id"],
            }
        )
    return {
        "boundary_timeline": sorted(boundary, key=lambda row: row["time"]),
        "controller_migrations": migrations,
        "migration_events": transactions,
    }


def run_evaluation(args, settings, boundaries):
    phases = phases_for(args.trace, args.period)
    with locked_directory(args.output_dir):
        for repeat in range(args.repeats):
            trace_seed = args.seed + repeat
            arrivals = (
                list(make_open_trace(phases, trace_seed, args.rate, args.warmup))
                if args.rate
                else None
            )
            if arrivals is not None:
                path = args.output_dir / f"arrivals-r{repeat}.json"
                if path.exists() and load_json(path) != arrivals:
                    raise ValueError(f"Trace changed for {path}")
                if not path.exists():
                    write_json(path, arrivals)
            for method in args.methods:
                mode, choice = METHODS[method]
                boundary = boundaries[choice]
                extra = {}
                if mode == "adaptive":
                    extra = dict(
                        VLLM_PP_ADAPTIVE_MODE=(
                            "compute-kv" if method == "dynamic-naive" else "full"
                        ),
                        VLLM_PP_ADAPTIVE_PROFILE=str(args.profile.resolve()),
                        VLLM_PP_ADAPTIVE_CONFIG=json.dumps(ADAPTIVE),
                        VLLM_PP_ADAPTIVE_WINDOW="15",
                        VLLM_PP_ADAPTIVE_INTERVAL="5",
                    )
                config = signature(
                    args,
                    settings,
                    boundary=boundary,
                    method=method,
                    repeat=repeat,
                    mode=mode,
                    trace=args.trace,
                    period=args.period,
                    rate=args.rate,
                    concurrency=args.concurrency,
                    trace_seed=trace_seed,
                    adaptive_mode=extra.get("VLLM_PP_ADAPTIVE_MODE"),
                    adaptive_config=ADAPTIVE if mode == "adaptive" else None,
                    profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest()
                    if mode == "adaptive"
                    else None,
                )
                cell = args.output_dir / f"{method}-r{repeat}"
                if has_result(cell, config, args.retry_failed):
                    continue
                attempt = start_attempt(cell)
                row = {
                    "config": config,
                    "status": "interrupted",
                    "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                }
                try:
                    with server(args, settings, boundary, mode, attempt, extra) as info:
                        url, capacity = info
                        bench = argparse.Namespace(
                            url=url,
                            model=args.model.name,
                            seed=trace_seed,
                            warmup=args.warmup,
                            concurrency=args.concurrency,
                            output_len=args.output_length,
                            request_timeout=args.request_timeout,
                            slo_ttft_ms=args.slo_ttft_ms,
                            slo_tpot_ms=args.slo_tpot_ms,
                        )
                        results = asyncio.run(measure_trace(bench, phases, arrivals))
                        verify_loaded(settings, results["telemetry"])
                        row.update(
                            status="ok"
                            if not results["summary"]["failed_requests"]
                            and results["summary"]["output_tokens"]
                            else "invalid",
                            kv_capacity=capacity,
                            metrics=results,
                        )
                    row.update(event_summary(attempt))
                    if any(
                        event["status"] == "failed"
                        for event in row["controller_migrations"]
                    ):
                        row["status"] = "invalid"
                        row["reason"] = "Adaptive migration failed"
                except (RuntimeError, ValueError, OSError, ExceptionGroup) as error:
                    row.update(status="failed", reason=repr(error))
                finally:
                    write_json(attempt / "result.json", row)
                    recovered(settings)
                print(f"{cell.name}: {row['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--methods", nargs="+", default=tuple(METHODS), choices=METHODS)
    parser.add_argument(
        "--trace", choices=("pure", "mixed", "stable", "calibration"), required=True
    )
    parser.add_argument("--period", type=float, default=300)
    loads = parser.add_mutually_exclusive_group(required=True)
    loads.add_argument("--concurrency", type=int)
    loads.add_argument("--rate", type=float)
    args = parser.parse_args()
    if args.period <= 0 or (args.rate is not None and args.rate <= 0):
        parser.error("Period and offered rate must be positive")
    if args.concurrency is not None and not 1 <= args.concurrency <= 64:
        parser.error("Concurrency must be in 1..64")
    if any(METHODS[m][0] == "adaptive" for m in args.methods) and (
        not args.profile or not args.profile.is_file()
    ):
        parser.error("Adaptive methods require a matching profile")
    signal.signal(signal.SIGTERM, interrupt)
    run_evaluation(args, current_settings(args.environment), load_json(args.boundaries))


if __name__ == "__main__":
    main()
