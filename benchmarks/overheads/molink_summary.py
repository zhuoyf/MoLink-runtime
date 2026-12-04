# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize measured MoLink runtime overhead cells."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

COMPARISONS = {
    "configuration_loss": ("native-matched", "original"),
    "runtime_loss": ("molink-static", "native-matched"),
    "monitoring_loss": ("monitor-only", "molink-static"),
    "prediction_loss": ("observe", "monitor-only"),
}


def summarize(directory):
    cells = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.glob("*-r*.json")):
        row = json.loads(path.read_text())
        config = row["config"]
        key = (
            config["model"],
            row["policy"],
            config["input_len"],
            config["concurrency"],
        )
        cells[key][row["mode"]].append(row)

    for (model, policy, input_len, concurrency), modes in sorted(cells.items()):
        comparisons = dict(COMPARISONS)
        if "native" in modes:
            comparisons["configuration_loss"] = ("native-matched", "native")
        measurements = {}
        for mode, rows in modes.items():
            measurements[mode] = {
                "trials": len(rows),
                "kv_capacity": rows[0]["kv_capacity"],
                **{
                    key: fmean(row[key] for row in rows)
                    for key in (
                        "output_tokens_per_s",
                        "total_tokens_per_s",
                        "requests_per_s",
                        "slo_goodput_per_s",
                        "preemptions",
                        "mean_running",
                        "mean_waiting",
                    )
                },
            }
            for metric in ("ttft_ms", "tpot_ms"):
                outcomes = [row[metric] for row in rows if row[metric] is not None]
                measurements[mode][metric] = (
                    {
                        p: fmean(outcome[p] for outcome in outcomes)
                        for p in ("p50", "p95", "p99")
                    }
                    if outcomes
                    else None
                )
            schedulers = [
                (
                    row["diagnostics_before"]["scheduler"],
                    row["diagnostics_after"]["scheduler"],
                )
                for row in rows
                if row.get("diagnostics_before") and row.get("diagnostics_after")
            ]
            steps = sum(
                after["scheduler_steps"] - before["scheduler_steps"]
                for before, after in schedulers
            )
            if steps:
                step_ns = sum(
                    after["scheduler_step_ns"] - before["scheduler_step_ns"]
                    for before, after in schedulers
                )
                measurements[mode]["scheduler_step_ms"] = step_ns / steps / 1_000_000
        losses = {
            name: 1
            - measurements[mode]["output_tokens_per_s"]
            / measurements[baseline]["output_tokens_per_s"]
            for name, (mode, baseline) in comparisons.items()
            if mode in measurements
            and baseline in measurements
            and measurements[baseline]["output_tokens_per_s"] > 0
        }
        yield dict(
            model=model,
            policy=policy,
            input_len=input_len,
            concurrency=concurrency,
            modes=measurements,
            **losses,
        )


def nccl_times(directory):
    for path in sorted(directory.rglob("*.pt.trace.json*")):
        open_trace = gzip.open if path.suffix == ".gz" else open
        with open_trace(path, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        kernels = [
            event["dur"]
            for event in events
            if event.get("cat") == "kernel" and "nccl" in event.get("name", "").lower()
        ]
        yield {
            "trace": str(path),
            "nccl_kernels": len(kernels),
            "nccl_device_total_ms": sum(kernels) / 1000,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--nccl-traces", action="store_true")
    args = parser.parse_args()
    report = nccl_times if args.nccl_traces else summarize
    for row in report(args.directory):
        print(json.dumps(row))
