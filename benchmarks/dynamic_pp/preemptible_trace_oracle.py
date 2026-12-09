# SPDX-License-Identifier: Apache-2.0
"""Analyze fixed-partition runs on a matched edge-contention trace."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from benchmarks.dynamic_pp.preemptible_oracle import summarize, svg

SETUP = ("model", "input_length", "output_length", "concurrency", "rate",
         "fixed_blocks", "period", "periods", "warmup", "gemm_size", "duty",
         "slo_ttft_ms", "slo_tpot_ms", "pressure_kind", "pressure_clients")


def analyze(rows):
    observed = []
    metrics = {}
    setup = None
    for row in rows:
        args = row["args"]
        if args.get("replay") is not None or args.get("policy") is not None:
            raise ValueError("Calibration accepts fixed partitions only")
        case = {key: args.get(key) for key in SETUP}
        if setup is not None and case != setup:
            raise ValueError("Do not mix workload, GPU pressure, capacity or SLO")
        setup = case
        b = row["initial_boundary"]
        cfg = {"boundary": b, "input_len": args["input_length"],
               "output_len": args["output_length"], "concurrency": args.get("concurrency")}
        if row["status"] != "ok":
            observed.extend((state, {"status": row["status"], "config": cfg,
                                     "reason": row.get("reason")})
                            for state in ("normal", "busy"))
            continue
        trial = row["metrics"]
        phases = trial["phases"]
        if len(phases) != args["periods"]:
            raise ValueError(f"Incomplete trace for split {b}")
        if any(p["end"] - p["start"] != args["period"] for p in phases):
            raise ValueError(f"Phase duration mismatch for split {b}")
        if any(p.get("preemptions", 0) or p.get("failed_requests", 0)
               or p["output_tokens"] <= 0 for p in phases):
            observed.extend((state, {"status": "invalid", "config": cfg,
                                     "reason": "KV preemptions, failed requests or empty phase"})
                            for state in ("normal", "busy"))
            continue
        for i, p in enumerate(phases):
            observed.append((("normal", "busy")[i % 2],
                             {"status": "ok", "config": cfg, "metrics": p}))
        agg = trial["summary"]
        gpu = {
            int(n["index"]): fmean(
                point["utilization_pct"]
                for sample in trial["telemetry"]
                for point in sample["gpus"]
                if point["index"] == n["index"] and point["utilization_pct"] is not None
            )
            for n in trial["telemetry"][0]["gpus"]
            if n["utilization_pct"] is not None
        } if trial["telemetry"] else {}
        metrics.setdefault(b, []).append(
            {**{key: agg.get(key) for key in ("output_tokens_per_s", "slo_goodput_per_s",
                                              "ttft_ms", "tpot_ms", "unfinished_at_cutoff")},
             "mean_gpu_busy_pct": gpu, "seed": args["seed"]}
        )
    report = summarize(observed, ["normal", "busy"])
    return {**report, "fixed_trace_metrics": metrics, "setup": setup}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    rows = []
    for trace in args.trace:
        for cell in sorted(trace.glob("b*")):
            attempts = sorted(cell.glob("attempt-*/result.json"))
            if attempts:
                rows.append(json.loads(attempts[-1].read_text()))
    report = analyze(rows)
    print(json.dumps(report, indent=2))
    if args.svg and report["results"]:
        args.svg.write_text(svg(report["results"][0]).replace(
            "PP capacity screen", "Edge GEMM contention screen"
        ).replace("steady resource states, no migration", "fixed PP by phase; no migration"))


if __name__ == "__main__":
    main()
