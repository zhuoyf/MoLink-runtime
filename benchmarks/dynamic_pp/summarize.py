# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize collected experiment artifacts, including failed and pending stages."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from benchmarks.dynamic_pp.oracle_analysis import rows_from
from benchmarks.dynamic_pp.partition_search import load_json, write_json


def stats(values):
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "values": values,
    }


def summaries(root):
    result = {
        "stage_status": {},
        "microbenchmark": {},
        "overhead": {},
        "oracle": {},
        "migration_validation": {},
        "traces": {},
    }
    for stage in sorted((root / "logs").glob("H*")):
        completed = stage / "completed.json"
        attempts = list(sorted(stage.glob("attempt-*")))
        if completed.exists():
            status = {"status": "completed", **load_json(completed)}
        elif attempts and (failure := attempts[-1] / "failure.json").exists():
            status = {"status": "failed", **load_json(failure)}
        else:
            status = {"status": "pending"}
        result["stage_status"][stage.name] = status
    for path in sorted((root / "microbenchmark").glob("*/summary.json")):
        row = load_json(path)
        result["microbenchmark"][path.parent.name] = {
            key: row[key]
            for key in ("status", "reason", "gpu", "r_prefill", "r_decode")
            if key in row
        }
        if row["status"] == "failed":
            stage = result["stage_status"].get(f"{path.parent.name}-calibrate")
            if stage is not None:
                stage.update(status="failed", reason=row.get("reason"))
    isolated = []
    for path in sorted((root / "microbenchmark" / "gpu1-isolated").glob("mps-*.json")):
        row = load_json(path)
        isolated.append(
            {
                "mps": int(row["mps_percentage"]),
                "sm": row["visible_sm_count"],
                "gemm_m2048_tflops": next(
                    g["tflops"]
                    for g in row["gemm"]
                    if (g["m"], g["k"], g["n"]) == (2048, 4096, 4096)
                ),
                **{
                    f"{r['operation']}_1gib_gb_s": r["gb_s"]
                    for r in row["bandwidth"]
                    if r["size_mib"] == 1024
                },
            }
        )
    result["gpu1_isolated"] = sorted(isolated, key=lambda row: -row["mps"])
    for path in sorted((root / "runtime_overhead").glob("*/summary.json")):
        result["overhead"][path.parent.name] = load_json(path)
    for path in sorted((root / "oracle").glob("*/*/summary.json")):
        result["oracle"][str(path.parent.relative_to(root / "oracle"))] = load_json(
            path
        )
    for path in sorted((root / "migration_validation").glob("*/passed.json")):
        result["migration_validation"][path.parent.name] = load_json(path)
    for path in sorted((root / "dynamic_evaluation").rglob("result.json")):
        directory = path.parents[2]
        key = str(directory.relative_to(root / "dynamic_evaluation"))
        result["traces"].setdefault(key, {})
    for key in result["traces"]:
        by_method = defaultdict(list)
        for row in rows_from(root / "dynamic_evaluation" / key):
            by_method[row["config"]["method"]].append(row)
        for method, rows in by_method.items():
            measured = [r for r in rows if "metrics" in r]
            result["traces"][key][method] = {
                "statuses": [row["status"] for row in rows],
                "metrics": {
                    metric: stats([r["metrics"]["summary"][metric] for r in measured])
                    for metric in (
                        "output_tokens_per_s",
                        "total_tokens_per_s",
                        "requests_per_s",
                        "slo_goodput_per_s",
                        "failed_requests",
                        "unfinished_at_cutoff",
                    )
                },
                "migrations": [len(r.get("migration_events", ())) for r in measured],
            }
        methods = result["traces"][key]
        if "molink-full" in methods and "best-static" in methods:
            full = methods["molink-full"]
            fixed = methods["best-static"]
            a = full["metrics"]["output_tokens_per_s"]
            b = fixed["metrics"]["output_tokens_per_s"]
            full["gain_vs_best_static"] = (
                a["mean"] / b["mean"] - 1
                if (
                    a
                    and b
                    and b["mean"]
                    and full["statuses"] == fixed["statuses"] == ["ok"] * 3
                )
                else None
            )
    return result


def render(root, result):
    lines = ["# Local RTX 3090 Ti dynamic PP", ""]
    if (root / "campaign.json").exists():
        lines += [f"Runtime `{load_json(root / 'campaign.json')['commit']}`.", ""]
    if result["gpu1_isolated"]:
        lines += [
            "## Isolated GPU1 MPS calibration",
            "",
            "| MPS | SMs | GEMM TFLOP/s | 1 GiB read GB/s | Write GB/s | Copy GB/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in result["gpu1_isolated"]:
            lines.append(
                f"| {r['mps']}% | {r['sm']} | {r['gemm_m2048_tflops']:.2f} | "
                f"{r['read_1gib_gb_s']:.2f} | {r['write_1gib_gb_s']:.2f} | "
                f"{r['copy_1gib_gb_s']:.2f} |"
            )
        lines += [
            "",
            "GEMM uses 2048 × 4096 × 4096. Copy bandwidth counts both reads "
            "and writes.",
            "",
        ]
    lines += ["## Stage progress", ""]
    lines += [
        f"- {key} · {row['status']}" for key, row in result["stage_status"].items()
    ]
    if not result["stage_status"]:
        lines += ["The campaign has yet to start a two-GPU stage."]
    lines += ["", "## Oracle estimates", ""]
    for key, row in result["oracle"].items():
        if row["status"] == "ok":
            lines.append(
                f"- {key} · {row['oracle_static']:.2f} static and "
                f"{row['oracle_dynamic']:.2f} dynamic output tok/s "
                f"({row['oracle_gain']:+.2%})"
            )
        else:
            lines.append(f"- {key} · {row['status']}")
    lines += ["", "## Serving traces", ""]
    for trace, methods in result["traces"].items():
        for method, row in methods.items():
            perf = row["metrics"]["output_tokens_per_s"]
            if perf:
                lines.append(
                    f"- {trace} / {method} · {perf['mean']:.2f} output tok/s "
                    f"across {len(perf['values'])} windows"
                )
    return "\n".join(lines) + "\n"


def save(root):
    result = summaries(root)
    write_json(root / "summary.json", result)
    (root / "summary.md").write_text(render(root, result))
    with (root / "dynamic-summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("trace", "method", "metric", "mean", "standard_deviation", "trials")
        )
        for trace, methods in result["traces"].items():
            for method, row in methods.items():
                for metric, observed in row["metrics"].items():
                    if observed:
                        writer.writerow(
                            (
                                trace,
                                method,
                                metric,
                                observed["mean"],
                                observed["std"],
                                len(observed["values"]),
                            )
                        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    save(parser.parse_args().root)


if __name__ == "__main__":
    main()
