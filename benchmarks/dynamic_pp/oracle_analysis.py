# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analyze output-token throughput across a complete static PP search grid."""

import argparse
import csv
import itertools
import math
import statistics
from collections import defaultdict
from pathlib import Path

from benchmarks.dynamic_pp.partition_search import load_json, write_json


def rows_from(directory):
    for cell in sorted(directory.glob("*/attempt-*/result.json")):
        paths = sorted(cell.parent.parent.glob("attempt-*/result.json"), reverse=True)
        if cell == paths[0]:
            yield next(
                (row for path in paths if (row := load_json(path))["status"] == "ok"),
                load_json(paths[0]),
            )


def analysis(
    rows,
    workloads,
    weights,
    concurrence,
    repeats,
    *,
    workload_key="input_len",
    expected_boundaries=(),
):
    cells = defaultdict(dict)
    failed = []
    boundaries = set(expected_boundaries)
    for row in rows:
        cfg = row["config"]
        length, boundary, repeat = (
            cfg[key] for key in (workload_key, "boundary", "repeat")
        )
        if cfg["mode"] != "molink-static" or (
            concurrence is not None and cfg["concurrency"] != concurrence
        ):
            continue
        if length not in workloads or repeat >= repeats:
            continue
        boundaries.add(boundary)
        if row["status"] == "ok":
            if repeat in cells[(boundary, length)]:
                raise ValueError(f"Duplicate experiment {(boundary, length, repeat)}")
            cells[(boundary, length)][repeat] = row["metrics"]["output_tokens_per_s"]
        else:
            failed.append(
                {
                    "boundary": boundary,
                    (
                        "input_length" if workload_key == "input_len" else workload_key
                    ): length,
                    "repeat": repeat,
                    "status": row["status"],
                    "reason": row.get("reason"),
                }
            )
    missing = [
        (boundary, length)
        for boundary, length in itertools.product(sorted(boundaries), workloads)
        if len(cells[(boundary, length)]) != repeats
    ]
    feasible = sorted(boundaries - {boundary for boundary, _ in missing})
    if not feasible:
        return {
            "status": "no_complete_partitions",
            "failed": failed,
            "missing": missing,
        }
    throughput = {
        boundary: {
            length: statistics.fmean(cells[(boundary, length)].values())
            for length in workloads
        }
        for boundary in feasible
    }
    best = {
        length: max(feasible, key=lambda b: throughput[b][length])
        for length in workloads
    }
    best_rates = {length: throughput[best[length]][length] for length in workloads}
    static = {
        boundary: sum(weights[length] * rate for length, rate in values.items())
        for boundary, values in throughput.items()
    }
    fixed = max(feasible, key=static.__getitem__)
    ideal = sum(weights[length] * best_rates[length] for length in workloads)
    return {
        "status": "ok",
        "output_tokens_per_s": throughput,
        "feasible_boundaries": feasible,
        "missing": missing,
        "failed": failed,
        "weights": weights,
        "repeats": repeats,
        "concurrency": concurrence,
        "best_per_workload": best,
        "best_rates": best_rates,
        "oracle_static_boundary": fixed,
        "oracle_static": static[fixed],
        "oracle_dynamic": ideal,
        "oracle_gain": ideal / static[fixed] - 1,
        "boundary_difference": max(best.values()) - min(best.values()),
        "cross_workload_loss": {
            source: {
                target: 1 - throughput[best[source]][target] / best_rates[target]
                for target in workloads
            }
            for source in workloads
        },
        "per_partition_relative_rate": {
            boundary: {
                length: rate / best_rates[length] for length, rate in values.items()
            }
            for boundary, values in throughput.items()
        },
    }


def summarize(directory, out, workloads, weights, concurrency, repeats):
    rows = list(rows_from(directory))
    conditions = {
        (
            row["config"]["commit"],
            tuple(row["config"]["gpu_uuids"]),
            row["config"]["environment"],
            row["config"]["fixed_blocks"],
            row["config"]["duration"]
            if "duration" in row["config"]
            else row["config"]["seconds"],
        )
        for row in rows
    }
    if len(conditions) > 1:
        raise ValueError(
            "Oracle needs one hardware, Runtime and capacity configuration"
        )
    result = analysis(rows, workloads, weights, concurrency, repeats)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", result)
    md = ["# Oracle PP analysis", "", f"Status **{result['status']}**.", ""]
    with (out / "summary.csv").open("w", newline="") as stream:
        csvfile = csv.writer(stream)
        csvfile.writerow(("partition", *(f"input_{w}" for w in workloads)))
        if result["status"] == "ok":
            boundary = result["oracle_static_boundary"]
            md += [
                f"Oracle Static **{result['oracle_static']:.2f} output tok/s** at "
                f"{boundary}/{32 - boundary}.",
                f"Oracle Dynamic **{result['oracle_dynamic']:.2f} output tok/s**.",
                f"Estimated gain **{result['oracle_gain']:.2%}**.",
                "",
                "The estimate uses steady-state throughput and ignores transitions.",
                "",
                "| PP partition | " + " | ".join(map(str, workloads)) + " |",
                "|" + " --- |" * (1 + len(workloads)),
            ]
            for boundary, values in result["output_tokens_per_s"].items():
                label = f"{boundary}/{32 - boundary}"
                rates = [f"{values[w]:.3f}" for w in workloads]
                csvfile.writerow((label, *rates))
                md.append("| " + " | ".join((label, *rates)) + " |")
    if result["missing"]:
        md += [
            "",
            f"Incomplete or invalid partition/workload cells "
            f"**{len(result['missing'])}**. See the JSON and raw trials.",
        ]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workloads", nargs="+", type=int, default=(128, 2048))
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    weights = args.weights or [1 / len(args.workloads)] * len(args.workloads)
    if (
        len(weights) != len(set(args.workloads))
        or len(weights) != len(args.workloads)
        or not all(x > 0 for x in weights)
        or not math.isclose(sum(weights), 1)
    ):
        parser.error("Choose unique workloads and positive weights summing to 1")
    summarize(
        args.directory,
        args.out,
        args.workloads,
        dict(zip(args.workloads, weights)),
        args.concurrency,
        args.repeats,
    )


if __name__ == "__main__":
    main()
