# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write calibration tables, measured throughput curves and fixed-weight Oracle."""

import csv
import statistics
from collections import defaultdict
from os.path import relpath
from pathlib import Path

from benchmarks.dynamic_pp.oracle_analysis import analysis, rows_from
from benchmarks.dynamic_pp.partition_search import load_json, write_json


def csv_rows(path, rows):
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)


def value(number, fmt):
    return format(number, fmt) if number is not None else "—"


def transformer_shape(environment, row):
    shape = {"environment": environment, **row["workload"], "status": row["status"]}
    if row["status"] == "ok":
        shape["ratio"] = row["ratio"]
        for key in ("decode_tokens", "context_min", "context_max"):
            shape[key] = row.get(key)
        for rank, stats in enumerate(row["ranks"]):
            shape.update({f"rank{rank}_{key}": v for key, v in stats.items()})
    return shape


def exact_transformer_report(directory, settings):
    rows = []
    for name, setting in settings.items():
        source = setting.get("equivalent_to") or name
        base = directory / "calibration" / source
        supplement = directory / "calibration-exact" / source
        files = (
            ("prefill", base / "transformer.json"),
            ("decode", supplement / "decode" / "transformer.json"),
            ("mixed", supplement / "mixed" / "transformer.json"),
        )
        for phase, dataset in files:
            if dataset.is_file():
                rows.extend(
                    {
                        **transformer_shape(name, row),
                        "source_environment": source,
                        "source_json": dataset.relative_to(directory),
                    }
                    for row in load_json(dataset)
                    if row["workload"]["phase"] == phase
                )
    csv_rows(directory / "transformer_exact.csv", rows)


def calibration_report(directory, settings):
    summary, gemm, bandwidth, shapes = [], [], [], []
    baseline = {}
    for name, setting in settings.items():
        equivalent = setting.get("equivalent_to")
        folder = directory / "calibration" / (equivalent or name)
        result = {"environment": name, **setting}
        for rank in range(2):
            gpu = folder / f"gpu{rank}.json"
            if not gpu.exists():
                continue
            data = load_json(gpu)
            common = {
                "environment": name,
                "rank": rank,
                "gpu_uuid": data["uuid"],
                "visible_sm": data["visible_sm_count"],
            }
            for operation in ("gemm", "bandwidth"):
                destination = gemm if operation == "gemm" else bandwidth
                for row in data[operation]:
                    destination.append(
                        {
                            **common,
                            **row["gpu"],
                            **{
                                k: v
                                for k, v in row.items()
                                if k not in ("gpu", "samples_ms")
                            },
                        }
                    )
            copy_rate = statistics.median(
                b["gb_s"] for b in data["bandwidth"] if b["operation"] == "copy"
            )
            result[f"copy_rank{rank}"] = copy_rate
            if rank == 1:
                matrix = {
                    (g["m"], g["k"], g["n"]): g["tflops"]
                    for g in data["gemm"]
                    if g["m"] in (512, 1024, 2048) and g["k"] == 4096
                }
                if name == "H0":
                    baseline = matrix
                    baseline_copy = copy_rate
                if baseline:
                    result["copy_ratio"] = copy_rate / baseline_copy
                    result["large_gemm_retention"] = min(
                        matrix[shape] / rate for shape, rate in baseline.items()
                    )
        phase_ratios = defaultdict(list)
        stable_ratios = defaultdict(list)
        stable_prefill_sizes = set()
        stable_decode_contexts = set()
        stable_batched_decode = 0
        variations = []
        rows = folder / "transformer.json"
        if rows.exists():
            for row in load_json(rows):
                shape = transformer_shape(name, row)
                if row["status"] == "ok":
                    phase_ratios[shape["phase"]].append(row["ratio"])
                    if max(stats["cv"] for stats in row["ranks"]) <= 0.05:
                        stable_ratios[shape["phase"]].append(row["ratio"])
                        if shape["phase"] == "prefill":
                            stable_prefill_sizes.add(shape["context"])
                        if shape["phase"] == "decode":
                            stable_decode_contexts.add(shape["context"])
                            stable_batched_decode += shape["batch"] > 1
                    variations.extend(stats["cv"] for stats in row["ranks"])
                shapes.append(shape)
            result["status"] = "measured"
            result["coverage_prefill"] = len(phase_ratios["prefill"])
            result["coverage_decode"] = len(phase_ratios["decode"])
            result["coverage_mixed"] = len(phase_ratios["mixed"])
            result["stable_prefill_sizes"] = sorted(stable_prefill_sizes)
            result["stable_decode_contexts"] = sorted(stable_decode_contexts)
            result["stable_batched_decode"] = stable_batched_decode
            for phase in ("prefill", "decode"):
                if phase_ratios[phase]:
                    result[f"r_{phase}"] = statistics.median(phase_ratios[phase])
                stable = stable_ratios[phase]
                result[f"stable_{phase}_shapes"] = len(stable)
                if stable:
                    result[f"r_stable_{phase}"] = statistics.median(stable)
            result["max_cv"] = max(variations, default=None)
        elif name in ("H4", "H5") and "copy_rank0" not in result:
            result["status"] = "conditional"
        else:
            result["status"] = "pending_transformer"
        if equivalent:
            result["status"] = f"equivalent_{equivalent}"
        result["stable_reversal"] = (
            not equivalent
            and {1024, 2048} <= stable_prefill_sizes
            and {128, 3072} <= stable_decode_contexts
            and stable_batched_decode >= 2
            and result.get("r_stable_prefill", 0) > 1
            and result.get("r_stable_decode", 0) > 1
            and result.get("large_gemm_retention", 0) >= 0.80
        )
        result["eligible"] = (
            result["stable_reversal"]
            and result.get("r_stable_prefill", 0) >= 1.30
            and result.get("r_stable_decode", 0) >= 1.30
        )
        if result["stable_reversal"]:
            prefill = result["r_stable_prefill"]
            decode = result["r_stable_decode"]
            result["estimated_layer_difference"] = 32 * (
                decode / (1 + decode) - 1 / (1 + prefill)
            )
        summary.append(result)
    csv_rows(directory / "gemm.csv", gemm)
    csv_rows(directory / "bandwidth.csv", bandwidth)
    csv_rows(directory / "transformer.csv", shapes)
    if (directory / "calibration-exact").is_dir():
        exact_transformer_report(directory, settings)
    csv_rows(directory / "calibration.csv", summary)
    write_json(directory / "calibration.json", summary)
    clock_method = "memory_clock_mhz" in summary[0]
    method = (
        "Rank 1 uses an NVML memory clock lock with stock graphics clocks."
        if clock_method
        else "A duty-cycled copy stream under MPS controls rank 1 bandwidth. "
        "H0 reserves the same 256 MiB source and 256 MiB destination with zero duty."
    )
    md = [
        "# GPU calibration",
        "",
        method,
        "",
        "| Env | Rank 1 target | Rank 1 control | Rank 0 GB/s | Rank 1 GB/s | "
        "4090 copy vs H0 | Large GEMM min retention | Prefill ratio | Decode ratio | "
        "Max CV | Status |",
        "| --- |" + " ---: |" * 9 + " --- |",
    ]
    for r in summary:
        control = (
            f"{r['memory_clock_mhz']} MHz requested, {r['loaded_mhz']:.0f} MHz pilot"
            if clock_method and r["memory_clock_mhz"]
            else "Stock clocks"
            if clock_method
            else f"{r['mps']}% MPS, {r['duty']:.0%} duty"
        )
        md.append(
            f"| {r['environment']} | {r['target']:.0%} | {control} "
            f"| {value(r.get('copy_rank0'), '.1f')} "
            f"| {value(r.get('copy_rank1'), '.1f')} "
            f"| {value(r.get('copy_ratio'), '.1%')} "
            f"| {value(r.get('large_gemm_retention'), '.1%')} "
            f"| {value(r.get('r_prefill'), '.3f')} | {value(r.get('r_decode'), '.3f')} "
            f"| {value(r.get('max_cv'), '.1%')} | {r['status']} |"
        )
    md.extend(
        (
            "",
            "Large GEMM retention is the minimum shape-matched throughput ratio among "
            "M=512, 1024 and 2048 with K=4096. Copy throughput is the median across "
            "sizes.",
            "Transformer ratios are medians across matched shapes. The CSV and raw "
            "trials retain actual context lengths, coverage and the three repetitions.",
            "Serving selection uses shapes with CV ≤5% on both ranks. It requires "
            "1024/2048-token Prefill, both pilot context lengths for Decode and at "
            "least two multi-request Decode shapes.",
        )
    )
    (directory / "calibration.md").write_text("\n".join(md) + "\n")
    return summary


def best_diagnostic(cell):
    records = [
        {**load_json(path), "diagnostic_file": path}
        for path in sorted(cell.glob("attempt-*/diagnostics.json"), reverse=True)
    ]
    return max(
        records,
        key=lambda d: bool(d.get("stage_timings")) + bool(d.get("timeline")),
        default={},
    )


def serving_report(directory, groups, repeats, boundaries, *, output_dir=None):
    out = output_dir if output_dir is not None else directory
    rows = list(rows_from(directory))
    observations = defaultdict(list)
    trials = []
    step_shapes = []
    for row in rows:
        cfg = row["config"]
        metrics = row.get("metrics", {})
        cell = directory / f"b{cfg['boundary']}-{cfg['name']}-r{cfg['repeat']}"
        diagnostic = best_diagnostic(cell)
        timeline = diagnostic.get("timeline", {})
        if steps := diagnostic.get("actual_step_shapes"):
            common = {
                "round": directory.name,
                "partition": f"{cfg['boundary']}/{32 - cfg['boundary']}",
                "workload": cfg["name"],
                "repeat": cfg["repeat"],
                "diagnostics_json": relpath(diagnostic["diagnostic_file"], out),
            }
            for step in steps:
                step_shapes.append(
                    {
                        **common,
                        "step_sequence": step["sequence"],
                        "phase": step["phase"],
                        "prefill_tokens": step["prefill"],
                        "decode_tokens": step["decode"],
                        "batch": step["batch"],
                        "mean_kv_context": step["context"],
                        "used_kv_blocks": step["used_blocks"],
                        "rank0_gpu_ms": step["gpu_ms"],
                        "rank0_graphics_mhz": step["clocks"][0],
                        "rank0_memory_mhz": step["clocks"][1],
                    }
                )
        gpu = [[], []]
        for sample in metrics.get("telemetry", ()):
            for rank, device in enumerate(sample["gpus"]):
                if device["utilization_pct"] is not None:
                    gpu[rank].append(device["utilization_pct"])
        stage = diagnostic.get("stage_timings", ())
        nccl = timeline.get("nccl", ())
        trials.append(
            {
                **{
                    k: cfg[k]
                    for k in (
                        "boundary",
                        "name",
                        "input_len",
                        "output_len",
                        "concurrency",
                        "repeat",
                        "fixed_blocks",
                    )
                },
                "status": row["status"],
                "reason": row.get("reason"),
                **{
                    k: metrics.get(k)
                    for k in (
                        "output_tokens_per_s",
                        "total_tokens_per_s",
                        "requests_per_s",
                        "slo_goodput_per_s",
                        "prompt_tokens",
                        "generation_tokens",
                        "preemptions",
                        "mean_running",
                        "mean_waiting",
                    )
                },
                "ttft_p95_ms": (metrics.get("ttft_ms") or {}).get("p95"),
                "tpot_p95_ms": (metrics.get("tpot_ms") or {}).get("p95"),
                "peak_kv_pct": max(
                    (
                        s["server"]["vllm:kv_cache_usage_perc"] * 100
                        for s in metrics.get("telemetry", [])
                    ),
                    default=None,
                ),
                "diagnostic_status": diagnostic.get("status"),
                "pipeline_compute_bubble": timeline.get(
                    "pipeline_compute_bubble_fraction"
                ),
                **{
                    f"gpu{i}_util_pct": statistics.fmean(samples) if samples else None
                    for i, samples in enumerate(gpu)
                },
                **{f"stage{i}_forward_ms": s["mean_ms"] for i, s in enumerate(stage)},
                **{
                    f"stage{i}_nccl_ms": s["mean_kernel_ms"] for i, s in enumerate(nccl)
                },
                **{
                    f"stage{i}_nccl_fraction": s["capture_fraction"]
                    for i, s in enumerate(nccl)
                },
            }
        )
        if row["status"] == "ok":
            observations[cfg["name"], cfg["boundary"]].append(
                metrics["output_tokens_per_s"]
            )
    results = {}
    for group, names in groups.items():
        metric_rows = [r for r in rows if r["config"]["name"] in names]
        output_lengths = {r["config"]["output_len"] for r in metric_rows}
        result = analysis(
            metric_rows,
            names,
            {name: 1 / len(names) for name in names},
            None,
            repeats,
            workload_key="name",
            expected_boundaries=boundaries,
        )
        result["diagnostic_only"] = len(output_lengths) > 1
        results[group] = result
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "oracle.json", results)
    csv_rows(out / "throughput.csv", trials)
    csv_rows(out / "step_shapes.csv", step_shapes)
    names = sorted({name for group in groups.values() for name in group})
    splits = sorted(set(boundaries) | {row["boundary"] for row in trials})
    means = {
        cell: statistics.fmean(rates)
        for cell, rates in observations.items()
        if len(rates) == repeats
    }
    matrix = [
        {
            "partition": f"{split}/{32 - split}",
            **{name: means.get((name, split)) for name in names},
        }
        for split in splits
    ]
    csv_rows(out / "throughput_matrix.csv", matrix)
    if means:
        deviations = {
            cell: statistics.stdev(rates)
            for cell, rates in observations.items()
            if cell in means and repeats > 1
        }
        plot(out, means, deviations, splits)
    md = ["# Static PP serving", ""]
    for group, result in results.items():
        if result["status"] != "ok":
            md.append(f"- {group} · {result['status']}")
            continue
        fixed = result["oracle_static_boundary"]
        suffix = (
            " (different output lengths, diagnostic)"
            if result["diagnostic_only"]
            else ""
        )
        md.append(
            f"- {group}{suffix} · Static {result['oracle_static']:.2f} output tok/s "
            f"at {fixed}/{32 - fixed}, Dynamic {result['oracle_dynamic']:.2f} output "
            f"tok/s, gain {result['oracle_gain']:.2%}."
        )
        for name, boundary in result["best_per_workload"].items():
            md.append(
                f"  - {name} · {boundary}/{32 - boundary}, "
                f"{result['best_rates'][name]:.2f} output tok/s."
            )
    md.extend(
        (
            "",
            "Oracle compares common feasible splits with equal stage-time weights "
            "and ignores migration and switching costs.",
            "",
            "Output tokens/s for cells with a complete set of valid repetitions. "
            "See `throughput.csv` for individual trials and failure reasons.",
            "",
            "| PP split | " + " | ".join(names) + " |",
            "| --- |" + " ---: |" * len(names),
        )
    )
    for row in matrix:
        rates = " | ".join(value(row[name], ".2f") for name in names)
        md.append(f"| {row['partition']} | {rates} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    return results


def plot(directory: Path, means, deviations, splits):
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name in sorted({name for name, _ in means}):
        ys = [means.get((name, split), float("nan")) for split in splits]
        if deviations:
            errors = [deviations.get((name, split), float("nan")) for split in splits]
            ax.errorbar(splits, ys, yerr=errors, fmt="o-", capsize=3, label=name)
        else:
            ax.plot(splits, ys, "o-", label=name)
    ax.set_xticks(splits, [f"{s}/{32 - s}" for s in splits])
    ax.set(xlabel="PP rank 0 / rank 1 layers", ylabel="Output tokens/s")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(directory / "throughput.png", dpi=150)
    plt.close(fig)
