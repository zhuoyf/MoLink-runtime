# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select S-Cal from a complete pair of pre-registered calibration sweeps."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

SEEDS = (41001, 41002)
CUTS = tuple(range(2, 32, 2))


def select(attempts):
    cells = defaultdict(dict)
    traces = {}
    baseline = None
    for config, result in attempts:
        cut = config["initial_boundary"]
        seed = config["seed"]
        if (
            config["strategy"] != "fixed"
            or seed not in SEEDS
            or cut not in CUTS
            or config["seconds"] != 600
            or seed in cells[cut]
        ):
            raise ValueError(
                "unexpected method, seed, duration, cut or repeated attempt"
            )
        fingerprint = {
            k: v
            for k, v in config.items()
            if k not in ("cli", "initial_boundary", "trace_sha256", "seed")
        }
        fingerprint["controls"] = {
            k: config["cli"][k]
            for k in (
                "resize_grace",
                "recompute_shrink",
                "stop_at_cutoff",
                "drain_seconds",
                "concurrency",
                "input_length",
            )
        }
        if baseline is None:
            baseline = fingerprint
        if baseline != fingerprint:
            raise ValueError("mixed versions, hardware, event plans or controls")
        if traces.setdefault(seed, config["trace_sha256"]) != config["trace_sha256"]:
            raise ValueError("different requests within a seed")
        if result["status"] not in ("ok", "invalid"):
            raise ValueError(
                "unresolved failure or interrupted run, inspect before selecting"
            )
        cells[cut][seed] = result
    if any(set(cells[b]) != set(SEEDS) for b in CUTS) or len(set(traces.values())) != 2:
        raise ValueError("need all 15 cuts and two independent calibration traces")
    scores = {}
    exclusions = {}
    for b, by_seed in cells.items():
        failures = {
            s: r.get("reason", r["status"])
            for s, r in by_seed.items()
            if r["status"] != "ok" or not r["metrics"]["leases"]["valid"]
        }
        if failures:
            exclusions[b] = failures
            continue
        results = [r["metrics"] for r in by_seed.values()]
        scores[b] = dict(
            throughput=fmean(r["summary"]["output_tokens_per_s"] for r in results),
            goodput=fmean(r["summary"]["slo_goodput_per_s"] for r in results),
            delay=fmean(r["leases"]["physical_delivery_s"] for r in results),
        )
    if not scores:
        raise ValueError("no eligible fixed cut")
    peak = max(s["throughput"] for s in scores.values())
    contenders = [b for b, s in scores.items() if s["throughput"] >= 0.99 * peak]
    winner = max(
        contenders, key=lambda b: (scores[b]["goodput"], -scores[b]["delay"], -b)
    )
    return dict(
        selected=f"{winner}/{32 - winner}",
        scores=scores,
        excluded=exclusions,
        traces=traces,
        config=baseline,
    )


def load(root):
    for path in sorted(root.rglob("attempt-*/manifest.json")):
        manifest = json.loads(path.read_text())
        result = json.loads(path.with_name("result.json").read_text())
        if result["status"] == "ok":
            events = json.loads(path.with_name("timeline.json").read_text())
            result["metrics"]["leases"]["physical_delivery_s"] = sum(
                e["delivery_s"] for e in events if e["rank"] >= 0
            )
        yield manifest, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="One calibration profile, both seeds")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = select(load(args.root))
    with args.output.open("x") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
