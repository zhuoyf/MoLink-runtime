# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a D-Full profile from separate S-Cal and migration measurements."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from benchmarks.dynamic_pp.select_static import SEEDS


def conditions(cfg):
    keys = (
        "model",
        "gpu_uuids",
        "limits",
        "environment",
        "fixed_blocks",
        "max_num_seqs",
        "stack",
        "block_size",
        "dtype",
        "pp",
        "tp",
        "link_environment",
        "output_len",
        "clock_locks",
        "background",
    )
    return {k: cfg[k] for k in keys} | {
        k: cfg["cli"][k]
        for k in (
            "resize_grace",
            "recompute_shrink",
            "input_length",
            "drain_seconds",
            "stop_at_cutoff",
        )
    }


def state(row):
    return f"{row['rank']}:{sum(row['requested_bytes']) // (1 << 20)}"


def rates_by_state(rows, telemetry):
    # Sample backlogged intervals wholly inside an observed stable state.
    totals = defaultdict(lambda: [0, 0.0])
    for i, row in enumerate(rows):
        left = row["seconds"] + row["effective_ms"] / 1000
        right = rows[i + 1]["seconds"] if i + 1 < len(rows) else float("inf")
        for a, b in zip(telemetry, telemetry[1:]):
            if not left <= a["seconds"] < b["seconds"] <= right:
                continue
            if not all(t["server"]["vllm:num_requests_waiting"] > 0 for t in (a, b)):
                continue
            key = "vllm:generation_tokens_total"
            delta = b["server"][key] - a["server"][key]
            if delta < 0:
                raise ValueError("counter reset")
            v = totals[state(row)]
            v[0] += delta
            v[1] += b["seconds"] - a["seconds"]
    return {k: n / t for k, (n, t) in totals.items() if n and t}


def build(paths):
    groups = defaultdict(lambda: defaultdict(dict))
    moves = {}
    sources = []
    common = version = None
    traces = {}
    for path in paths:
        source = {}

        def load(name, path=path, source=source):
            data = (path / name).read_bytes()
            source[name] = hashlib.sha256(data).hexdigest()
            return json.loads(data)

        cfg, result, rows = map(load, ("manifest.json", "result.json", "timeline.json"))
        if result["status"] != "ok" or not result["metrics"]["leases"]["valid"]:
            raise ValueError(f"invalid calibration {path}")
        signature = conditions(cfg)
        if common is not None and common != signature:
            raise ValueError("incompatible environment or workload")
        common = signature
        seed, cut = cfg["seed"], str(cfg["initial_boundary"])
        sources.append(dict(commit=cfg["commit"], seed=seed, cut=cut, hashes=source))
        if cfg["strategy"] == "fixed" and seed in SEEDS and cfg["seconds"] == 600:
            fingerprint = cfg["commit"], cfg["events_sha256"]
            if version is not None and version != fingerprint:
                raise ValueError("mixed rate calibration versions or events")
            version = fingerprint
            if traces.setdefault(seed, cfg["trace_sha256"]) != cfg["trace_sha256"]:
                raise ValueError("unmatched calibration trace")
            for k, v in rates_by_state(rows, result["metrics"]["telemetry"]).items():
                samples = groups[k][cut]
                if seed in samples:
                    raise ValueError("duplicate rate calibration")
                samples[seed] = v
        elif cfg["strategy"] == "migration-calibration" and seed == 31003:
            for r in rows:
                if r["from"] == r["to"]:
                    continue
                key = f"{state(r)}:{r['from']}:{r['to']}"
                if key in moves:
                    raise ValueError("duplicate migration calibration")
                cost = r["effective_ms"] / 1000
                tail = cost - r.get("pre_move_resize_ms", 0) / 1000
                moves[key] = dict(
                    cost_s=cost,
                    tail_s=tail,
                    migration_ms=r["migration_ms"],
                    pause_ms=r["migration_pause_ms"],
                )
        else:
            raise ValueError("expected independent fixed or move calibration")
    rates = {
        k: {b: fmean(d.values()) for b, d in cuts.items() if set(d) == set(SEEDS)}
        for k, cuts in groups.items()
    }
    if len(set(traces.values())) != len(SEEDS) or not moves or not any(rates.values()):
        raise ValueError("no measured moves or paired rates")
    return dict(conditions=common, rates=rates, moves=moves, sources=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("attempts", nargs="+", type=Path)
    args = parser.parse_args()
    profile = build(args.attempts)
    with args.output.open("x") as out:
        json.dump(profile, out, sort_keys=True, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
