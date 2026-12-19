# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare fixed, manual and adaptive pipeline partitions under GPU contention."""

import argparse
import asyncio
import json
import os
import signal
from dataclasses import asdict
from pathlib import Path

import pynvml as nv

from .design import SEEDS, calibrate, comparisons, grid, summarize
from .pressure import Competitor
from .server import prepare, serve, wait_for_gpus
from .trial import measure


def run(args, folder, trial, competitor, rates):
    path = folder / f"{trial.seed}-{trial.method}-{trial.cut}"
    output = path / "run.json"
    plan = asdict(trial)
    if output.exists():
        row = json.loads(output.read_text())
        if row["plan"] != plan or row["model"] != str(args.model):
            raise ValueError(f"Different run at {path}. Use a new --out directory.")
        return row

    print(f"Starting {path}", flush=True)
    wait_for_gpus(competitor.devices)
    path.mkdir(parents=True)
    with serve(args, path, trial.method, trial.cut) as url:
        result = asyncio.run(measure(url, trial, competitor, rates))
    start = result.pop("start")
    moves = []
    for log in (path / "migrations").glob("*/transaction.log"):
        move = json.loads(log.read_text())
        if move["status"] != "resumed":
            raise RuntimeError(f"Migration did not resume. See {log}")
        counters = move["output_counters"]
        moves.append(
            dict(
                start_s=counters["start"]["time"] - start,
                end_s=counters["end"]["time"] - start,
                boundary=move["boundary"],
                pause_ms=move["pause_ms"],
                total_ms=move["total_ms"],
            )
        )
    moves.sort(key=lambda m: m["start_s"])
    row = dict(model=str(args.model), plan=plan, migrations=moves, **result)
    output.write_text(json.dumps(row, allow_nan=False))
    if row["extra_fraction"] is not None and row["extra_fraction"] < 0.99:
        print(f"Only {row['extra_fraction']:.1%} of the extra GPU work ran at {path}")
    print(
        f"{trial.method}: {row['tps']:.2f} tok/s, {len(moves)} migrations", flush=True
    )
    return row


def main():
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.overheads.molink_pp", description=__doc__
    )
    parser.add_argument("stages", nargs="+", choices=["prepare", "grid", *SEEDS])
    parser.add_argument("--model", type=Path, required=True, help="Local Llama 3.1 8B")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=27410)
    parser.add_argument("--blocks", type=int, help="Limit paired blocks for a pilot")
    args = parser.parse_args()
    args.model, args.out = args.model.resolve(), args.out.resolve()
    if not (args.model / "config.json").is_file():
        parser.error("--model must be a local checkpoint directory")
    if args.blocks is not None and args.blocks < 1:
        parser.error("--blocks must be positive")

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1") != "0,1":
        parser.error("this benchmark requires dedicated GPUs 0 and 1")
    nv.nvmlInit()
    devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(2)]
    competitor = None
    cuts = args.out / "profile/cuts.json"
    calibration = args.out / "grid/rates.json"
    for stage in args.stages:
        if stage == "prepare":
            wait_for_gpus(devices)
            prepare(args)
            continue
        if not cuts.exists():
            parser.error("run prepare first")
        rates = {}
        if stage == "grid":
            trials = grid(json.loads(cuts.read_text()))
        else:
            if stage != "endurance":
                if not calibration.exists():
                    parser.error("run grid before comparisons")
                rates = {
                    int(k): v for k, v in json.loads(calibration.read_text()).items()
                }
            trials = comparisons(stage, rates, args.blocks)

        folder = args.out / stage
        rows = []
        for trial in trials:
            if competitor is None:
                wait_for_gpus(devices)
                competitor = Competitor(devices)
            rows.append(run(args, folder, trial, competitor, rates))
        if stage == "grid":
            calibration.write_text(json.dumps(calibrate(rows), indent=2))
        elif not rows:
            print("The calibrated fixed cut is already 16/16. Skipping even.")
        elif stage != "endurance":
            summary = summarize(rows)
            weak = {
                r["plan"]["seed"]
                for r in rows
                if r["extra_fraction"] is not None and r["extra_fraction"] < 0.99
            }
            if weak:
                summary["below_99_percent"] = sorted(weak)
                matched = [r for r in rows if r["plan"]["seed"] not in weak]
                if matched:
                    summary["matched_exposure"] = summarize(matched)
            (folder / "summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
