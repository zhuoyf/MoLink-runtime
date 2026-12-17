# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regenerate the study tables from frozen plans and raw event logs."""

import argparse
import csv
import json
from pathlib import Path

from .audit import audit, check, exposure_balance
from .campaign import digest, name, read, read_trials, selection_path
from .design import grid, paired, select
from .paired_stats import compare, meets_threshold, order_randomization
from .pressure import pressure_settings
from .trial import Trial


def save_table(output, records):
    if not records:
        return
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def analyze(root, study, output):
    path = root / study
    manifest = read(path / "manifest.json")
    refs = read(root / "profile/reference.json")
    for filename in ("profile.json", "network.json", "reference.json", "capacity.json"):
        check(
            digest(root / "profile" / filename) == manifest["sha256"][filename],
            f"changed {filename}",
        )
    units = manifest["jobs"][0]["plan"]["units"]
    if manifest["version"] >= 2:
        check(
            manifest["pressure"] == pressure_settings(units, study), "changed pressure"
        )
    if study == "grid":
        expected = grid(read(root / "profile/capacity.json"), units)
    else:
        chosen = selection_path(root, study)
        check(digest(chosen) == manifest["selection"], "different training selection")
        expected = paired(study, units, read(chosen))
    check(expected == manifest["jobs"], "schedule differs from preregistration")

    runs, phases, moves, seconds, calibration = [], [], [], [], []
    for pos, (job, events) in enumerate(read_trials(path), 1):
        row, periods, migrations = audit(path / name(job), job, events, refs)
        runs.append(dict(position=pos, **row))
        phases.extend(periods)
        moves.extend(migrations)
        plan = Trial(**job["plan"])
        tokens = events[-1]["tokens"]
        if study == "grid":
            calibration.append((plan, tokens))
        for second, amount in enumerate(tokens):
            index = second // plan.period
            seconds.append(
                dict(
                    block=job["block"],
                    arm=row["arm"],
                    second=second,
                    phase=index,
                    gpu=plan.trace[index],
                    tokens=amount,
                )
            )
    incomplete = sorted(f.name for f in path.glob("incomplete-*"))
    report = dict(
        study=study,
        manifest=digest(path / "manifest.json"),
        trials=len(runs),
        seconds=sum(r["duration"] for r in runs),
        requests=sum(r["completed"] for r in runs),
        tokens=sum(r["tokens"] for r in runs),
        failures=sum(r["errors"] for r in runs),
        preemptions=sum(r["preemptions"] for r in runs),
        migrations=sum(r["migrations"] for r in runs),
        incomplete=incomplete,
    )
    if study == "grid":
        choice = select(calibration)
        saved = read(path / "selection.json")
        check(json.loads(json.dumps(choice)) == saved, "changed grid selection")
        report["selection"] = saved
    else:
        report["exposure_balance"] = exposure_balance(phases)
        methods = sorted({r["arm"] for r in runs} - {"static"})
        for method in methods:
            report[f"{method}_vs_static"] = compare(runs, method)
            if "adaptive" in methods and method != "adaptive":
                report[f"adaptive_vs_{method}"] = compare(runs, reference=method)
        if study == "main":
            report["order_randomization"] = order_randomization(runs)
            report["inclusive"] = compare(
                [dict(r, tps=r["inclusive_tps"]) for r in runs]
            )
            weak = {r["block"] for r in runs if r["slots"] < 0.99 * r["scheduled"]}
            retained = [r for r in runs if r["block"] not in weak]
            report["below_99_percent"] = sorted(weak)
            if len(retained) >= 6:
                report["matched_exposure"] = compare(retained)
            report["passes"] = meets_threshold(
                report["adaptive_vs_static"], not report["failures"] and not incomplete
            )
    output.mkdir(exist_ok=True, parents=True)
    for key, values in (
        ("runs", runs),
        ("phases", phases),
        ("moves", moves),
        ("seconds", seconds),
    ):
        save_table(output / f"{key}.csv", values)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root, args.study, args.output), indent=2))
