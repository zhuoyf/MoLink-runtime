# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Freeze, run, and audit a local two-GPU MoLink benchmark."""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from .design import grid, paired, select
from .portfolio import control
from .pressure import DEFAULT_UNITS, SUSTAINED_UNITS, Competitor, pressure_settings
from .server import ROOT, serve
from .trial import Trial, measure

FILES = ("profile.json", "network.json", "reference.json", "capacity.json")


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read(path):
    return json.loads(path.read_text())


def name(job):
    return job["block"] + "-" + job.get("method", job["plan"]["arm"])


def fingerprint(root, study):
    package = Path(__file__).parent
    sources = [
        package / f"{stem}.py" for stem in ("pressure", "server", "trial", "workload")
    ]
    sources.extend([ROOT / "scripts/serve.sh", package.parent / "molink_serving.py"])
    if study != "grid":
        sources.extend([package / "design.py", package / "portfolio.py"])
        runtime = ROOT / "vllm/distributed/pp_reconfigure/adaptive"
        sources.extend(runtime.glob("*.py"))
    return {
        **{p.name: digest(p) for p in sources},
        **{f: digest(root / "profile" / f) for f in FILES},
    }


def selection_path(root, study):
    base = root / "v1" if study == "sustained" else root
    return base / "grid/selection.json"


def freeze(root, study, units, config):
    pressure = pressure_settings(units, study)
    if study == "grid":
        jobs = grid(read(root / "profile/capacity.json"), units)
    else:
        choice = read(selection_path(root, study))
        jobs = paired(study, units, choice)
    if not jobs or len({name(j) for j in jobs}) != len(jobs):
        raise ValueError("empty or duplicate trial schedule")
    folder = root / study
    folder.mkdir()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    manifest = dict(
        version=2,
        pressure=pressure,
        study=study,
        timestamp=time.time(),
        commit=commit.strip(),
        sha256=fingerprint(root, study),
        optimizer=config,
        jobs=jobs,
    )
    if study != "grid":
        manifest["selection"] = digest(selection_path(root, study))
    write(folder / "manifest.json", manifest)
    print(study, len(jobs), "runs", digest(folder / "manifest.json"))


def read_trials(folder):
    manifest = read(folder / "manifest.json")
    for job in manifest["jobs"]:
        path = folder / name(job)
        summary = read(path / "done.json")
        if digest(path / "events.jsonl") != summary["sha256"]:
            raise ValueError(f"changed events for {path}")
        events = [
            json.loads(s) for s in (path / "events.jsonl").read_text().splitlines()
        ]
        if (events[0]["kind"], events[0]["plan"]) != ("start", job["plan"]):
            raise ValueError(f"unexpected trial at {path}")
        if events[-1]["kind"] != "final" or events[-1]["errors"]:
            raise ValueError(f"failed or incomplete trial at {path}")
        yield job, events


def selection(root):
    folder = root / "grid"
    result = select(
        (Trial(**job["plan"]), events[-1]["tokens"])
        for job, events in read_trials(folder)
    )
    write(folder / "selection.json", result)
    print(json.dumps(result, indent=2))


async def execute(root, study, model, port, retry=None):
    folder = root / study
    manifest = read(folder / "manifest.json")
    if manifest["study"] != study or manifest["sha256"] != fingerprint(root, study):
        raise ValueError("different experiment, measurement code or profile")
    units = manifest["jobs"][0]["plan"]["units"]
    if manifest.get("pressure") != pressure_settings(units, study):
        raise ValueError("different pressure configuration")
    if study != "grid" and manifest["selection"] != digest(selection_path(root, study)):
        raise ValueError("different calibration")
    competitor = Competitor(manifest["pressure"]["base_repeats"])
    profile = root / "profile/profile.json"
    refs = read(root / "profile/reference.json")
    for i, job in enumerate(manifest["jobs"], 1):
        path = folder / name(job)
        if (path / "done.json").exists():
            if digest(path / "events.jsonl") != read(path / "done.json")["sha256"]:
                raise ValueError(f"changed completed run {path}")
            continue
        if path.exists():
            if not retry or retry[0] != path.name or not retry[1].strip():
                raise RuntimeError(f"inspect unfinished run before retry: {path}")
            failed = folder / f"incomplete-{path.name}-{time.time_ns()}"
            path.rename(failed)
            write(failed / "retry.json", dict(reason=retry[1], time=time.time()))
            retry = None
        path.mkdir()
        plan = Trial(**job["plan"])
        print(i, "/", len(manifest["jobs"]), time.ctime(), path, flush=True)
        try:
            async with serve(
                path, plan, model, profile, manifest["optimizer"], port, competitor
            ) as url:
                if "portfolio" in job:
                    stop = asyncio.Event()
                    async with asyncio.TaskGroup() as group:
                        group.create_task(control(url, path, job["portfolio"], stop))
                        try:
                            result = await measure(url, path, plan, refs, competitor)
                        finally:
                            stop.set()
                else:
                    result = await measure(url, path, plan, refs, competitor)
            write(
                path / "done.json",
                dict(
                    sha256=digest(path / "events.jsonl"),
                    tps=result["tps"],
                    time=time.time(),
                ),
            )
        except BaseException:
            (path / "failure.txt").write_text(traceback.format_exc())
            raise
    print("Completed", study, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "select"])
    parser.add_argument(
        "study",
        choices=[
            "grid",
            "main",
            "open",
            "steady",
            "rapid",
            "even",
            "edge",
            "sustained",
            "alternating",
            "sustained_v2",
        ],
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--units", type=int)
    parser.add_argument("--config", type=json.loads, default={})
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int, default=27410)
    parser.add_argument("--retry", nargs=2, metavar=("RUN", "REASON"))
    args = parser.parse_args()
    if args.action == "freeze":
        if args.units is None:
            args.units = SUSTAINED_UNITS if args.study == "sustained" else DEFAULT_UNITS
        freeze(args.root, args.study, args.units, args.config)
    elif args.action == "select":
        if args.study != "grid":
            parser.error("selection requires grid data")
        selection(args.root)
    else:
        if not args.model or not args.model.is_dir():
            parser.error("specify the local --model directory")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
        asyncio.run(execute(args.root, args.study, args.model, args.port, args.retry))


if __name__ == "__main__":
    main()
