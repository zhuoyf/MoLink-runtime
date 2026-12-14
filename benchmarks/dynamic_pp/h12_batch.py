# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four H12 migration probes and at most one calibration replay. Never held-out."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.dynamic_pp import gpu_control, h12, reclaim_calibration, replay
from benchmarks.dynamic_pp.partition_search import commit, load_json, write_json
from benchmarks.dynamic_pp.select_static import SEEDS
from benchmarks.dynamic_pp.workload_trace import Phase, make_open_trace

BRANCH = "experiment/preemptible-cloud-edge-pp"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def idle(uuids):
    for _ in range(6):
        require(not gpu_control.query("compute-apps", "pid"), "GPU in use")
        rows = gpu_control.query("gpu", "uuid,memory.used,utilization.gpu")
        require(
            [r["uuid"] for r in rows] == uuids and len(rows) == 2, "different GPU pair"
        )
        if all(
            int(r["memory.used"]) <= m and int(r["utilization.gpu"]) == 0
            for r, m in zip(rows, (24, 10))
        ):
            return rows
        time.sleep(2)
    raise RuntimeError("GPUs have not returned to idle")


def verify(version):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    require(
        git("branch", "--show-current") == BRANCH and commit() == version,
        "revision changed",
    )
    require(not git("status", "--porcelain", "--untracked-files=all"), "dirty tree")
    require(shutil.disk_usage(".").free > 5 * 2**30, "insufficient storage")


def audit(trial, seed, version, inputs, profile_hash):
    pilot = seed == h12.PILOT
    method = "full" if pilot else "profile-moves"
    a = trial / method / "b16" / "attempt-000"
    exit_info = load_json(trial / "control" / "exit.json")
    require(
        exit_info["child_status"] == 0
        and not exit_info["clock_commands"]
        and (trial / "after.txt").is_file(),
        "controller or cleanup failed",
    )
    cfg = load_json(a / "manifest.json")
    cli = cfg["cli"]
    warmup = 75 if pilot else h12.PROBES[seed][1]
    plan, trace, hashes = replay.inputs(
        inputs / "H12.json", inputs / "requests.jsonl", warmup
    )
    require(
        cfg["seed"] == seed
        and cfg["commit"] == version
        and cfg["plan"] == plan
        and cfg["initial_boundary"] == 16
        and cfg["warmup"] == warmup
        and cfg["strategy"] == ("D-Full" if pilot else "migration-calibration")
        and cfg.get("profile_sha256") == profile_hash
        and cfg["fixed_blocks"] == 4096
        and tuple(cli["candidates"]) == h12.CUTS
        and cli["drain_seconds"] == 600
        and all(cfg[k] == v for k, v in hashes.items()),
        "configuration drift",
    )
    data = load_json(a / "result.json")
    require(data["status"] == "ok", "invalid attempt")
    m = data["metrics"]
    q = m["requests"]
    require(
        len(q) == len(trace)
        and {r["request_id"] for r in q} == {r["request_id"] for r in trace}
        and all(
            r["received_tokens"] == 512 and r["tokens_sha256"] and "error" not in r
            for r in q
        )
        and not m["drain"]["censored_at_drain"]
        and not m["summary"]["failed_requests"]
        and len(m["throughput_bins"]) == plan["duration_s"]
        and sum(r["window_tokens"] for r in q if r["cohort_seconds"] < 0) == 0
        and sum(r["window_tokens"] for r in q)
        == m["summary"]["output_tokens"]
        == sum(b["output_tokens"] for b in m["throughput_bins"]),
        "request or cutoff audit",
    )
    rows = load_json(a / "timeline.json")
    leases = [r for r in rows if r["rank"] >= 0]
    hold = 80 if pilot else 8
    require(
        m["leases"]["valid"]
        and not m["handoff_misses"]
        and len(leases) == (4 if pilot else 8)
        and all(
            r["holder"]["reserved_bytes"][r["rank"]] == 12 << 30
            and 0 <= r["delivery_s"] <= 15
            and abs(r["held_s"] - hold) <= 0.5
            for r in leases
        )
        and all(
            not r["admission_blocked"] and r["used_after"] <= r["pool_after"]
            for r in rows
        )
        and rows[-1]["pool_after"] == 4096,
        "handoff or KV audit",
    )
    if pilot:
        require(
            all(
                r["decision"]["target"] == r["to"]
                or (r.get("decision_veto") and r["from"] == r["to"])
                for r in rows
            ),
            "unexplained placement",
        )
    else:
        require(
            [r["to"] for r in rows] == h12.cost_probe(seed)[1]
            and all(r["from"] != r["to"] and r["migration_ms"] > 0 for r in rows[1:]),
            "missing scripted transition",
        )
    fields = (
        "rank",
        "from",
        "to",
        "delivery_s",
        "held_s",
        "effective_ms",
        "migration_ms",
        "used_before_move",
        "pool_after",
        "decision",
        "decision_veto",
    )
    return dict(
        seed=seed,
        requests=len(q),
        drain=m["drain"],
        leases=m["leases"],
        result_sha256=sha(a / "result.json"),
        timeline_sha256=sha(a / "timeline.json"),
        events=[{k: r[k] for k in fields if k in r} for r in rows],
    )


def run(root, cal, *, first_only=False):
    version = commit()
    verify(version)
    root.mkdir(parents=True, exist_ok=True)
    calibration = [
        cal / f"{s}-b{b}" / "static" / f"b{b}" / "attempt-000"
        for s in SEEDS
        for b in h12.FIXED_CUTS
    ]
    cfg = load_json(calibration[0] / "manifest.json")
    require(
        load_json(cal / "selection.json")["decision"]["selection"] == "16/16",
        "S-Cal drift",
    )
    progress = root / "progress.json"
    info = (
        load_json(progress) if progress.exists() else dict(commit=version, complete={})
    )
    require(info["commit"] == version, "start a new batch for a different version")

    frozen = root / "matrix.json"
    if not frozen.exists():
        write_json(frozen, h12.evaluation_matrix())
    require(
        load_json(frozen) == json.loads(json.dumps(h12.evaluation_matrix())),
        "matrix drift",
    )
    info["matrix_sha256"] = sha(frozen)

    def record(stage, active=None, reason=None):
        info.update(
            stage=stage,
            active=active,
            reason=reason,
            pid=os.getpid(),
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        write_json(progress, info)
        print(info["timestamp"], stage, active, reason, flush=True)

    try:
        seeds = (31011,) if first_only else (*h12.PROBES, h12.PILOT)
        for seed in seeds:
            verify(version)
            pilot = seed == h12.PILOT
            method = "full" if pilot else "profile-moves"
            tag = str(seed)
            trial = root / tag
            inputs = root / f"input-{seed}"
            profile_hash = None
            env = os.environ.copy()
            if pilot:
                profile = reclaim_calibration.build(
                    calibration
                    + [
                        root / str(s) / "profile-moves" / "b16" / "attempt-000"
                        for s in h12.PROBES
                    ]
                )
                profile_path = root / "profile.json"
                if not profile_path.exists():
                    write_json(profile_path, profile)
                require(
                    load_json(profile_path) == json.loads(json.dumps(profile)),
                    "profile changed",
                )
                profile_hash = sha(profile_path)
                env["RECLAIM_PROFILE"] = str(profile_path)
                info["profile_sha256"] = profile_hash
            if tag in info["complete"]:
                require(
                    audit(trial, seed, version, inputs, profile_hash)
                    == info["complete"][tag],
                    "completed cell changed",
                )
                continue
            require(
                not trial.exists() and not (root / f"{tag}.log").exists(),
                "inspect prior attempt",
            )
            require(not (root / "STOP").exists(), "STOP requested")
            if not inputs.exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.dynamic_pp.replay",
                        str(inputs),
                        "--seed",
                        tag,
                        *([] if pilot else ["--move-sweep"]),
                    ],
                    check=True,
                )
            warmup = 75 if pilot else h12.PROBES[seed][1]
            env["WARMUP_S"] = str(warmup)
            event = inputs / "H12.json"
            trace = inputs / "requests.jsonl"
            plan, items, hashes = replay.inputs(event, trace, warmup)
            if pilot:
                require(
                    all(cfg[k] == v for k, v in hashes.items()),
                    "pilot must match S-Cal inputs",
                )
            else:
                planned = list(
                    make_open_trace([Phase(300, 1)], seed, h12.PROBES[seed][0], warmup)
                )
                require(
                    plan == h12.cost_probe(seed)[0]
                    and len(items) == len(planned)
                    and all(
                        r
                        == dict(
                            request_id=i,
                            at=t["at"],
                            input_len=2048,
                            output_len=512,
                            seed=t["seed"],
                        )
                        for i, (r, t) in enumerate(zip(items, planned))
                    ),
                    "probe changed",
                )
            info["before"] = idle(cfg["gpu_uuids"])
            info["input"] = dict(**hashes, requests=len(items))
            record("running", tag)
            with (root / f"{tag}.log").open("x") as log:
                code = subprocess.call(
                    [
                        "bash",
                        "benchmarks/dynamic_pp/run_replay.sh",
                        str(trial),
                        str(event),
                        str(trace),
                        method,
                        tag,
                        "16/16",
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            time.sleep(2)
            info["after"] = idle(cfg["gpu_uuids"])
            require(code == 0, f"nonzero exit {code}, inspect {tag}")
            verify(version)
            info["complete"][tag] = audit(trial, seed, version, inputs, profile_hash)
            record("between")
        record("first_verified" if first_only else "finished")
    except BaseException as exc:
        record("halted", reason=repr(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument(
        "--first-only",
        action="store_true",
        help="Audit 31011 and stop before any other cell",
    )
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.calibration, first_only=args.first_only)


if __name__ == "__main__":
    main()
