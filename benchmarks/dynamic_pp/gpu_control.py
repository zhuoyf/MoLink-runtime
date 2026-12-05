# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inspect GPU state and run a command under experiment-owned resource settings."""

import argparse
import csv
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

ENVIRONMENTS = {
    "H0": ((100, 100), None, None),
    "H1": ((100, 60), None, None),
    "H2": ((100, 60), 0.70, None),
    "H3": ((100, 40), 0.50, None),
    "H4": ((100, 100), 0.65, 0.50),
    "H2-stream": ((100, 60), None, None),
    "H3-stream": ((100, 40), None, None),
    "H4-stream": ((100, 100), None, 0.50),
}
BACKGROUND_DUTY = {"H2-stream": 0.35, "H3-stream": 0.60, "H4-stream": 0.60}
FIELDS = (
    "index,uuid,name,pci.bus_id,memory.total,memory.free,"
    "clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,"
    "power.draw,temperature.gpu,utilization.gpu"
)


def smi(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args], stderr=subprocess.STDOUT, text=True, timeout=10
    )


def query(category, fields):
    output = smi(f"--query-{category}={fields}", "--format=csv,noheader,nounits")
    return list(
        csv.DictReader(
            output.splitlines(), fieldnames=fields.split(","), skipinitialspace=True
        )
    )


def resources():
    return query("gpu", FIELDS)


def inspect():
    return {
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "gpus": resources(),
        "topology": smi("topo", "-m"),
        "supported_clocks": smi("-q", "-d", "SUPPORTED_CLOCKS"),
        "clocks": smi("-q", "-d", "CLOCK"),
        "power": smi("-q", "-d", "POWER"),
        "processes": query("compute-apps", "gpu_uuid,pid,used_gpu_memory"),
    }


def choose_clock(gpu, kind, ratio):
    supported = smi("-i", gpu["uuid"], "-q", "-d", "SUPPORTED_CLOCKS")
    if kind == "mem":
        supported = set(map(int, re.findall(r"Memory\s+: (\d+) MHz", supported)))
    else:
        # Compare against the core choices in the highest memory P-state.
        supported = set(
            map(
                int,
                re.findall(
                    r"Graphics\s+: (\d+) MHz",
                    re.split(r"\n\s+Memory\s+:", supported, maxsplit=2)[1],
                ),
            )
        )
    if not supported:
        raise RuntimeError(f"No supported {kind} clocks reported for {gpu['uuid']}")
    target = ratio * int(gpu[f"clocks.max.{kind}"])
    return min(supported, key=lambda clock: (abs(clock - target), clock))


def mps(env, *args, command=None):
    return subprocess.check_output(
        ["nvidia-cuda-mps-control", *args],
        env=env,
        input=command,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
    )


def verify(path, env, uuids, limits, clocks):
    """Check the ranks and UUIDs from the actual CUDA contexts."""
    rows = [
        json.loads(line.split("Experiment GPU ", 1)[1])
        for line in path.read_text().splitlines()
        if "Experiment GPU {" in line
    ]
    if len(rows) != 2 or sorted(row["pp_rank"] for row in rows) != [0, 1]:
        raise ValueError(f"Expected one CUDA context record per PP rank in {path}")
    for row in rows:
        rank = row["pp_rank"]
        if row["gpu_uuid"] != uuids[rank] or row["mps_percentage"] != limits[rank]:
            raise ValueError(f"{env} rank {rank} mapping or limit mismatch: {row}")
        nominal_limit = 84 * limits[rank] / 100
        if abs(row["visible_sm_count"] - nominal_limit) > 3:
            raise ValueError(f"{env} rank {rank} unexpected visible SM count: {row}")
    if clocks:
        # Idle clocks cannot establish whether the lock held under load.
        by_rank = {row["pp_rank"]: row for row in rows}
        for clock in clocks:
            row = by_rank[clock["rank"]]
            if abs(float(row[clock["kind"] + "_clock"]) - clock["mhz"]) > 25:
                raise ValueError(
                    f"Loaded clock missed the requested lock: {clock}, {row}"
                )
    return rows


def proc_start(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def stop_child(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def apply(args):
    args.state_dir.mkdir(parents=True, exist_ok=False)
    start = inspect()
    gpus = start["gpus"]
    if len(gpus) != 2 or any(not gpu["name"].endswith("3090 Ti") for gpu in gpus):
        raise RuntimeError("The experiment requires exactly two RTX 3090 Ti devices")
    uuids = [gpu["uuid"] for gpu in gpus]
    limits, memory, core = ENVIRONMENTS[args.environment]
    duty = BACKGROUND_DUTY.get(args.environment)
    if (memory or core) and not args.default_clocks:
        raise RuntimeError("Clock experiments require a confirmed default clock policy")
    if start["processes"] and ((memory or core or duty) or not args.shared_control):
        raise RuntimeError(f"CUDA contexts already exist: {start['processes']}")
    clocks = [
        {"rank": rank, "kind": kind, "mhz": choose_clock(gpus[rank], kind, ratio)}
        for rank, kind, ratio in ((0, "mem", memory), (1, "sm", core))
        if ratio
    ]
    state = {
        "environment": args.environment,
        "gpu_uuids": uuids,
        "limits": limits,
        "background": {"rank": 0, "duty": duty, "mps_percentage": 25} if duty else None,
        "requested_clock_locks": clocks,
        "initial": start,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    (args.state_dir / "settings.json").write_text(json.dumps(state, indent=2) + "\n")
    env = dict(os.environ)
    env.pop("CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING", None)
    env.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(uuids),
        PYTHONPATH=os.pathsep.join(
            filter(None, [str(Path.cwd()), env.get("PYTHONPATH")])
        ),
        CUDA_MPS_LOG_DIRECTORY=str(args.state_dir.resolve()),
        MOLINK_EXPERIMENT_STATE=str((args.state_dir / "settings.json").resolve()),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_WORKER_MPS_ACTIVE_THREAD_PERCENTAGES=",".join(map(str, limits)),
    )
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise RuntimeError("Specify the child command after --")
    result = {"clock_commands": []}
    try:
        with ExitStack() as cleanup:
            for clock in clocks:
                uuid = uuids[clock["rank"]]
                mhz = clock["mhz"]
                flag, reset = (
                    ("-lmc", "-rmc") if clock["kind"] == "mem" else ("-lgc", "-rgc")
                )
                result["clock_commands"].append(smi("-i", uuid, flag, f"{mhz},{mhz}"))
                cleanup.callback(smi, "-i", uuid, reset)
            pipes = cleanup.enter_context(
                tempfile.TemporaryDirectory(prefix="molink-mps-", dir="/tmp")
            )
            env["CUDA_MPS_PIPE_DIRECTORY"] = pipes
            mps(env, "-d")
            cleanup.callback(mps, env, command="quit\n")
            if duty:
                import time

                ready = (args.state_dir / "stream-ready.json").resolve()
                with (args.state_dir / "stream.log").open("x") as log:
                    stream = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "benchmarks.dynamic_pp.memory_stream",
                            "--duty",
                            str(duty),
                            "--ready",
                            str(ready),
                        ],
                        env={**env, "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "25"},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                cleanup.callback(stop_child, stream)
                deadline = time.monotonic() + 30
                while (
                    not ready.exists()
                    and stream.poll() is None
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.25)
                if not ready.exists():
                    raise RuntimeError("Background memory stream failed to initialize")
            process = subprocess.Popen(command, env=env, start_new_session=True)
            cleanup.callback(stop_child, process)
            pid = os.getpid()
            (args.state_dir / "controller.json").write_text(
                json.dumps({"pid": pid, "start": proc_start(pid)}) + "\n"
            )
            result["child_status"] = process.wait()
    except subprocess.CalledProcessError as error:
        result["error"] = error.output
        raise RuntimeError(error.output.strip()) from error
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        result["final_gpus"] = resources()
        (args.state_dir / "exit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result["child_status"]


def interrupt(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inspect")
    restore = commands.add_parser("restore")
    restore.add_argument("state_dir", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("state_dir", type=Path)
    check.add_argument("worker_log", type=Path)
    launch = commands.add_parser("apply")
    launch.add_argument("--environment", required=True, choices=ENVIRONMENTS)
    launch.add_argument("--state-dir", required=True, type=Path)
    launch.add_argument("--default-clocks", action="store_true")
    launch.add_argument(
        "--shared-control",
        action="store_true",
        help=("Allow clock-unmodified exploratory H0/H1 runs with existing contexts."),
    )
    launch.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "inspect":
        print(json.dumps(inspect(), indent=2))
    elif args.action == "verify":
        data = json.loads((args.state_dir / "settings.json").read_text())
        print(
            json.dumps(
                verify(
                    args.worker_log,
                    data["environment"],
                    data["gpu_uuids"],
                    data["limits"],
                    data["requested_clock_locks"],
                ),
                indent=2,
            )
        )
    elif args.action == "restore":
        if (args.state_dir / "exit.json").is_file():
            return
        data = json.loads((args.state_dir / "controller.json").read_text())
        if proc_start(data["pid"]) != data["start"]:
            raise RuntimeError("Experiment controller PID no longer matches")
        os.kill(data["pid"], signal.SIGTERM)
    else:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, interrupt)
        sys.exit(apply(args))


if __name__ == "__main__":
    main()
