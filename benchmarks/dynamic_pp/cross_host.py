# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure static PP boundaries across one 3090 Ti and one 4090."""

import argparse
import asyncio
import contextlib
import datetime
import json
import math
import os
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from benchmarks.dynamic_pp.gpu_control import interrupt, stop_child
from benchmarks.dynamic_pp.oracle_analysis import rows_from, summarize
from benchmarks.dynamic_pp.partition_search import (
    commit,
    has_result,
    locked_directory,
    start_attempt,
    write_json,
)
from benchmarks.overheads.molink_matrix import cache_capacity
from benchmarks.overheads.molink_serving import gpu_sample, measure

ROOT = Path(__file__).resolve().parents[2]
HEAD_HOST = "10.130.151.14"
PEER_HOST = "10.130.151.13"
HEAD_UUID = "GPU-7adfc1a9-9985-fa9e-8d8e-d93ae9fcf6f9"
PEER_UUID = "GPU-f237f59f-1c36-786c-c8b6-7b792df241c8"
MODEL = Path("/workspace/model/Llama-3.1-8B")
PEER_ROOT = Path("/home/emnets-2/zyf/crosshost-3090ti-4090")
PARTITIONS = (16, 14, 18, 12, 20, 10, 22)
WORKLOADS = (128, 2048)
SSH_OPTIONS = (
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ConnectTimeout=8",
)


def ssh(args, rank):
    user, host, port = (
        ("emnets", HEAD_HOST, "2200") if rank == 0 else ("emnets-2", PEER_HOST, "301")
    )
    return [
        "ssh",
        "-i",
        str(args.identity),
        "-o",
        "IdentitiesOnly=yes",
        *SSH_OPTIONS,
        "-p",
        port,
        f"{user}@{host}",
    ]


def check(args, rank, command):
    return subprocess.check_output(
        [*ssh(args, rank), shlex.join(command)],
        text=True,
        timeout=30,
    ).strip()


def wait_idle(args):
    end = time.monotonic() + args.idle_timeout
    for _ in range(2):
        while True:
            occupants = []
            for rank, device in enumerate((HEAD_UUID, PEER_UUID)):
                query = check(
                    args,
                    rank,
                    [
                        "nvidia-smi",
                        "-i",
                        device,
                        "--query-compute-apps=pid,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                    ],
                )
                if query:
                    occupants.append((device, query))
            if not occupants:
                break
            if time.monotonic() >= end:
                raise RuntimeError(f"Selected GPUs are occupied: {occupants}")
            print(f"Waiting for GPUs: {occupants}", flush=True)
            time.sleep(15)
        time.sleep(1)


def rank_command(args, rank, boundary, name, head_overlay):
    if rank == 0:
        repo = ROOT
        model = MODEL
        ip, nic, device = HEAD_HOST, "enp7s0", HEAD_UUID
        image = "zyf-molink-image:latest"
        mounts = [
            "--mount",
            f"type=bind,src={head_overlay}/workspace,dst=/workspace",
            "--mount",
            f"type=bind,src={head_overlay}/root/.local/share/uv,"
            "dst=/root/.local/share/uv,readonly",
        ]
    else:
        repo = PEER_ROOT / "runtime"
        model = PEER_ROOT / "model" / MODEL.name
        ip, nic, device = PEER_HOST, "eno1", PEER_UUID
        image = "molinkv1:0.4"
        mounts = ["--mount", f"type=bind,src={PEER_ROOT},dst={PEER_ROOT}"]
    env = {
        "CUDA_VISIBLE_DEVICES": device,
        "VLLM_HOST_IP": ip,
        "NCCL_SOCKET_IFNAME": f"={nic}",
        "GLOO_SOCKET_IFNAME": nic,
        "MOLINK_MODE": "molink-static",
        "MOLINK_PORT": str(args.api_port),
        "VLLM_PP_LAYER_PARTITION": f"{boundary},{32 - boundary}",
        "VLLM_PP_RECONFIGURE_STACK_SIZE": "2",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HF_HUB_OFFLINE": "1",
    }
    command = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--name",
        name,
        "--network",
        "host",
        "--ipc",
        "private",
        "--shm-size",
        "1g",
        "--gpus",
        f"device={device}",
        "--workdir",
        str(repo),
        *mounts,
    ]
    for key, value in env.items():
        command += ["-e", f"{key}={value}"]
    command += [
        "--entrypoint",
        "/bin/bash",
        image,
        "scripts/serve.sh",
        str(model),
        "--served-model-name",
        MODEL.name,
        "--nnodes",
        "2",
        "--node-rank",
        str(rank),
        "--master-addr",
        HEAD_HOST,
        "--master-port",
        str(args.master_port),
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "64",
        "--max-num-batched-tokens",
        "2048",
        "--block-size",
        "16",
        "--gpu-memory-utilization",
        "0.8",
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
    ]
    if rank:
        command.append("--headless")
    return command


def start(command, log):
    with log.open("x") as output:
        return subprocess.Popen(
            command, stdout=output, stderr=output, start_new_session=True
        )


@contextlib.contextmanager
def servers(args, boundary, directory, overlay):
    name = f"molink-crosshost-{uuid.uuid4().hex[:12]}"
    ranks = []
    tunnel = None
    try:
        for rank in (1, 0):
            command = rank_command(args, rank, boundary, name, overlay)
            ranks.append(
                (
                    rank,
                    start(
                        [*ssh(args, rank), shlex.join(command)],
                        directory / f"rank{rank}.log",
                    ),
                )
            )
        head = ssh(args, 0)
        listener = f"127.0.0.1:{args.local_port}:127.0.0.1:{args.api_port}"
        tunnel = start(
            [
                *head[:-1],
                "-o",
                "ExitOnForwardFailure=yes",
                "-N",
                "-L",
                listener,
                head[-1],
            ],
            directory / "tunnel.log",
        )
        url = f"http://127.0.0.1:{args.local_port}"
        deadline = time.monotonic() + args.load_timeout
        while time.monotonic() < deadline:
            for rank, process in ranks:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Rank {rank} exited. See {directory}/rank{rank}.log"
                    )
            if tunnel.poll() is not None:
                raise RuntimeError(f"SSH tunnel exited. See {directory}/tunnel.log")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2):
                    break
            except (OSError, urllib.error.URLError):
                time.sleep(1)
        else:
            raise RuntimeError(f"Cross-host model startup timed out. See {directory}")
        yield url
    finally:
        if tunnel is not None and tunnel.poll() is None:
            stop_child(tunnel)
        for rank, process in reversed(ranks):
            result = subprocess.run(
                [*ssh(args, rank), shlex.join(["docker", "stop", "-t", "15", name])],
                capture_output=True,
                text=True,
                timeout=30,
            )
            with (directory / f"rank{rank}-stop.log").open("w") as log:
                log.write(result.stdout + result.stderr)
            if process.poll() is None:
                stop_child(process)


def smoke(url):
    payload = json.dumps(
        {
            "model": MODEL.name,
            "prompt": [1234] * 128,
            "max_tokens": 8,
            "temperature": 0,
            "ignore_eos": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as stream:
        response = json.load(stream)
    if response["usage"]["completion_tokens"] != 8:
        raise RuntimeError("Cross-host smoke response was incomplete")
    return response["usage"]


async def samples(args):
    head, peer = await asyncio.gather(
        gpu_sample(device=HEAD_UUID),
        gpu_sample(ssh(args, 1), PEER_UUID),
    )
    return [
        {**head[0], "index": 0, "gpu_uuid": HEAD_UUID, "host": HEAD_HOST},
        {**peer[0], "index": 1, "gpu_uuid": PEER_UUID, "host": PEER_HOST},
    ]


def run(args):
    out = args.out.resolve()
    revisions = {
        "commit": commit(),
        "environment": "3090Ti-4090-crosshost",
        "gpu_uuids": [HEAD_UUID, PEER_UUID],
        "fixed_blocks": None,
        "mode": "molink-static",
        "seconds": args.seconds,
        "warmup": args.warmup,
        "concurrency": args.concurrency,
        "output_len": 256,
        "seed": 1234,
        "partitions": list(args.partitions),
        "slo_ttft_ms": 1500,
        "slo_tpot_ms": 100,
        "model": MODEL.name,
    }
    with locked_directory(out):
        metadata = out / "config.json"
        if metadata.exists() and json.loads(metadata.read_text()) != revisions:
            raise ValueError(
                "Resume configuration changed. Choose a new output directory"
            )
        write_json(metadata, revisions)
        overlay = check(
            args,
            0,
            [
                "docker",
                "inspect",
                "--format",
                "{{.GraphDriver.Data.MergedDir}}",
                "zyf-molink",
            ],
        )
        if not overlay.startswith("/"):
            raise RuntimeError("Could not locate the local workspace bind mount")
        for boundary in args.partitions:
            pending = []
            for length in WORKLOADS:
                cell = (
                    out / f"molink-static-b{boundary}-i{length}-c{args.concurrency}-r0"
                )
                config = {
                    **revisions,
                    "input_len": length,
                    "boundary": boundary,
                    "repeat": 0,
                }
                if not has_result(cell, config, args.retry_failed):
                    pending.append((cell, config))
            if not pending:
                continue
            wait_idle(args)
            directory = start_attempt(out / f"servers-b{boundary}")
            print(f"Starting {boundary}/{32 - boundary}: {directory}", flush=True)
            try:
                with servers(args, boundary, directory, overlay) as url:
                    write_json(directory / "smoke.json", smoke(url))
                    capacity = cache_capacity(
                        directory / "rank0.log",
                        MODEL,
                        "molink-static",
                        directory / "rank1.log",
                    )
                    for cell, config in pending:
                        bench = argparse.Namespace(
                            **config,
                            diagnostics=False,
                            url=url,
                            request_timeout=180,
                            temperature=0,
                            top_k=-1,
                            top_p=1,
                        )
                        measured = asyncio.run(
                            measure(bench, sample_gpu=lambda: samples(args))
                        )
                        worst = (
                            args.concurrency
                            * math.ceil((config["input_len"] + 256) / 16)
                            + 1
                        )
                        valid = (
                            measured["output_tokens"] > 0
                            and not measured["failed_requests"]
                            and not measured["preemptions"]
                            and capacity["blocks"] >= worst
                        )
                        row = {
                            "config": config,
                            "status": "ok" if valid else "invalid",
                            "timestamp": datetime.datetime.now(
                                datetime.UTC
                            ).isoformat(),
                            "kv_capacity": capacity,
                            "metrics": measured,
                        }
                        write_json(start_attempt(cell) / "result.json", row)
                        throughput = measured["output_tokens_per_s"]
                        print(
                            f"{cell.name}: {throughput:.2f} output tok/s "
                            f"({row['status']})",
                            flush=True,
                        )
            except Exception as error:
                write_json(directory / "failure.json", {"reason": repr(error)})
                for cell, config in pending:
                    if not has_result(cell, config, False):
                        write_json(
                            start_attempt(cell) / "result.json",
                            {
                                "config": config,
                                "status": "failed",
                                "reason": repr(error),
                            },
                        )
                if not any(row["status"] == "ok" for row in rows_from(out)):
                    raise
            finally:
                summarize(
                    out,
                    out / "oracle",
                    WORKLOADS,
                    {128: 0.5, 2048: 0.5},
                    args.concurrency,
                    1,
                )
        if not any(row["status"] == "ok" for row in rows_from(out)):
            raise RuntimeError("No valid cross-host serving measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--api-port", type=int, default=18053)
    parser.add_argument("--local-port", type=int, default=18053)
    parser.add_argument("--master-port", type=int, default=29344)
    parser.add_argument("--load-timeout", type=float, default=480)
    parser.add_argument("--idle-timeout", type=float, default=600)
    parser.add_argument("--warmup", type=float, default=30)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument(
        "--partitions", type=int, nargs="+", choices=range(2, 32, 2), default=PARTITIONS
    )
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0 or args.seconds <= 0 or not 1 <= args.concurrency <= 64:
        parser.error("Require a positive measurement window and concurrency in 1..64")
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    if not os.environ.get("SSH_AUTH_SOCK") and not args.identity.is_file():
        parser.error("SSH identity is unavailable")
    run(args)


if __name__ == "__main__":
    main()
