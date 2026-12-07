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
PEER_REFERENCE_UUID = "GPU-7c38f3bf-a658-8a4e-84ff-5a561957f78a"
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
        ("emnets", HEAD_HOST, "2200")
        if rank == 0 and not getattr(args, "dual_4090", False)
        else ("emnets-2", PEER_HOST, "301")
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


def gpu_uuid(args, rank):
    head = PEER_REFERENCE_UUID if getattr(args, "dual_4090", False) else HEAD_UUID
    return (head, PEER_UUID)[rank]


def check(args, rank, command):
    return subprocess.check_output(
        [*ssh(args, rank), shlex.join(command)],
        text=True,
        timeout=30,
    ).strip()


def wait_idle(args, ranks=(0, 1)):
    end = time.monotonic() + args.idle_timeout
    for _ in range(2):
        while True:
            occupants = []
            for rank in ranks:
                device = gpu_uuid(args, rank)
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
                else:
                    free, total = map(
                        int,
                        check(
                            args,
                            rank,
                            [
                                "nvidia-smi",
                                "-i",
                                device,
                                "--query-gpu=memory.free,memory.total",
                                "--format=csv,noheader,nounits",
                            ],
                        ).split(","),
                    )
                    if free < getattr(args, "gpu_memory_utilization", 0.8) * total:
                        occupants.append((device, f"{free}/{total} MiB free"))
            if not occupants:
                break
            if time.monotonic() >= end:
                raise RuntimeError(f"Selected GPUs are occupied: {occupants}")
            print(f"Waiting for GPUs: {occupants}", flush=True)
            time.sleep(15)
        time.sleep(1)


def docker_command(
    args, rank, name, head_overlay, env, entrypoint, mount=None, ipc=None
):
    if rank == 0 and not getattr(args, "dual_4090", False):
        repo = ROOT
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
        image = "molinkv1:0.4"
        mounts = ["--mount", f"type=bind,src={PEER_ROOT},dst={PEER_ROOT}"]
    device = gpu_uuid(args, rank)
    command = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--pull",
        "never",
        "--name",
        name,
        "--network",
        "host",
        "--ipc",
        ipc or "private",
        "--gpus",
        f"device={device}",
        "--workdir",
        str(repo),
        *mounts,
    ]
    if not ipc or ipc == "shareable":
        command += ["--shm-size", "1g"]
    if mount:
        command += ["--mount", f"type=bind,src={mount},dst=/experiment"]
    for key, value in {"CUDA_VISIBLE_DEVICES": device, **env}.items():
        command += ["-e", f"{key}={value}"]
    return [*command, "--entrypoint", "/bin/bash", image, *entrypoint]


def rank_command(args, rank, boundary, name, head_overlay, ipc=None):
    dual = getattr(args, "dual_4090", False)
    remote = dual or rank == 1
    model = PEER_ROOT / "model" / MODEL.name if remote else MODEL
    ip, nic = (PEER_HOST, "eno1") if remote else (HEAD_HOST, "enp7s0")
    env = {
        "VLLM_HOST_IP": ip,
        "NCCL_SOCKET_IFNAME": f"={nic}",
        "GLOO_SOCKET_IFNAME": nic,
        "MOLINK_MODE": getattr(args, "mode", "molink-static"),
        "MOLINK_PORT": str(args.api_port),
        "VLLM_PP_LAYER_PARTITION": f"{boundary},{32 - boundary}",
        "VLLM_PP_RECONFIGURE_STACK_SIZE": "2",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HF_HUB_OFFLINE": "1",
    }
    if dual:
        env.update(NCCL_CUMEM_HOST_ENABLE="0", NCCL_DEBUG="INFO")
    command = [
        "scripts/serve.sh",
        str(model),
        "--served-model-name",
        MODEL.name,
        "--nnodes",
        "2",
        "--node-rank",
        str(rank),
        "--master-addr",
        PEER_HOST if dual else HEAD_HOST,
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
        str(getattr(args, "gpu_memory_utilization", 0.8)),
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
    ]
    if blocks := getattr(args, "fixed_blocks", None):
        command.extend(("--num-gpu-blocks-override", str(blocks)))
    if rank:
        command.append("--headless")
    if resources := getattr(args, "resources", None):
        env.update(resources[rank])
        command = [resource_entrypoint(), "bash", *command]
    mount = args.mounts[rank] if getattr(args, "mounts", None) else None
    env.update(getattr(args, "server_env", {}))
    if mount and env["MOLINK_MODE"] == "manual":
        env["TMPDIR"] = "/experiment/snapshots"
        if rank:
            env["HETVLLM_RESOURCE_SNAPSHOT_DIR"] = "/experiment/snapshots"
        elif dual:
            env["HETVLLM_RESOURCE_MONITOR_LOG"] = "/experiment/snapshots"
    command.extend(getattr(args, "server_options", ()))
    return docker_command(args, rank, name, head_overlay, env, command, mount, ipc)


def resource_entrypoint():
    return "benchmarks/dynamic_pp/cross_host_resources.sh"


def start(command, log):
    with log.open("x") as output:
        return subprocess.Popen(
            command, stdout=output, stderr=output, start_new_session=True
        )


@contextlib.contextmanager
def servers(args, boundary, directory, overlay):
    name = f"molink-crosshost-{uuid.uuid4().hex[:12]}"
    dual = getattr(args, "dual_4090", False)
    ranks = []

    def stop_rank_logged(rank, container, process):
        try:
            stop_rank(args, rank, container, process, directory)
        except (OSError, subprocess.SubprocessError) as error:
            (directory / f"rank{rank}-stop.log").write_text(repr(error))

    def stop_tunnel(tunnel):
        if tunnel.poll() is None:
            stop_child(tunnel)

    with contextlib.ExitStack() as cleanup:
        for rank in (1, 0):
            container = f"{name}-rank{rank}" if dual else name
            ipc = ("shareable" if rank else f"container:{name}-rank1") if dual else None
            command = rank_command(args, rank, boundary, container, overlay, ipc)
            ranks.append(
                (
                    rank,
                    container,
                    start(
                        [*ssh(args, rank), shlex.join(command)],
                        directory / f"rank{rank}.log",
                    ),
                )
            )
            cleanup.callback(stop_rank_logged, *ranks[-1])
            if dual and rank == 1:
                for _ in range(30):
                    if ranks[-1][-1].poll() is not None:
                        raise RuntimeError(f"Rank 1 could not start. See {directory}")
                    with contextlib.suppress(subprocess.CalledProcessError):
                        if (
                            check(
                                args,
                                1,
                                [
                                    "docker",
                                    "inspect",
                                    "-f",
                                    "{{.State.Running}}",
                                    container,
                                ],
                            )
                            == "true"
                        ):
                            break
                    time.sleep(0.25)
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
        cleanup.callback(stop_tunnel, tunnel)
        url = f"http://127.0.0.1:{args.local_port}"
        deadline = time.monotonic() + args.load_timeout
        while time.monotonic() < deadline:
            for rank, _, process in ranks:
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


def stop_rank(args, rank, name, process, directory):
    try:
        result = subprocess.run(
            [*ssh(args, rank), shlex.join(["docker", "stop", "-t", "15", name])],
            capture_output=True,
            text=True,
            timeout=30,
        )
        (directory / f"rank{rank}-stop.log").write_text(result.stdout + result.stderr)
    finally:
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
    async def sample(rank):
        device = gpu_uuid(args, rank)
        result = await gpu_sample(ssh(args, rank), device)
        hostname = PEER_HOST if rank or getattr(args, "dual_4090", False) else HEAD_HOST
        return {**result[0], "index": rank, "gpu_uuid": device, "host": hostname}

    return await asyncio.gather(sample(0), sample(1))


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
