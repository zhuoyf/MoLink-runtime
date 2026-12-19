# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start a fresh local PP2 service per method and prepare its calibration inputs."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

import pynvml as nv

ROOT = Path(__file__).resolve().parents[3]
MODEL = "llama31"
BLOCKS = 2048


class TrialShutdown:
    """Let Uvicorn finish FastAPI lifespan while the engine can still answer RPCs."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            server = scope["app"].state.server
            asyncio.get_running_loop().add_signal_handler(
                signal.SIGUSR1, setattr, server, "should_exit", True
            )
        await self.app(scope, receive, send)


def environment():
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("VLLM_", "MOLINK_", "HETVLLM_", "NCCL_"))
    }
    env.update(
        PYTHONPATH=str(ROOT),
        CUDA_VISIBLE_DEVICES="0,1",
        NCCL_BUFFSIZE="1048576",
        VLLM_MQ_MAX_CHUNK_BYTES_MB="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        VLLM_BATCH_INVARIANT="1",
        VLLM_PP_RECONFIGURE_DIAGNOSTICS="1",
        HETVLLM_RESOURCE_MONITOR_INTERVAL="0.5",
        HETVLLM_RESOURCE_TIMING_STRIDE="1",
        VLLM_PP_ADAPTIVE_WINDOW="15",
        VLLM_PP_ADAPTIVE_INTERVAL="5",
        no_proxy="127.0.0.1,localhost",
    )
    return env


def wait_for_gpus(devices):
    for _ in range(60):
        if all(
            nv.nvmlDeviceGetTemperature(d, nv.NVML_TEMPERATURE_GPU) <= 75
            and nv.nvmlDeviceGetMemoryInfo(d).used < 1536 << 20
            for d in devices
        ):
            return
        time.sleep(2)
    raise RuntimeError("GPUs 0 and 1 must be idle and cool before starting")


@contextmanager
def serve(args, folder, method="static", cut=16):
    url = f"http://127.0.0.1:{args.port}"
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))

    env = environment()
    env.update(
        MOLINK_PORT=str(args.port),
        MOLINK_MODE="manual",
        VLLM_PP_LAYER_PARTITION=f"{cut},{32 - cut}",
        VLLM_PP_RECONFIGURE_LOG_DIR=str(folder / "migrations"),
    )
    if method in ("adaptive", "compute-only"):
        env.update(
            MOLINK_MODE="adaptive",
            VLLM_PP_ADAPTIVE_PROFILE=str(args.out / "profile/profile.json"),
            VLLM_PP_ADAPTIVE_MODE="full" if method == "adaptive" else method,
            VLLM_PP_ADAPTIVE_LOG_DIR=str(folder / "adaptive"),
        )

    command = [
        "bash",
        "scripts/serve.sh",
        args.model,
        "--served-model-name",
        MODEL,
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "16",
        "--max-num-batched-tokens",
        "512",
        "--block-size",
        "16",
        "--no-enable-prefix-caching",
        "--num-gpu-blocks-override",
        str(BLOCKS),
        "--gpu-memory-utilization",
        "0.8",
        "--shutdown-timeout",
        "40",
        "--disable-uvicorn-access-log",
        "--middleware",
        "benchmarks.overheads.molink_pp.server.TrialShutdown",
    ]
    log = folder / "server.log"
    with log.open("x") as stream:
        server = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    ready = False
    try:
        deadline = time.monotonic() + 240
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(url + "/health", timeout=2):
                    ready = True
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"Server did not become ready. See {log}")
        yield url
        if server.poll() is not None:
            raise RuntimeError(f"Server exited during the trial. See {log}")
    finally:
        if server.poll() is None:
            # The default SIGTERM path stops the engine before the scheduler.
            server.send_signal(signal.SIGUSR1 if ready else signal.SIGTERM)
            try:
                server.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
                raise
            if server.returncode not in (0, -signal.SIGTERM):
                raise RuntimeError(f"Abnormal shutdown. See {log}")


def prepare(args):
    folder = args.out / "profile"
    folder.mkdir(parents=True)
    module = "vllm.distributed.pp_reconfigure"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            "2",
            "-m",
            module + ".network_profile",
            "--output",
            folder / "network.json",
        ],
        env=environment(),
        check=True,
    )
    with serve(args, folder) as url:
        subprocess.run(
            [
                sys.executable,
                "-m",
                module + ".profile",
                "--url",
                url,
                "--model",
                args.model,
                "--out",
                folder,
                "--config",
                Path(__file__).with_name("plan.json"),
            ],
            env=environment(),
            check=True,
        )
        cuts = [16]
        for cut in range(2, 32, 2):
            if cut == 16:
                continue
            with urlopen(
                f"{url}/molink/migration_capacity?boundary={cut}", timeout=60
            ) as response:
                info = json.load(response)
            if info["feasible"] and info["capacity"] >= BLOCKS:
                cuts.append(cut)
    (folder / "cuts.json").write_text(json.dumps(sorted(cuts)))
