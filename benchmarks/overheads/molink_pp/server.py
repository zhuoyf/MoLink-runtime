# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fresh serving instance for each randomized trial on two dedicated GPUs."""

import asyncio
import json
import os
import signal
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp

from .pressure import CLOCK, readings
from .trial import Trial
from .workload import MODEL, rpc

ROOT = Path(__file__).resolve().parents[3]
COMMON = {
    "CUDA_VISIBLE_DEVICES": "0,1",
    "NCCL_BUFFSIZE": "1048576",
    "VLLM_MQ_MAX_CHUNK_BYTES_MB": "1",
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "VLLM_PP_RECONFIGURE_DIAGNOSTICS": "1",
    "HETVLLM_RESOURCE_MONITOR_INTERVAL": "0.5",
    "HETVLLM_RESOURCE_TIMING_STRIDE": "1",
    "VLLM_PP_ADAPTIVE_WINDOW": "15",
    "VLLM_PP_ADAPTIVE_INTERVAL": "5",
}
OPTIONS = [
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
    "2048",
    "--gpu-memory-utilization",
    "0.8",
    "--shutdown-timeout",
    "40",
    "--disable-uvicorn-access-log",
]


def environment(folder, trial: Trial, profile, config, port):
    active = trial.arm in ("adaptive", "compute-only")
    settings = {
        **COMMON,
        "MOLINK_MODE": "adaptive" if active else "manual",
        "PYTHONPATH": str(ROOT),
        "MOLINK_PORT": str(port),
        "VLLM_PP_LAYER_PARTITION": f"{trial.initial},{32 - trial.initial}",
        "VLLM_PP_RECONFIGURE_LOG_DIR": str(folder.resolve() / "migrations"),
    }
    if active:
        mode = "full" if trial.arm == "adaptive" else "compute-only"
        settings.update(
            VLLM_PP_ADAPTIVE_PROFILE=str(profile.resolve()),
            VLLM_PP_ADAPTIVE_MODE=mode,
            VLLM_PP_ADAPTIVE_LOG_DIR=str(folder.resolve() / "adaptive"),
            VLLM_PP_ADAPTIVE_CONFIG=json.dumps(config, sort_keys=True),
        )
    return settings


async def ready(url, process):
    deadline = CLOCK() + 240
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as client:
        while CLOCK() < deadline:
            if process.returncode is not None:
                raise RuntimeError(f"server exited before ready ({process.returncode})")
            try:
                await rpc(client, url, "/health")
                return
            except (aiohttp.ClientError, TimeoutError):
                await asyncio.sleep(0.5)
    raise TimeoutError("model startup timed out")


async def shutdown(process):
    if process.returncode is not None:
        raise RuntimeError(f"server exited unexpectedly ({process.returncode})")
    process.terminate()  # Signal only the API. The engine still needs its workers.
    try:
        await asyncio.wait_for(process.wait(), timeout=90)
    except TimeoutError:
        os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
        raise
    if process.returncode not in (0, -signal.SIGTERM):
        raise RuntimeError(f"abnormal server shutdown ({process.returncode})")


@asynccontextmanager
async def serve(folder, trial, model, profile, config, port, competitor):
    url = f"http://127.0.0.1:{port}"
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
    deadline = CLOCK() + 120
    while True:
        gpus = readings(competitor.handles)
        if all(g["temperature"] <= 75 and g["used_mib"] < 1536 for g in gpus):
            break
        if CLOCK() >= deadline:
            raise RuntimeError(f"waiting for idle GPUs timed out: {gpus}")
        await asyncio.sleep(2)

    settings = environment(folder, trial, profile, config, port)
    inherited = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("VLLM_", "MOLINK_", "HETVLLM_", "NCCL_"))
    }
    command = ["bash", "scripts/serve.sh", str(model.resolve()), *OPTIONS]
    start = time.time()
    with (folder / "server.log").open("x") as stream:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=ROOT,
            env={**inherited, **settings},
            start_new_session=True,
            stdout=stream,
            stderr=asyncio.subprocess.STDOUT,
        )
        lifecycle = {
            "time": start,
            "pid": process.pid,
            "command": command,
            "settings": settings,
            "before": gpus,
        }
        try:
            await ready(url, process)
            lifecycle["ready"] = time.time()
            yield url
        finally:
            lifecycle["stop"] = time.time()
            try:
                await shutdown(process)
            finally:
                lifecycle.update(exit=process.returncode, end=time.time())
                (folder / "lifecycle.json").write_text(json.dumps(lifecycle, indent=2))
