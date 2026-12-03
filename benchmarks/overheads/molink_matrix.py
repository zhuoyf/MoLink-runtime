# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the MoLink serving benchmark across models, capacity policies and modes."""

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager, suppress
from pathlib import Path

from molink_serving import measure

MODES = ("original", "native-matched", "molink-static", "monitor-only", "observe")
POLICIES = ("fixed-blocks", "fixed-budget")


@contextmanager
def serve(command, env, log_path, url):
    with log_path.open("w") as log:
        server = subprocess.Popen(
            command, env=env, stdout=log, stderr=log, start_new_session=True
        )
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline and server.poll() is None:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2):
                    break
            except (OSError, urllib.error.URLError):
                time.sleep(1)
        else:
            raise RuntimeError(f"server failed to become ready ({log_path})")
        yield
    finally:
        with suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGKILL)
            server.wait()


def cache_capacity(log_path, model_path, mode):
    log = log_path.read_text()
    tokens = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    if tokens is None:
        raise RuntimeError(f"KV capacity missing from {log_path}")
    blocks = int(tokens[1].replace(",", "")) // 16
    if mode in ("original", "native-matched"):
        model = json.loads((Path(model_path) / "config.json").read_text())
        heads = model.get("num_key_value_heads", model["num_attention_heads"])
        head_size = model.get(
            "head_dim", model["hidden_size"] // model["num_attention_heads"]
        )
        logical_bytes = blocks * 16 * model["num_hidden_layers"] * heads * head_size * 4
        physical_bytes = logical_bytes
    else:
        slabs = re.findall(
            r"MoLink KV slabs: blocks=\d+, logical_bytes=(\d+), physical_bytes=(\d+)",
            log,
        )
        if len(slabs) != 2:
            raise RuntimeError(f"expected both PP slab allocations in {log_path}")
        logical_bytes, physical_bytes = (sum(map(int, col)) for col in zip(*slabs))
    return {
        "blocks": blocks,
        "logical_bytes": logical_bytes,
        "physical_bytes": physical_bytes,
        "efficiency": logical_bytes / physical_bytes,
    }


def run(args):
    args.url = f"http://127.0.0.1:{args.port}"
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    env = {
        **os.environ,
        "MOLINK_PORT": str(args.port),
        "VLLM_PP_LAYER_PARTITION": "16,16",
    }
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    for model_path, blocks_profile, budget_profile in args.model_profile:
        args.model = Path(model_path).name
        for policy in args.policies:
            profile_path = (
                blocks_profile if policy == "fixed-blocks" else budget_profile
            )
            for mode in args.modes:
                name = f"{args.model}-{policy}-{mode}"
                log_path = args.out / f"{name}.log"
                env["MOLINK_MODE"] = mode
                env["VLLM_PP_ADAPTIVE_LOG_DIR"] = str(
                    (args.out / f"{name}-adaptive").resolve()
                )
                detailed = args.diagnostics and mode not in (
                    "original",
                    "native-matched",
                )
                env["VLLM_PP_RECONFIGURE_DIAGNOSTICS"] = str(int(detailed))
                if mode == "observe":
                    env["VLLM_PP_ADAPTIVE_PROFILE"] = str(Path(profile_path).resolve())
                common = [
                    str(Path(model_path).resolve()),
                    "--served-model-name",
                    args.model,
                    "--max-model-len",
                    str(args.max_model_len),
                    "--max-num-seqs",
                    str(max(args.concurrencies)),
                    "--max-num-batched-tokens",
                    str(args.max_batched_tokens),
                    "--block-size",
                    "16",
                    "--gpu-memory-utilization",
                    str(args.gpu_memory_utilization),
                    "--no-enable-prefix-caching",
                ]
                if policy == "fixed-blocks":
                    common += ["--num-gpu-blocks-override", str(args.fixed_blocks)]
                if mode == "original":
                    original_env = {
                        k: v
                        for k, v in env.items()
                        if not k.startswith(("MOLINK_", "HETVLLM_", "VLLM_PP_"))
                        and k
                        not in (
                            "VLLM_USE_V2_MODEL_RUNNER",
                            "VLLM_BATCH_INVARIANT",
                            "VLLM_USE_FLASHINFER_SAMPLER",
                        )
                    }
                    original_env["VLLM_PP_LAYER_PARTITION"] = "16,16"
                    command = [
                        str(args.original_python.resolve()),
                        "-I",
                        "-m",
                        "vllm.entrypoints.cli.main",
                        "serve",
                        *common,
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(args.port),
                        "--tensor-parallel-size",
                        "1",
                        "--pipeline-parallel-size",
                        "2",
                        "--distributed-executor-backend",
                        "mp",
                        "--dtype",
                        "bfloat16",
                        "--generation-config",
                        "vllm",
                    ]
                    server_env = original_env
                else:
                    command = ["bash", "scripts/serve.sh", *common]
                    server_env = env
                if args.shm_dir:
                    command = [
                        "proot",
                        "-b",
                        f"{args.shm_dir.resolve()}:/dev/shm",
                        *command,
                    ]
                print(f"Starting {name}", flush=True)
                with serve(command, server_env, log_path, args.url):
                    capacity = cache_capacity(log_path, model_path, mode)
                    for input_len in args.input_lengths:
                        for concurrency in args.concurrencies:
                            cell = argparse.Namespace(
                                **{
                                    **vars(args),
                                    "input_len": input_len,
                                    "concurrency": concurrency,
                                    "diagnostics": detailed,
                                }
                            )
                            for repeat in range(args.repeats):
                                prefix = f"{name}-i{input_len}-c{concurrency}"
                                result = asyncio.run(measure(cell))
                                result.update(
                                    mode=mode,
                                    policy=policy,
                                    repeat=repeat,
                                    kv_capacity=capacity,
                                )
                                result_path = args.out / f"{prefix}-r{repeat}.json"
                                result_path.write_text(
                                    json.dumps(result, default=str, indent=2) + "\n"
                                )
                                print(
                                    f"{prefix}-r{repeat} "
                                    f"{result['output_tokens_per_s']:.1f} output tok/s",
                                    flush=True,
                                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-profile",
        nargs=3,
        metavar=("MODEL", "FIXED_BLOCKS_PROFILE", "FIXED_BUDGET_PROFILE"),
        action="append",
        required=True,
    )
    parser.add_argument("--original-python", type=Path, required=True)
    parser.add_argument(
        "--shm-dir", type=Path, help="Back /dev/shm with this directory"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--input-lengths", nargs="+", type=int, default=(128, 2048))
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--concurrencies", nargs="+", type=int, default=(8, 32, 64))
    parser.add_argument("--fixed-blocks", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-batched-tokens", type=int, default=2048)
    parser.add_argument("--warmup", type=float, default=30)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--slo-ttft-ms", type=float, required=True)
    parser.add_argument("--slo-tpot-ms", type=float, required=True)
    args = parser.parse_args()
    if "observe" in args.modes:
        for _, blocks_profile, budget_profile in args.model_profile:
            for policy, profile in zip(POLICIES, (blocks_profile, budget_profile)):
                if policy in args.policies and not Path(profile).is_file():
                    parser.error(f"{policy} Observe profile unavailable: {profile}")
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    run(args)


if __name__ == "__main__":
    main()
