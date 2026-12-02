# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrate representative PP workloads against a running local server."""

import argparse
import asyncio
import hashlib
import itertools
import json
import time
from contextlib import suppress
from pathlib import Path

import aiohttp

from vllm.distributed.pp_reconfigure.adaptive.model import PerformanceModel
from vllm.distributed.pp_reconfigure.adaptive.optimizer import (
    OptimizerConfig,
    partition_boundaries,
)
from vllm.distributed.pp_reconfigure.adaptive.runtime import AdaptiveScheduler


class HTTPController:
    def __init__(self, client, url):
        self.client, self.url = client, url
        self.requests = itertools.count()

    async def request(self, method, path, body=None):
        async with self.client.request(method, self.url + path, json=body) as response:
            result = await response.json()
            if response.status != 200:
                raise RuntimeError(f"{response.status}: {result}")
            return result

    async def reconfigure(self, boundary):
        return await self.request(
            "POST", "/molink/reconfigure", {"boundary": boundary, "mode": "async"}
        )

    async def resources(self):
        return await self.request("GET", "/molink/resource_status")

    async def state(self):
        return await self.request("GET", "/molink/monitor")


async def generate(control, batch, context, output, started=None):
    async def one():
        request = next(control.requests)
        payload = {
            "model": control.model_name,
            "prompt": [100 + request % 30000] + [42] * (context - 1),
            "max_tokens": output,
            "temperature": 0,
            "seed": 42,
            "ignore_eos": True,
        }
        if started is None:
            result = await control.request("POST", "/v1/completions", payload)
            usage = result["usage"]
        else:
            payload.update(stream=True, stream_options={"include_usage": True})
            async with control.client.post(
                control.url + "/v1/completions", json=payload
            ) as response:
                response.raise_for_status()
                usage = None
                async for line in response.content:
                    if not line.startswith(b"data: {"):
                        continue
                    event = json.loads(line[6:])
                    if event.get("choices"):
                        started.set()
                    if event.get("usage"):
                        usage = event["usage"]
        if not usage or usage["completion_tokens"] != output:
            raise RuntimeError("calibration request did not complete")

    await asyncio.gather(*(one() for _ in range(batch)))


async def collect(control, scheduler, phase, boundary, started):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        reports = await control.resources()
        with suppress(ValueError):
            state = scheduler.ingest(reports, reports["configuration_version"])
            if state.boundary == boundary and all(
                any(
                    sample["phase"] == phase
                    and sample["timestamp"] >= started
                    and sample["layers"] == node.layers
                    for sample in worker["metrics"]["workload_samples"]
                )
                for worker, node in zip(
                    sorted(reports["workers"], key=lambda w: w["stage"]), state.nodes
                )
            ):
                return state
        await asyncio.sleep(0.5)
    raise RuntimeError(f"missing paired {phase} timing samples at boundary {boundary}")


async def typical_loads(control, scheduler, boundary):
    started = time.time()
    await generate(control, 1, 64, 1)
    await generate(control, 4, 192, 1)
    await collect(control, scheduler, "prefill", boundary, started)

    started = time.time()
    await generate(control, 1, 64, 32)
    await generate(control, 4, 192, 64)
    await collect(control, scheduler, "decode", boundary, started)

    started = time.time()
    first_token = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        group.create_task(generate(control, 4, 64, 128, first_token))
        await asyncio.wait_for(first_token.wait(), 30)
        await generate(control, 2, 384, 8)
    return await collect(control, scheduler, "mixed", boundary, started)


async def calibrate_migration(control, scheduler, boundary, target):
    first_token = asyncio.Event()
    finished = asyncio.Event()

    async def sustain_decode(started, done):
        while not done.is_set():
            await generate(control, 2, 64, 96, started)

    async with asyncio.TaskGroup() as group:
        group.create_task(sustain_decode(first_token, finished))
        try:
            await asyncio.wait_for(first_token.wait(), 30)
            state = await collect(
                control, scheduler, "decode", boundary, time.time() - 10
            )
            result = await control.reconfigure(target)
            reports = await control.resources()
            scheduler.observe_migration(
                state, target, result, reports.get("scheduler_output_tokens")
            )
        finally:
            finished.set()
    key = scheduler.optimizer.migration_key(
        boundary,
        target,
        abs(target - boundary)
        * state.nodes[0].transfer_bytes_per_block
        * state.nodes[0].used_blocks,
    )
    if scheduler.model.predict(key + "/interference") is None:
        scheduler.model.update(key + "/interference", 1.0, time.time())
    return result


async def profile(control, args, out, initial):
    path = out / "profile.json"
    config_file = Path(args.model, "config.json").read_bytes()
    config = json.loads(config_file)
    workers = sorted(initial["workers"], key=lambda w: w["stage"])
    if args.stack != workers[0].get("stack_size", args.stack):
        raise ValueError("profile stack size must match the serving runtime")
    gpu_uuids = [w["gpu_uuid"] for w in workers]
    network_file = out / "network.json"
    network = json.loads(network_file.read_text()) if network_file.exists() else {}
    if network.get("conditions", {}).get("gpu_uuids", gpu_uuids) != gpu_uuids:
        raise ValueError("network profile GPU order does not match the serving runtime")
    conditions = {
        "model": str(Path(args.model).resolve()),
        "config_sha256": hashlib.sha256(config_file).hexdigest(),
        "gpu_uuids": gpu_uuids,
        "pp_payload_bytes_per_token": 2 * config["hidden_size"] * 2,
        "total_layers": config["num_hidden_layers"],
        "block_size": workers[0]["block_size"],
        "kv_payload_bytes_per_layer_block": workers[0][
            "kv_payload_bytes_per_layer_block"
        ],
        "stack_size": args.stack,
        "dtype": workers[0]["dtype"],
        "batch_invariant": workers[0]["batch_invariant"],
        "compute_timing_scope": workers[0]["compute_timing_scope"],
        "source": "representative_live_profile",
        "network_conditions": network.get("conditions"),
    }
    if path.exists() and not args.force:
        with suppress(ValueError):
            if PerformanceModel.load(path, conditions).compute_baseline:
                print("Reusing matching profile", flush=True)
                return
    model = PerformanceModel(args.alpha)
    model.conditions = conditions
    if network:
        for metric in ("latency_seconds", "bytes_per_second"):
            model.update("network/" + metric, network[metric], network["timestamp"])
    scheduler = AdaptiveScheduler(
        None, None, None, OptimizerConfig(stack_size=args.stack), model=model
    )
    total = config["num_hidden_layers"]
    legal = partition_boundaries(total, args.stack)
    initial_boundary = workers[0]["layer_range"][1]
    if initial_boundary not in legal:
        raise ValueError("initial boundary is not stack aligned")
    anchors = sorted(
        {
            min(legal, key=lambda b: abs(b - total * fraction))
            for fraction in (0.375, 0.5, 0.625)
        }
    )
    boundary = initial_boundary
    scheduler.not_before = time.time()
    await typical_loads(control, scheduler, boundary)
    for target in [b for b in anchors if b != boundary] + [initial_boundary]:
        if target == boundary:
            continue
        await calibrate_migration(control, scheduler, boundary, target)
        boundary = target
        if boundary != initial_boundary:
            await typical_loads(control, scheduler, boundary)
        print(
            f"Calibrated boundary {boundary}, {len(model.estimates)} buckets",
            flush=True,
        )
    model.freeze_compute_baseline()
    model.save(path)


async def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600)
    ) as client:
        control = HTTPController(client, args.url.rstrip("/"))
        models = await control.request("GET", "/v1/models")
        control.model_name = models["data"][0]["id"]
        initial = await control.state()
        boundary = next(
            w["layer_range"][1] for w in initial["workers"] if w["stage"] == 0
        )
        try:
            await profile(control, args, out, initial)
        finally:
            current = await control.state()
            if (
                next(w["layer_range"][1] for w in current["workers"] if w["stage"] == 0)
                != boundary
            ):
                await control.reconfigure(boundary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Local model directory")
    parser.add_argument("--out", default="runtime/profile")
    parser.add_argument("--stack", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--force", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
