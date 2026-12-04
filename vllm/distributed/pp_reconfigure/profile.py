# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrate representative PP workloads against a running local server."""

import argparse
import asyncio
import itertools
import json
import time
from collections import defaultdict
from contextlib import suppress
from pathlib import Path

import aiohttp

from vllm.distributed.pp_reconfigure.adaptive.model import (
    PerformanceModel,
    model_fingerprint,
)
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


DEFAULT_WORKLOADS = [
    {"phase": "prefill", "batch": 4, "context": 256},
    {"phase": "prefill", "batch": 8, "context": 768},
    {"phase": "decode", "batch": 4, "context": 256, "output": 48},
    {"phase": "decode", "batch": 12, "context": 1024, "output": 64},
    {
        "phase": "mixed",
        "batch": 6,
        "context": 256,
        "output": 48,
        "prefill_batch": 2,
        "prefill_context": 512,
    },
    {
        "phase": "mixed",
        "batch": 8,
        "context": 768,
        "output": 64,
        "prefill_batch": 4,
        "prefill_context": 768,
    },
]


def calibration_plan(options, scheduler, total, stack, initial):
    legal = partition_boundaries(total, stack)
    defaults = {
        "workloads": DEFAULT_WORKLOADS,
        "min_samples": 8,
        "max_rounds": 12,
        "boundaries": [
            min(legal, key=lambda b: abs(b - total * f)) for f in (0.375, 0.5, 0.625)
        ],
    }
    if set(options) - defaults.keys():
        raise ValueError("unknown calibration plan option")
    plan = {**defaults, **options}
    if (
        type(plan["min_samples"]) is not int
        or plan["min_samples"] < 2
        or type(plan["max_rounds"]) is not int
        or plan["max_rounds"] < 1
    ):
        raise ValueError(
            "calibration requires repeated samples and positive round limit"
        )
    boundaries = plan["boundaries"]
    if (
        not isinstance(boundaries, list)
        or initial not in legal
        or any(type(b) is not int or b not in legal for b in boundaries)
        or not any(b != initial for b in boundaries)
    ):
        raise ValueError("calibration requires a distinct stack-aligned boundary")
    plan["boundaries"] = list(dict.fromkeys([initial, *boundaries]))
    workloads = plan["workloads"]
    if not isinstance(workloads, list) or not all(
        isinstance(w, dict) for w in workloads
    ):
        raise ValueError("workloads must be a list of shape objects")
    phases = set()
    for work in workloads:
        phase = work.get("phase")
        if phase not in ("prefill", "decode", "mixed"):
            raise ValueError("unknown calibration workload phase")
        phases.add(phase)
        fields = {"batch", "context"}
        if phase != "prefill":
            fields.add("output")
        if phase == "mixed":
            fields.update(("prefill_batch", "prefill_context"))
        if set(work) != fields | {"phase"} or any(
            type(work[k]) is not int or work[k] < 1 for k in fields
        ):
            raise ValueError(f"invalid {phase} calibration workload shape")
        if (
            (phase != "prefill" and work["output"] < 2)
            or work["batch"] + work.get("prefill_batch", 0) > scheduler["max_num_seqs"]
            or max(
                work["context"] + work.get("output", 1),
                work.get("prefill_context", 0) + 1,
            )
            > scheduler["max_model_len"]
        ):
            raise ValueError(f"calibration shape exceeds server limits: {work}")
    if phases != {"prefill", "decode", "mixed"}:
        raise ValueError("calibration needs prefill, decode and mixed workloads")
    return plan


async def run_workload(control, work):
    first_token = asyncio.Event() if work["phase"] == "mixed" else None
    async with asyncio.TaskGroup() as group:
        group.create_task(
            generate(
                control,
                work["batch"],
                work["context"],
                work.get("output", 1),
                first_token,
            )
        )
        if first_token is not None:
            await asyncio.wait_for(first_token.wait(), 30)
            await generate(control, work["prefill_batch"], work["prefill_context"], 1)


async def ready(control, boundary=None):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        reports = await control.resources()
        if (
            len(reports["workers"]) == 2
            and not reports["migration_active"]
            and (boundary is None or reports["boundary"] == boundary)
            and all("sample_error" not in w["metrics"] for w in reports["workers"])
        ):
            return reports
        await asyncio.sleep(0.2)
    raise RuntimeError(f"missing resource snapshots for boundary {boundary}")


async def collect_workload(
    control, scheduler, plan, boundary, work, *, samples_out=None
):
    started = time.monotonic()
    phase = work["phase"]
    samples = [defaultdict(dict), defaultdict(dict)]
    paired = []
    peak = 0
    for _ in range(plan["max_rounds"]):

        async def sample():
            nonlocal peak
            reports = await ready(control, boundary)
            scheduler.ingest(
                reports, reports["configuration_version"], learn_compute=False
            )
            peak = max(peak, reports["scheduler_kv_used_blocks"])
            for worker in reports["workers"]:
                for row in worker["metrics"]["workload_samples"]:
                    if (
                        row["dispatched"] >= started
                        and row["phase"] == phase
                        and 0 < row["gpu_ms"] < 60000
                        and (
                            phase != "decode"
                            or (
                                row["context"] >= work["context"]
                                and 2 * row["batch"] >= work["batch"]
                            )
                        )
                    ):
                        samples[worker["stage"]][row["bucket"]][row["sequence"]] = row
                        peak = max(peak, row["used_blocks"])

        async with asyncio.TaskGroup() as group:
            job = group.create_task(run_workload(control, work))
            while not job.done():
                await sample()
                await asyncio.wait({job}, timeout=0.25)
        # A worker's current file can predate the final CUDA events.
        deadline = (
            time.monotonic() + scheduler.model.conditions["sample_interval"] + 0.25
        )
        while time.monotonic() < deadline:
            await sample()
            paired = [
                key
                for key in samples[0].keys() & samples[1].keys()
                if min(len(stage[key]) for stage in samples) >= plan["min_samples"]
            ]
            if paired:
                break
            await asyncio.sleep(0.25)
        if paired:
            break

    if not paired:
        counts = [{key: len(rows) for key, rows in stage.items()} for stage in samples]
        raise RuntimeError(
            f"insufficient paired samples at boundary {boundary}, {work}: {counts}"
        )
    for stage, layers in enumerate(
        (boundary, scheduler.model.conditions["total_layers"] - boundary)
    ):
        for key in paired:
            rows = sorted(samples[stage][key].values(), key=lambda row: row["sequence"])
            if samples_out is not None:
                samples_out[stage].extend(rows)
            for row in rows:
                scheduler.model.observe_compute(
                    stage, layers, key, row["gpu_ms"], row["timestamp"]
                )
    return {
        "boundary": boundary,
        "workload": work,
        "peak_used_blocks": peak,
        "bucket_samples": {
            key: [len(stage[key]) for stage in samples] for key in sorted(paired)
        },
    }


async def calibrate_migration(control, scheduler, boundary, target, work):
    first_token = asyncio.Event()
    finished = asyncio.Event()

    async def sustain_decode():
        while not finished.is_set():
            await generate(
                control, work["batch"], work["context"], work["output"], first_token
            )

    async with asyncio.TaskGroup() as group:
        group.create_task(sustain_decode())
        try:
            await asyncio.wait_for(first_token.wait(), 30)
            deadline = time.monotonic() + 15
            while True:
                reports = await ready(control, boundary)
                state = scheduler.ingest(
                    reports, reports["configuration_version"], learn_compute=False
                )
                if state.running and state.observed_seconds and state.decode_tokens:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("no decode window for migration calibration")
                await asyncio.sleep(0.25)
            result = await control.reconfigure(target)
            scheduler.observe_migration(state, target, result)
        finally:
            finished.set()
    return result


async def profile(control, args, out, initial):
    path = out / "profile.json"
    config = json.loads(Path(args.model, "config.json").read_text())
    fingerprint = model_fingerprint(args.model)
    if fingerprint != initial["model_fingerprint"]:
        raise ValueError(
            "--model weights or configuration do not match the serving runtime"
        )
    workers = [w["metrics"] for w in initial["workers"]]
    if {w["stack_size"] for w in workers} != {args.stack}:
        raise ValueError("profile stack size must match the serving runtime")
    gpu_uuids = [w["gpu_uuid"] for w in workers]
    network_file = out / "network.json"
    network = json.loads(network_file.read_text()) if network_file.exists() else {}
    network_conditions = network.get("conditions")
    environment = workers[0]["profile_environment"]
    if network and (
        not network_conditions
        or network_conditions["gpu_uuids"] != gpu_uuids
        or network_conditions["cuda"] != environment["cuda"]
        or network_conditions["torch"] != environment["torch"]
        or network_conditions["environment"] != environment["link_environment"]
        or network_conditions["nccl"] != environment["nccl"]
    ):
        raise ValueError(
            "network profile environment does not match the running server"
        )

    scheduler_env = initial["profile_environment"]
    plan = calibration_plan(
        json.loads(Path(args.config).read_text()) if args.config else {},
        scheduler_env,
        config["num_hidden_layers"],
        args.stack,
        initial["boundary"],
    )
    conditions = {
        "model_fingerprint": fingerprint,
        "gpu_uuids": gpu_uuids,
        "workers": [w["profile_environment"] for w in workers],
        "scheduler": scheduler_env,
        "pp_payload_bytes_per_token": 2 * config["hidden_size"] * 2,
        "total_layers": config["num_hidden_layers"],
        "stack_size": args.stack,
        "dtype": workers[0]["dtype"],
        "batch_invariant": workers[0]["batch_invariant"],
        "compute_timing_scope": workers[0]["compute_timing_scope"],
        "sample_interval": initial["resource_sample_interval"],
        "network_conditions": network_conditions,
        "network_measurements": (
            [network["latency_seconds"], network["bytes_per_second"]]
            if network
            else None
        ),
        "plan": plan,
        "alpha": args.alpha,
    }
    if path.exists() and not args.force:
        with suppress(ValueError):
            saved = PerformanceModel.load(path)
            known = {k: v for k, v in saved.conditions.items() if k != "profile_clocks"}
            if saved.compute_baseline and known == conditions:
                print("Reusing matching profile", flush=True)
                return

    model = PerformanceModel(args.alpha)
    model.conditions = conditions
    if network:
        for metric in ("latency_seconds", "bytes_per_second"):
            model.update("network/" + metric, network[metric], time.time())
    scheduler = AdaptiveScheduler(
        None, None, None, OptimizerConfig(stack_size=args.stack), model=model
    )
    coverage = []
    calibration_clocks = [[], []]
    boundary = initial["boundary"]
    migration_load = min(
        (w for w in plan["workloads"] if w["phase"] == "decode"),
        key=lambda w: w["batch"] * w["context"],
    )
    for target in [*plan["boundaries"], initial["boundary"]]:
        if target != boundary:
            await calibrate_migration(
                control, scheduler, boundary, target, migration_load
            )
            boundary = target
        if boundary == initial["boundary"] and coverage:
            continue
        for work in plan["workloads"]:
            coverage.append(
                await collect_workload(control, scheduler, plan, boundary, work)
            )
            reports = await ready(control, boundary)
            for worker in reports["workers"]:
                samples = worker["metrics"]["workload_samples"]
                calibration_clocks[worker["stage"]].extend(
                    row["clocks"] for row in samples if row["phase"] == work["phase"]
                )
        print(
            f"Calibrated boundary {boundary}, {len(model.estimates)} estimates",
            flush=True,
        )
    from statistics import median

    conditions["profile_clocks"] = [
        [
            median(values) if values else 0
            for values in (
                [sample[index] for sample in stage if sample[index] > 0]
                for index in (0, 1)
            )
        ]
        for stage in calibration_clocks
    ]
    model.freeze_compute_baseline()
    model.save(path, coverage=coverage)


async def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600)
    ) as client:
        control = HTTPController(client, args.url.rstrip("/"))
        models = await control.request("GET", "/v1/models")
        control.model_name = models["data"][0]["id"]
        initial = await ready(control)
        boundary = initial["boundary"]
        try:
            await profile(control, args, out, initial)
        finally:
            current = await control.state()
            if current["boundary"] != boundary:
                await control.reconfigure(boundary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Local model directory")
    parser.add_argument("--out", default="runtime/profile")
    parser.add_argument("--stack", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--config", help="JSON workload and representative boundary plan"
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
