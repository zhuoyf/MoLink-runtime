# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect matched Llama forward timings across a fixed 16/16 PP split."""

import argparse
import asyncio
import itertools
import json
import math
import statistics
import time
from collections import Counter
from contextlib import asynccontextmanager

import aiohttp
import numpy as np

from benchmarks.dynamic_pp.partition_search import write_json
from benchmarks.dynamic_pp.pipeline_probe import compute_bubbles, kernel_intervals, span
from benchmarks.overheads.molink_serving import measure, scrape


def workloads():
    for tokens in (128, 512, 1024, 2048):
        yield {"phase": "prefill", "batch": 1, "context": tokens}
    for batch, context in itertools.product(
        (1, 8, 16, 32, 64), (128, 1024, 2048, 3072)
    ):
        yield {
            "phase": "decode",
            "batch": batch,
            "context": context,
            "output": 24 + 2 * math.ceil(batch * context / 2048),
        }
    for prefill, decode in itertools.product((128, 512, 1024), (8, 16, 32)):
        yield {
            "phase": "mixed",
            "batch": decode,
            "context": 512,
            "output": 48,
            "prefill_batch": 1,
            "prefill_context": prefill,
        }


def matches_shape(sample, work, *, exact=False):
    if work["phase"] != sample["phase"]:
        return False
    if work["phase"] == "prefill":
        return sample["prefill"] == work["context"] and sample["batch"] == 1
    decode = sample["decode"]
    if exact:
        if decode != work["batch"]:
            return False
    elif not decode <= work["batch"] <= 2 * decode:
        return False
    if work["phase"] == "decode":
        if decode != sample["batch"]:
            return False
        if exact:
            return sample["context"] == work["context"]
        return work["context"] <= sample["context"] < work["context"] + work["output"]
    return (
        sample["prefill"] == work["prefill_context"] and sample["batch"] == decode + 1
    )


def timing(values):
    mean = statistics.fmean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean_ms": mean,
        "p95_ms": float(np.percentile(values, 95)),
        "stddev_ms": deviation,
        "cv": deviation / mean,
    }


@asynccontextmanager
async def pause_for_admission(session, url):
    async with session.post(
        url + "/pause", params={"mode": "keep", "clear_cache": "false"}
    ) as response:
        response.raise_for_status()
    try:
        yield
    finally:
        async with session.post(url + "/resume") as response:
            response.raise_for_status()


async def wait_for_admission(session, url, waiting, running):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        async with session.get(url + "/molink/monitor") as response:
            response.raise_for_status()
            state = await response.json()
        if (state["waiting_requests"], state["running_requests"]) == (waiting, running):
            return
        await asyncio.sleep(0.1)
    raise RuntimeError(f"Expected {waiting} waiting and {running} running requests")


async def run_workload(session, url, model, work, decode_ready=None, *, exact=False):
    async def request(batch, context, length, ready=None):
        body = {
            "model": model,
            "prompt": [[100 + i] + [42] * (context - 1) for i in range(batch)],
            "max_tokens": length,
            "temperature": 0,
            "ignore_eos": True,
            "stream": ready is not None,
        }
        if ready is not None:
            body["stream_options"] = {"include_usage": True}
        async with session.post(url + "/v1/completions", json=body) as response:
            response.raise_for_status()
            if ready is None:
                output = (await response.json())["usage"]["completion_tokens"]
            else:
                active = set()
                output = 0
                async for line in response.content:
                    if not line.startswith(b"data: {"):
                        continue
                    event = json.loads(line[6:])
                    active.update(c["index"] for c in event.get("choices", ()))
                    if len(active) == batch:
                        ready.set()
                    output_data = event.get("usage")
                    if output_data:
                        output = output_data["completion_tokens"]
            if output != batch * length:
                raise RuntimeError(
                    f"Expected {batch * length} output tokens, got {output}"
                )
            if ready is not None and not ready.is_set():
                raise RuntimeError("The requested decode batch did not start")

    if work["phase"] == "prefill":
        for _ in range(6):
            await request(1, work["context"], 1)
    elif work["phase"] == "decode" and not exact:
        await request(work["batch"], work["context"], work["output"], decode_ready)
    elif exact:
        mixed = work["phase"] == "mixed"
        ready = asyncio.Event() if mixed else decode_ready
        async with asyncio.TaskGroup() as group:
            async with pause_for_admission(session, url):
                group.create_task(
                    request(
                        work["batch"],
                        work.get("prompt_context", work["context"]),
                        work["output"],
                        ready,
                    )
                )
                await wait_for_admission(session, url, work["batch"], 0)
            if mixed:
                await asyncio.wait_for(ready.wait(), 30)
                async with pause_for_admission(session, url):
                    group.create_task(
                        request(work["prefill_batch"], work["prefill_context"], 1)
                    )
                    await wait_for_admission(session, url, 1, work["batch"])
    else:
        ready = asyncio.Event()
        async with asyncio.TaskGroup() as group:
            group.create_task(
                request(work["batch"], work["context"], work["output"], ready)
            )
            await asyncio.wait_for(ready.wait(), 30)
            await request(work["prefill_batch"], work["prefill_context"], 1)


async def probe(url, model, out, snapshots, *, cases=None, exact=False):
    result = []
    cases = workloads() if cases is None else cases
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300)
    ) as session:

        async def ready():
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                reports = await snapshots()
                if len(reports) == 2 and all("sample_error" not in r for r in reports):
                    return reports
                await asyncio.sleep(0.2)
            raise RuntimeError("No valid snapshots from both PP ranks")

        initial = await ready()
        write_json(out.with_name("workers.json"), initial)
        cursors = [0, 0]
        for work in cases:
            trials = []
            errors = []
            for repeat in range(4):
                stages = [{}, {}]
                decode_ready = (
                    asyncio.Event()
                    if work["phase"] == "decode" and (exact or work["batch"] >= 16)
                    else None
                )
                stopped_early = False

                async def sample(stages=stages):
                    for worker in await ready():
                        stage = worker["stage"]
                        for row in worker["workload_samples"]:
                            if row["sequence"] > cursors[stage] and row["gpu_ms"] > 0:
                                stages[stage][row["dispatched"]] = row

                try:
                    async with asyncio.TaskGroup() as group:
                        job = group.create_task(
                            run_workload(
                                session, url, model, work, decode_ready, exact=exact
                            )
                        )
                        while not job.done():
                            await sample()
                            if decode_ready is not None and decode_ready.is_set():
                                common = Counter(
                                    stages[0][key]["decode"]
                                    for key in stages[0].keys() & stages[1].keys()
                                    if all(
                                        matches_shape(stage[key], work, exact=exact)
                                        for stage in stages
                                    )
                                )
                                needed = 1 if exact else 8
                                if max(common.values(), default=0) >= needed:
                                    stopped_early = job.cancel()
                                    break
                            await asyncio.wait({job}, timeout=0.20)
                except Exception as error:
                    errors.append(repr(error))
                await asyncio.sleep(0.65)
                if stopped_early:
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        running = await scrape(session, url)
                        if not running.get("vllm:num_requests_running"):
                            break
                        await asyncio.sleep(0.2)
                    else:
                        raise RuntimeError(
                            "Cancelled calibration requests did not drain"
                        )
                await sample()
                paired = []
                observed = set()
                for key in sorted(stages[0].keys() & stages[1].keys()):
                    head, peer = (stage[key] for stage in stages)
                    observed.add(
                        (head["prefill"], head["decode"], head["batch"], head["phase"])
                    )
                    if matches_shape(head, work, exact=exact) and matches_shape(
                        peer, work, exact=exact
                    ):
                        paired.append(
                            {
                                "prefill": head["prefill"],
                                "decode": head["decode"],
                                "mean_context": head["context"],
                                "stage_ms": [head["gpu_ms"], peer["gpu_ms"]],
                            }
                        )
                for stage, seen in enumerate(stages):
                    if seen:
                        cursors[stage] = max(x["sequence"] for x in seen.values())
                if work["phase"] == "prefill":
                    paired = paired[-3:]
                if repeat:
                    trials.append(
                        {
                            "pairs": paired,
                            "observed_shapes": sorted(observed),
                            "stopped_after_decode_samples": stopped_early,
                        }
                    )
            row = {
                "workload": work,
                "trials": trials,
                "errors": errors,
                "status": "missing_shape",
            }
            batches = set.intersection(
                *({p["decode"] for p in trial["pairs"]} for trial in trials)
            )
            if not errors and batches:
                full_batch = max(batches)
                matched = [
                    [p for p in trial["pairs"] if p["decode"] == full_batch]
                    for trial in trials
                ]
                contexts = [p["mean_context"] for trial in matched for p in trial]
                values = [
                    [
                        statistics.median(p["stage_ms"][rank] for p in trial)
                        for trial in matched
                    ]
                    for rank in range(2)
                ]
                ranks = [timing(value) for value in values]
                row.update(
                    status="ok",
                    decode_tokens=full_batch,
                    context_min=min(contexts),
                    context_max=max(contexts),
                    ranks=ranks,
                    ratio=statistics.median(
                        head / peer if work["phase"] != "decode" else peer / head
                        for head, peer in zip(*values)
                    ),
                )
            result.append(row)
            write_json(out, result)
    return result


async def diagnose(bench, snapshots):
    diagnostic = argparse.Namespace(**{**vars(bench), "warmup": 4, "seconds": 10})
    stages = [{}, {}]
    initial = await snapshots()
    cursors = {
        worker["stage"]: max(
            (row["sequence"] for row in worker.get("workload_samples", ())), default=0
        )
        for worker in initial
    }
    profile_error = None

    async def sample_gpu():
        return []

    async with (
        aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session,
        asyncio.TaskGroup() as jobs,
    ):
        jobs.create_task(measure(diagnostic, sample_gpu=sample_gpu))
        await asyncio.sleep(diagnostic.warmup)
        started = False
        try:
            async with session.post(bench.url + "/start_profile") as response:
                response.raise_for_status()
                started = True
        except (RuntimeError, aiohttp.ClientError, TimeoutError) as error:
            profile_error = repr(error)
        try:
            for _ in range(3):
                for worker in await snapshots():
                    rank = worker["stage"]
                    for row in worker.get("workload_samples", ()):
                        if row["sequence"] > cursors.get(rank, 0) and row["gpu_ms"] > 0:
                            stages[rank][row["dispatched"]] = row
                await asyncio.sleep(1.5)
        finally:
            if started:
                try:
                    async with session.post(bench.url + "/stop_profile") as response:
                        response.raise_for_status()
                except (RuntimeError, aiohttp.ClientError, TimeoutError) as error:
                    profile_error = repr(error)
    paired = stages[0].keys() & stages[1].keys()
    return {
        "status": "ok" if paired else "missing_matched_forwards",
        "profile_error": profile_error,
        "matched_forwards": len(paired),
        "stage_timings": [
            timing([stage[key]["gpu_ms"] for key in paired]) for stage in stages
        ]
        if paired
        else [],
        "actual_step_shapes": [stages[0][key] for key in sorted(paired)],
    }


def timeline(directory):
    ranks = [kernel_intervals(directory / f"rank{i}") for i in range(2)]
    if not all(len(rank) == 1 for rank in ranks):
        raise ValueError("Expected one CUDA worker trace per rank")
    devices = [rank[0] for rank in ranks]
    result = compute_bubbles(devices)
    start = max(min(x[0] for x in stage) for stage in devices)
    stop = min(max(x[1] for x in stage) for stage in devices)
    result["nccl"] = []
    for stage in devices:
        nccl = [
            (left, right, name)
            for left, right, name in stage
            if "nccl" in name.lower() and right > start and left < stop
        ]
        latency = [min(right, stop) - max(left, start) for left, right, _ in nccl]
        result["nccl"].append(
            {
                "kernels": len(nccl),
                "mean_kernel_ms": statistics.fmean(latency) / 1000 if latency else None,
                "p95_kernel_ms": float(np.percentile(latency, 95)) / 1000
                if latency
                else None,
                "capture_fraction": span(nccl, start, stop) / (stop - start),
            }
        )
    return result
