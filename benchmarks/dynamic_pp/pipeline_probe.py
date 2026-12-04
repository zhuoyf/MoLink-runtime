# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect scheduler buckets and GPU timeline occupancy in a separate short run."""

import asyncio
import gzip
import json
from collections import defaultdict

import aiohttp

from benchmarks.dynamic_pp.partition_search import (
    recovered,
    server,
    start_attempt,
    write_json,
)
from benchmarks.overheads.molink_serving import measure


def kernel_intervals(directory):
    devices = defaultdict(list)
    for path in directory.rglob("*.pt.trace.json*"):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            data = json.load(stream)
        for event in data["traceEvents"]:
            if event.get("cat") != "kernel":
                continue
            rank = event.get("args", {}).get("device")
            if rank is not None:
                start = event["ts"]
                devices[(path, rank)].append(
                    (start, start + event["dur"], event["name"])
                )
    return list(devices.values())


def span(intervals, start, stop):
    used = 0
    edge = start
    for left, right, _ in sorted(intervals):
        left, right = max(left, edge), min(right, stop)
        if right > left:
            used += right - left
            edge = right
    return used


def compute_bubbles(devices):
    if len(devices) != 2 or any(not intervals for intervals in devices):
        raise ValueError("Expected aligned traces for both PP devices")
    start = max(min(x[0] for x in stage) for stage in devices)
    stop = min(max(x[1] for x in stage) for stage in devices)
    if stop <= start:
        raise ValueError("CUDA kernel capture spans did not overlap")
    return {
        "common_capture_ms": (stop - start) / 1000,
        "kernel_idle_fraction": [
            1 - span(stage, start, stop) / (stop - start) for stage in devices
        ],
        "pipeline_compute_bubble_fraction": 1
        - sum(
            span(
                [interval for interval in stage if "nccl" not in interval[2].lower()],
                start,
                stop,
            )
            for stage in devices
        )
        / (2 * (stop - start)),
    }


async def sample(bench):
    snapshots = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as client:

        async def rpc(method, path):
            async with client.request(method, bench.url + path) as response:
                response.raise_for_status()
                if method == "GET":
                    return await response.json()

        async with asyncio.TaskGroup() as group:
            task = group.create_task(measure(bench))
            await asyncio.sleep(bench.warmup)
            await rpc("POST", "/start_profile")
            try:
                for _ in range(3):
                    snapshots.append(await rpc("GET", "/molink/resource_status"))
                    await asyncio.sleep(2)
            finally:
                await rpc("POST", "/stop_profile")
    return task.result(), snapshots


def run_probe(args, settings, boundaries, concurrency, directory):
    import argparse

    for boundary in sorted(boundaries):
        for length in (128, 2048):
            cell = directory / f"b{boundary}-i{length}"
            if any(cell.glob("attempt-*/diagnostic.json")):
                continue
            path = start_attempt(cell)
            profile_dir = path / "profiler"
            profile_dir.mkdir()
            try:
                with server(
                    args,
                    settings,
                    boundary,
                    "monitor-only",
                    path,
                    {"HETVLLM_RESOURCE_TIMING_STRIDE": "8"},
                    profiler=profile_dir,
                ) as info:
                    config = {
                        "url": info[0],
                        "model": args.model.name,
                        "concurrency": concurrency,
                        "input_len": length,
                        "output_len": 256,
                        "seconds": 15,
                        "warmup": 8,
                        "temperature": 0,
                        "top_p": 1,
                        "top_k": -1,
                        "diagnostics": False,
                    }
                    bench = argparse.Namespace(**{**vars(args), **config})
                    measurement, snapshots = asyncio.run(sample(bench))
                    write_json(
                        path / "diagnostic.json",
                        {
                            "measurement": measurement,
                            "scheduler_state": snapshots,
                        },
                    )
                write_json(
                    path / "timeline.json",
                    compute_bubbles(kernel_intervals(profile_dir)),
                )
            except Exception as error:
                write_json(path / "error.json", {"error": repr(error)})
            finally:
                recovered(settings)
