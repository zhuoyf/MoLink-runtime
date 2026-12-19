# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coordinate requests, background work and migration on a single time axis."""

import asyncio
import threading
from collections import deque
from time import monotonic

import aiohttp

from benchmarks.overheads.molink_serving import scrape

from .design import best
from .pressure import SLOTS
from .server import BLOCKS
from .workload import WARMUP, load


async def resources(client, url):
    async with client.get(url + "/molink/resource_status") as response:
        status = await response.json()
        if response.status == 503 and "configuration changed" in str(status):
            return None  # A layout change invalidated this resource snapshot.
        response.raise_for_status()
        return status


async def idle(client, url):
    busy = (
        "scheduler_paused",
        "running_requests",
        "waiting_requests",
        "migration_active",
        "gate_active",
        "scheduler_kv_used_blocks",
    )
    async with asyncio.timeout(120):
        while True:
            status = await resources(client, url)
            if status and not any(status[k] for k in busy):
                return status
            await asyncio.sleep(0.5)


async def move(client, url, old, target):
    body = dict(expected_boundary=old, boundary=target, mode="async")
    async with client.post(url + "/molink/reconfigure", json=body) as response:
        response.raise_for_status()
        result = await response.json()
    if (
        result["status"] != "resumed"
        or result["snapshot"]["boundary"] != target
        or result["snapshot"]["paused"]
    ):
        raise RuntimeError(f"migration to {target} did not resume")


async def manual(client, url, trial, start):
    current = trial.cut
    for i, target in enumerate(trial.targets):
        if current != target:
            await asyncio.sleep(max(0, start + i * trial.period - monotonic()))
            await move(client, url, current, target)
            current = target


async def portfolio(client, url, rates, end):
    """Infer contention using recent output and two calibrated rates per cut."""
    history = deque(maxlen=4)
    pending = None
    cooldown = 0
    tick = monotonic()
    while tick < end:
        await asyncio.sleep(max(0, tick - monotonic()))
        tick += 5
        status = await resources(client, url)
        if not status:
            continue
        counter = status["output_counter"]
        history.append(counter)
        previous, pending = pending, None
        if len(history) < 4 or not status["waiting_requests"] or monotonic() < cooldown:
            continue
        speed = (counter["tokens"] - history[0]["tokens"]) / (
            counter["time"] - history[0]["time"]
        )
        cut = status["boundary"]
        a, b = rates[cut]
        gap = abs(a - b)
        if gap < 0.05 * max(a, b) or abs(speed - (a + b) / 2) < 0.1 * gap:
            continue
        state = int(abs(speed - b) < abs(speed - a))
        target = best(rates, (1 - state, state))
        old, new = rates[cut][state], rates[target][state]
        if target == cut or new < old * 1.15 or new * (60 - 3.5) <= old * 60:
            continue
        if previous != (cut, state):
            pending = (cut, state)
            continue
        await move(client, url, cut, target)
        history.clear()
        cooldown = monotonic() + 30


async def sample(client, url, start, duration):
    samples = []
    for t in range(0, duration, 2):
        await asyncio.sleep(max(0, start + t - monotonic()))
        async with asyncio.timeout(30):
            async with client.get(url + "/health") as response:
                response.raise_for_status()
            metrics = await scrape(client, url)
            status = await resources(client, url) if t % 10 == 0 else None
        samples.append(
            dict(second=t, metrics=metrics, cut=status["boundary"] if status else None)
        )
    return samples


async def measure(url, trial, competitor, rates):
    tokens = [0] * trial.duration
    stop = threading.Event()
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600),
        connector=aiohttp.TCPConnector(force_close=True, limit=0),
    ) as client:
        initial = await idle(client, url)
        if (
            initial["boundary"] != trial.cut
            or initial["scheduler_num_blocks"] != BLOCKS
        ):
            raise RuntimeError("unexpected initial partition or KV capacity")
        before = await scrape(client, url)
        start = monotonic() + WARMUP
        try:
            async with asyncio.TaskGroup() as group:
                pressure = group.create_task(
                    asyncio.to_thread(competitor.run, start, trial, stop)
                )
                metrics = group.create_task(sample(client, url, start, trial.duration))
                if trial.method == "manual":
                    group.create_task(manual(client, url, trial, start))
                if trial.method == "portfolio":
                    # The side is known, but the controller gets no switch times.
                    side = trial.trace[1]
                    pair = {c: (v[0], v[side + 1]) for c, v in rates.items()}
                    group.create_task(
                        portfolio(client, url, pair, start + trial.duration)
                    )
                latency = await load(client, url, trial, start, tokens)
        finally:
            stop.set()

        final = await idle(client, url)
        async with client.get(url + "/molink/diagnostics") as response:
            response.raise_for_status()
            workers = (await response.json())["workers"]
            if [w["communication_state"] for w in workers] != ["IDLE", "IDLE"]:
                raise RuntimeError("PP communication did not drain")
        if trial.method in ("adaptive", "compute-only"):
            async with client.get(url + "/molink/adaptive/status") as response:
                response.raise_for_status()
                scheduler = await response.json()
                if not scheduler["running"] or scheduler["failure_latched"]:
                    raise RuntimeError("adaptive scheduler failed")
        after = await scrape(client, url)

    preemptions = "vllm:num_preemptions_total"
    planned = sum(gpu is not None for gpu in trial.trace) * trial.period * SLOTS
    slots = sum(s["slots"] for s in pressure.result())
    return dict(
        **latency,
        start=start,
        tps=sum(tokens) / trial.duration,
        tokens=tokens,
        extra_fraction=slots / planned if planned else None,
        gpu=pressure.result(),
        samples=metrics.result(),
        preemptions=after[preemptions] - before[preemptions],
        final_cut=final["boundary"],
    )
