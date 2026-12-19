# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure streaming completions from a reproducible mix of request lengths."""

import asyncio
import json
import random
from time import monotonic

import numpy as np

from .server import MODEL

WARMUP = 30
CONCURRENCY = 24


def payload(case):
    length = (128, 384, 768, 1024)[case % 4]
    return dict(
        model=MODEL,
        prompt=random.Random(82000 + case).choices(range(1024, 8192), k=length),
        max_tokens=(96, 128, 160, 192)[(case + case // 4) % 4],
        temperature=0,
        ignore_eos=True,
        stream=True,
        return_token_ids=True,
    )


def order(seed):
    rng = random.Random(seed)
    while True:
        cases = list(range(96))
        rng.shuffle(cases)
        yield from cases


def arrivals(seed, rate, seconds):
    rng = random.Random(seed ^ 0xABCD)
    t = rng.expovariate(rate)
    while t < seconds:
        yield t
        t += rng.expovariate(rate)


async def stream(client, url, body, start, tokens):
    first = last = finish = None
    count = 0
    async with client.post(url + "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event["choices"]:
                finish = choice.get("finish_reason") or finish
                n = len(choice.get("token_ids") or ())
                if n:
                    last = monotonic() - start
                    if first is None:
                        first = last
                    if 0 <= last < len(tokens):
                        tokens[int(last)] += n
                    count += n
        else:
            raise RuntimeError("stream ended without [DONE]")
    if finish != "length" or count != body["max_tokens"]:
        raise RuntimeError(f"incomplete stream: {finish=}, {count=}")
    return first, last


async def load(client, url, trial, start, tokens):
    bodies = [payload(i) for i in range(96)]
    warm_seed = trial.seed + 10**7
    warm, cases = order(warm_seed), order(trial.seed)
    latencies = []
    good = 0

    async def one(arrival):
        nonlocal good
        body = bodies[next(warm if arrival < 0 else cases)]
        first, last = await stream(client, url, body, start, tokens)
        if arrival >= 0:
            ttft = (first - arrival) * 1000
            tpot = (last - first) * 1000 / (body["max_tokens"] - 1)
            latencies.append((ttft, tpot, (last - arrival) * 1000))
            good += last < trial.duration and ttft <= 1500 and tpot <= 100

    async def closed():
        while (arrival := monotonic() - start) < trial.duration:
            await one(arrival)

    async with asyncio.TaskGroup() as group:
        if trial.rate is None:
            for _ in range(CONCURRENCY):
                group.create_task(closed())
        else:
            # Keep scheduled arrival times even when the client falls behind.
            for seed, offset, length in (
                (warm_seed, -WARMUP, WARMUP),
                (trial.seed, 0, trial.duration),
            ):
                for t in arrivals(seed, trial.rate, length):
                    arrival = t + offset
                    await asyncio.sleep(max(0, start + arrival - monotonic()))
                    group.create_task(one(arrival))

    if not latencies:
        raise RuntimeError("no requests arrived in the measurement window")
    return dict(
        requests=len(latencies),
        goodput_rps=good / trial.duration,
        **{
            f"{key}_ms": dict(
                zip(("p50", "p95", "p99"), np.percentile(xs, [50, 95, 99]))
            )
            for key, xs in zip(("ttft", "tpot", "e2e"), zip(*latencies))
        },
    )
