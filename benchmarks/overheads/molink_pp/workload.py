# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic synthetic greedy requests and open/closed arrival schedules."""

import argparse
import asyncio
import hashlib
import json
import random
from pathlib import Path

import aiohttp

from .pressure import CLOCK

CASES = 96
MODEL = "llama31"


def body(case):
    inputs = (128, 384, 768, 1024)
    outputs = (96, 128, 160, 192)
    length = inputs[case % 4]
    return dict(
        model=MODEL,
        prompt=random.Random(82000 + case).choices(range(1024, 8192), k=length),
        max_tokens=outputs[(case + case // 4) % 4],
        temperature=0,
        ignore_eos=True,
        stream=True,
        return_token_ids=True,
    )


def order(seed):
    rng = random.Random(seed)
    while True:
        cases = list(range(CASES))
        rng.shuffle(cases)
        yield from cases


def arrivals(seed, rate, seconds):
    """A Poisson arrival trace, independent of response times and case order."""
    rng = random.Random(seed ^ 0xABCD)
    t = rng.expovariate(rate)
    while t < seconds:
        yield t
        t += rng.expovariate(rate)


async def request(session, url, payload, token_counter):
    tokens = []
    first = last = None
    max_gap = 0.0
    done = False
    finish = None
    async with session.post(url + "/v1/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"{response.status}: {(await response.text())[:500]}")
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event["choices"]:
                finish = choice.get("finish_reason") or finish
                new = choice.get("token_ids")
                if new:
                    now = CLOCK()
                    if first is None:
                        first = now
                    else:
                        max_gap = max(max_gap, now - last)
                    last = now
                    token_counter(now, len(new))
                    tokens.extend(new)
    if not done or finish != "length" or len(tokens) != payload["max_tokens"]:
        raise RuntimeError(f"incomplete stream: {done=}, {finish=}, n={len(tokens)}")
    digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    return first, last, max_gap, digest


async def rpc(session, url, path, body=None):
    async with session.request(
        "GET" if body is None else "POST", url + path, json=body
    ) as response:
        text = await response.text()
        if response.status != 200:
            raise RuntimeError(f"{path} {response.status}: {text[:1200]}")
        return json.loads(text) if text else {}


async def references(url, output):
    async with aiohttp.ClientSession() as session:
        before = await rpc(session, url, "/molink/monitor")
        if before["boundary"] != 16 or before["running_requests"]:
            raise RuntimeError("use idle 16/16 for the reference")
        limit = asyncio.Semaphore(24)

        async def one(case):
            async with limit:
                result = await request(session, url, body(case), lambda *_: None)
            return result[-1]

        hashes = await asyncio.gather(*(one(i) for i in range(CASES)))
        after = await rpc(session, url, "/molink/monitor")
        if (after["boundary"], after["configuration_version"]) != (
            before["boundary"],
            before["configuration_version"],
        ):
            raise RuntimeError("configuration changed during reference")
        with output.open("x") as f:
            json.dump(hashes, f, indent=2)
        print("Saved", len(hashes), "reference sequences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:27410")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(references(args.url, args.output))
