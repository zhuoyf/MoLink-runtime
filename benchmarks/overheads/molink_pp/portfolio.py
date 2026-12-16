# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External finite-portfolio comparator for a single, known competing device."""

import asyncio
import json
import time
from collections import deque

import aiohttp

from .pressure import CLOCK
from .trial import move
from .workload import rpc


class Portfolio:
    """Infer the load regime from past observations at the current boundary."""

    def __init__(self, rates):
        self.rates = {int(k): v for k, v in rates.items()}
        self.best = [
            min(self.rates, key=lambda c: (-self.rates[c][i], abs(c - 16), c))
            for i in range(2)
        ]
        self.cooldown = 0.0
        self.pending = None

    def decide(self, now, current, speed, queued):
        previous, self.pending = self.pending, None
        if now < self.cooldown:
            return current, "cooldown"
        if not queued:
            return current, "unsaturated"
        a, b = self.rates[current]
        gap = abs(a - b)
        if gap < 0.05 * max(a, b) or abs(speed - (a + b) / 2) < 0.1 * gap:
            return current, "uncertain"
        regime = int(abs(speed - b) < abs(speed - a))
        target = self.best[regime]
        old, new = self.rates[current][regime], self.rates[target][regime]
        if target == current or new < old * 1.15 or new * (60 - 3.5) <= old * 60:
            return current, "hold"
        if previous != (current, regime):
            self.pending = (current, regime)
            return current, "confirm"
        return target, "switch"


async def control(url, path, rates, stop):
    policy = Portfolio(rates)
    history: deque = deque(maxlen=4)
    timeout = aiohttp.ClientTimeout(total=240)
    async with aiohttp.ClientSession(timeout=timeout) as client:
        with (path / "portfolio.jsonl").open("x") as stream:
            while not stop.is_set():
                tick = CLOCK()
                status = await rpc(client, url, "/molink/resource_status")
                counter = status["output_counter"]
                current = status["boundary"]
                history.append(counter)
                if len(history) == history.maxlen:
                    elapsed = counter["time"] - history[0]["time"]
                    speed = (counter["tokens"] - history[0]["tokens"]) / elapsed
                    queued = status["waiting_requests"] > 0
                    target, reason = policy.decide(tick, current, speed, queued)
                    item = dict(
                        time=time.time(),
                        cut=current,
                        speed=speed,
                        queued=queued,
                        reason=reason,
                        target=target,
                    )
                    if target != current:
                        report = await move(client, url, current, target)
                        item["run_id"] = report["run_id"]
                        policy.cooldown = CLOCK() + 30
                        history.clear()
                    print(json.dumps(item), file=stream, flush=True)
                try:
                    await asyncio.wait_for(stop.wait(), max(0.0, tick + 5 - CLOCK()))
                except asyncio.TimeoutError:
                    continue
