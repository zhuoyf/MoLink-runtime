# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure an uninterrupted PP trace against one serving instance."""

import asyncio
import itertools
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import aiohttp

from benchmarks.overheads.molink_serving import scrape

from .pressure import CLOCK, Competitor
from .workload import CASES, arrivals, body, order, request, rpc


@dataclass(frozen=True)
class Trial:
    arm: str
    seed: int
    trace: list[int | None]
    units: int
    period: int = 240
    warmup: int = 30
    concurrency: int = 24
    rate: float | None = None
    initial: int = 16
    targets: list[int] | None = None

    def __post_init__(self):
        if self.arm not in ("static", "manual", "adaptive", "compute-only"):
            raise ValueError("invalid serving arm")
        if (self.targets is not None) != (self.arm == "manual"):
            raise ValueError("only the manual arm has access to the target trace")
        if self.targets is not None and len(self.targets) != len(self.trace):
            raise ValueError("one manual target per phase")
        if not self.trace or any(i not in (0, 1, None) for i in self.trace):
            raise ValueError("invalid GPU trace")
        if self.units < 0 or self.warmup < 0 or min(self.period, self.concurrency) < 1:
            raise ValueError("invalid duration, pressure or concurrency")
        if self.rate is not None and self.rate <= 0:
            raise ValueError("open arrival rate must be positive")

    @property
    def duration(self):
        return self.period * len(self.trace)


async def move(session, url, old, target, verify=False):
    result = await rpc(
        session,
        url,
        "/molink/reconfigure",
        dict(expected_boundary=old, boundary=target, mode="async", verify_kv=verify),
    )
    if (
        result["status"] != "resumed"
        or result["snapshot"]["boundary"] != target
        or result["snapshot"]["paused"]
    ):
        raise RuntimeError(f"unconfirmed move to {target}")
    return result


async def sample_status(session, url):
    async with session.get(url + "/molink/resource_status") as response:
        info = await response.json()
        if response.status == 503 and "configuration changed" in str(info):
            return {"status": 503}
        response.raise_for_status()
        return {
            "status": 200,
            **{
                k: info[k]
                for k in (
                    "boundary",
                    "workload_sequence",
                    "scheduler_kv_used_blocks",
                    "scheduler_num_blocks",
                    "gate_active",
                    "scheduler_paused",
                    "running_requests",
                    "waiting_requests",
                    "migration_active",
                )
            },
            "forward_ms": [
                w["metrics"].get("stage_gpu_ms_mean") for w in info["workers"]
            ],
        }


async def idle(session, url):
    deadline = CLOCK() + 120
    while CLOCK() < deadline:
        status = await sample_status(session, url)
        if status["status"] == 200 and not any(
            status[k]
            for k in (
                "scheduler_paused",
                "running_requests",
                "waiting_requests",
                "migration_active",
                "gate_active",
                "scheduler_kv_used_blocks",
            )
        ):
            return status
        await asyncio.sleep(0.5)
    raise RuntimeError(f"server did not drain: {status}")


class Measurement:
    def __init__(self, folder, url, plan, refs, competitor, session, log):
        self.folder, self.url, self.plan = folder, url, plan
        self.refs, self.session, self.competitor = refs, session, competitor
        self.log = log
        self.lock = threading.Lock()
        self.payloads = [body(i) for i in range(CASES)]
        self.tokens = [0] * plan.duration
        self.finished = self.failures = self.delivered = 0
        self.ids = itertools.count()
        self.cases = order(plan.seed)
        self.warm_cases = order(plan.seed + 10**7)
        self.start = 0.0

    def record(self, kind, **data):
        with self.lock:
            item = dict(kind=kind, wall=time.time(), s=CLOCK() - self.start, **data)
            print(
                json.dumps(item, separators=(",", ":"), allow_nan=False),
                file=self.log,
                flush=True,
            )
            if kind in ("start", "switch", "move", "failure", "thermal_stop", "final"):
                print(
                    self.folder, kind, round(item["s"], 2), str(data)[:200], flush=True
                )

    def count(self, now, n):
        self.delivered += n
        elapsed = now - self.start
        if 0 <= elapsed < self.plan.duration:
            self.tokens[int(elapsed)] += n

    async def one(self, arrival):
        case = next(self.cases if arrival >= 0 else self.warm_cases)
        payload = self.payloads[case]
        index = next(self.ids)
        sent = CLOCK() - self.start
        try:
            first, last, gap, digest = await request(
                self.session, self.url, payload, self.count
            )
            if digest != self.refs[case]:
                raise ValueError(f"case {case} greedy output mismatch: {digest}")
        except Exception as exc:
            self.failures += 1
            self.record(
                "failure",
                index=index,
                case=case,
                arrival=arrival,
                sent=sent,
                error=repr(exc),
            )
            if self.failures >= 3:
                raise
            return
        self.finished += 1
        self.record(
            "request",
            index=index,
            case=case,
            arrival=arrival,
            sent=sent,
            first=first - self.start,
            last=last - self.start,
            max_gap=gap,
            n=payload["max_tokens"],
            prompt=len(payload["prompt"]),
            digest=digest,
        )

    async def closed(self):
        while (arrival := CLOCK() - self.start) < self.plan.duration:
            await self.one(arrival)

    async def open_trace(self):
        rate = self.plan.rate
        tasks = [
            t - self.plan.warmup
            for t in arrivals(self.plan.seed + 10**7, rate, self.plan.warmup)
        ]
        tasks.extend(arrivals(self.plan.seed, rate, self.plan.duration))
        async with asyncio.TaskGroup() as group:
            for t in tasks:
                await asyncio.sleep(max(0, self.start + t - CLOCK()))
                group.create_task(self.one(t))

    async def migrate(self):
        old = self.plan.initial
        for i, target in enumerate(self.plan.targets or ()):
            if target == old:
                continue
            await asyncio.sleep(max(0, self.start + i * self.plan.period - CLOCK()))
            begin = CLOCK() - self.start
            result = await move(self.session, self.url, old, target)
            self.record(
                "move",
                phase=i,
                begin=begin,
                source=old,
                target=target,
                run_id=result["run_id"],
                total_ms=result["total_ms"],
                pause_ms=result["pause_ms"],
                metrics=result["metrics"],
            )
            old = target

    async def telemetry(self):
        last = 0
        for t in range(0, self.plan.duration, 2):
            await asyncio.sleep(max(0, self.start + t - CLOCK()))
            async with asyncio.timeout(30):
                await rpc(self.session, self.url, "/health")
                metrics = await scrape(self.session, self.url)
                status = (
                    await sample_status(self.session, self.url) if t % 10 == 0 else {}
                )
            self.record(
                "sample",
                metrics=metrics,
                server=status,
                delivered=self.delivered,
                completed=self.finished,
            )
            if t and t % 60 == 0:
                delivered = sum(self.tokens[:t])
                print(
                    self.folder,
                    t,
                    "s",
                    round((delivered - last) / 60, 1),
                    "tok/s",
                    self.finished,
                    "finished",
                    self.failures,
                    "errors",
                    status.get("boundary"),
                    "cut",
                    flush=True,
                )
                last = delivered

    async def pressure(self):
        # TaskGroup cancellation must join the GPU thread before closing its log.
        finish = asyncio.create_task(
            asyncio.to_thread(
                self.competitor.run,
                self.start,
                self.plan.period,
                self.plan.trace,
                self.plan.units,
                self.record,
            )
        )
        try:
            await asyncio.shield(finish)
        except asyncio.CancelledError:
            self.competitor.stop.set()
            await finish
            raise

    async def run(self):
        initial = await idle(self.session, self.url)
        if initial["boundary"] != self.plan.initial:
            raise RuntimeError(f"unexpected serving layout {initial}")
        before = await scrape(self.session, self.url)
        self.start = CLOCK() + self.plan.warmup
        self.record(
            "start",
            plan=asdict(self.plan),
            initial=initial,
            start_clock=self.start,
            start_wall=time.time() + self.plan.warmup,
        )
        self.competitor.stop.clear()
        async with asyncio.TaskGroup() as group:
            group.create_task(self.pressure())
            group.create_task(self.telemetry())
            if self.plan.targets:
                group.create_task(self.migrate())
            if self.plan.rate:
                group.create_task(self.open_trace())
            else:
                for _ in range(self.plan.concurrency):
                    group.create_task(self.closed())
        drain = CLOCK() - self.start - self.plan.duration
        final = await idle(self.session, self.url)
        await rpc(self.session, self.url, "/health")
        diag = await rpc(self.session, self.url, "/molink/diagnostics")
        workers = [x["communication_state"] for x in diag["workers"]]
        after = await scrape(self.session, self.url)
        if self.plan.arm in ("adaptive", "compute-only"):
            status = await rpc(self.session, self.url, "/molink/adaptive/status")
            self.record(
                "adaptive", **{k: v for k, v in status.items() if k != "latest"}
            )
            if not status["running"] or status["failure_latched"]:
                raise RuntimeError("scheduler failure")
        preemptions = "vllm:num_preemptions_total"
        result = dict(
            tps=sum(self.tokens) / self.plan.duration,
            errors=self.failures,
            completed=self.finished,
            drain_s=drain,
            preemptions=after[preemptions] - before[preemptions],
            total_delivered=self.delivered,
            final=final,
            communication=workers,
            tokens=self.tokens,
        )
        self.record("final", **result)
        if self.failures or workers != ["IDLE", "IDLE"]:
            raise RuntimeError("failed requests or migration did not drain")
        return result


async def measure(
    url: str, folder: Path, plan: Trial, refs: list[str], competitor: Competitor
):
    if len(refs) != CASES:
        raise ValueError("bad reference bank")
    timeout = aiohttp.ClientTimeout(total=600)
    folder.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(
        timeout=timeout,
        connector=aiohttp.TCPConnector(force_close=True, limit=0),
    ) as session:
        with (folder / "events.jsonl").open("x") as log:
            run = Measurement(folder, url, plan, refs, competitor, session, log)
            return await run.run()
