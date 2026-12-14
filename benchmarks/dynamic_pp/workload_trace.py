# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate reproducible arrivals and run phased continuous serving traces."""

import asyncio
import bisect
import dataclasses
import hashlib
import json
import math
import random
import statistics
import time
from contextlib import nullcontext

import aiohttp

from benchmarks.overheads.molink_serving import (
    gpu_sample,
    latency_percentiles,
    scrape,
    stream_request,
)


@dataclasses.dataclass(frozen=True)
class Phase:
    seconds: float
    short_fraction: float


def phases_for(kind, period):
    fractions = {
        "pure": (1, 0, 1, 0),
        "mixed": (0.9, 0.1, 0.5, 0.9, 0.1, 0.5),
        "stable": (0.5, 0.5, 0.5, 0.5),
        "calibration": (1, 0),
    }
    return [Phase(period, fraction) for fraction in fractions[kind]]


def trace_endpoints(phases):
    endpoints = [0]
    for phase in phases:
        endpoints.append(endpoints[-1] + phase.seconds)
    return endpoints


def make_open_trace(phases, seed, rate, warmup):
    """Poisson arrivals with stable content seeds and the same trace for each method."""
    arrivals = random.Random(seed)
    prompts = random.Random(seed + 1)
    endpoints = trace_endpoints(phases)
    at = -warmup + arrivals.expovariate(rate)
    while at < endpoints[-1]:
        phase = max(0, bisect.bisect_right(endpoints, at) - 1)
        length = 128 if prompts.random() < phases[phase].short_fraction else 2048
        yield {"at": at, "input_len": length, "seed": prompts.getrandbits(64)}
        at += arrivals.expovariate(rate)


async def measure_trace(args, phases, arrivals, *, hook=None):
    clock = time.perf_counter
    wall_start = time.time() + args.warmup
    start = clock() + args.warmup
    endpoints = trace_endpoints(phases)
    end = start + endpoints[-1]
    tokens = [0] * len(phases)
    bin_seconds = getattr(args, "throughput_bin_seconds", None)
    stop_at_cutoff = getattr(args, "stop_at_cutoff", False)
    monitor_interval = getattr(args, "monitor_interval_seconds", 2)
    bins = [0] * math.ceil(endpoints[-1] / bin_seconds) if bin_seconds else []
    telemetry = []
    requests = []

    def on_tokens(now, count):
        if start <= now < end:
            elapsed = now - start
            tokens[bisect.bisect_right(endpoints, elapsed) - 1] += count
            if bin_seconds:
                bins[min(len(bins) - 1, int(elapsed / bin_seconds))] += count

    replay_log = getattr(args, "replay_log", None)

    # Control RPCs retain their own timeout. A queued replay stream must not
    # expire mid-window just because it arrived earlier than another request.
    drain_seconds = getattr(args, "drain_seconds", 600) if replay_log else None
    drain_end = end + drain_seconds if replay_log and not stop_at_cutoff else None

    def save(row):
        requests.append(row)
        if replay_log:
            with replay_log.open("a") as out:
                print(json.dumps(row), file=out)

    async def request(session, length, seed, scheduled=None, item=None):
        limit = item.get("output_len", args.output_len) if item else args.output_len
        body = {
            "model": args.model,
            "prompt": random.Random(seed).choices(range(1024, 8192), k=length),
            "max_tokens": limit,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "return_token_ids": True,
        }
        submitted = clock()
        cohort = submitted - start if scheduled is None else scheduled
        if cohort >= endpoints[-1]:
            return
        row = {
            "input_len": length,
            "seed": seed,
            "cohort_seconds": cohort,
            "submitted_seconds": submitted - start,
        }
        try:
            if replay_log:
                row.update(
                    request_id=item["request_id"],
                    output_len=limit,
                    received_tokens=0,
                    window_tokens=0,
                )
                ids = hashlib.sha256()

                def record_ids(chunk):
                    for token in chunk:
                        ids.update(token.to_bytes(4, "little"))

                def record(now, count):
                    row.setdefault("first_token_seconds", now - start)
                    row["last_token_seconds"] = now - start
                    row["received_tokens"] += count
                    if cohort >= 0 and start <= now < end:
                        row["window_tokens"] += count
                        on_tokens(now, count)

                if submitted >= end:
                    row["censored_at_cutoff"] = True
                    row["not_dispatched"] = True
                    return
                # All arrivals share one absolute drain deadline. Only our own
                # deadline is censoring. Transport failures remain errors.
                budget = asyncio.timeout(
                    None if drain_end is None else max(0, drain_end - clock())
                )
                try:
                    async with budget:
                        first, last = await stream_request(
                            session, args.url, body, record, on_ids=record_ids
                        )
                except TimeoutError:
                    if not budget.expired():
                        raise
                    row["censored_at_drain"] = True
                    return
                row["tokens_sha256"] = ids.hexdigest()
            else:
                first, last = await stream_request(session, args.url, body, on_tokens)
            # Open-loop TTFT includes any client dispatch delay after the fixed arrival.
            ttft_start = submitted if scheduled is None else start + scheduled
            row.update(
                ttft_ms=(first - ttft_start) * 1000,
                tpot_ms=(last - first) * 1000 / max(1, limit - 1),
            )
            if replay_log and limit == 1:
                del row["tpot_ms"]
        except asyncio.CancelledError:
            if not stop_at_cutoff or clock() < end:
                raise
            row["censored_at_cutoff"] = True
            raise
        except (RuntimeError, aiohttp.ClientError, TimeoutError, ValueError) as error:
            row["error_type"] = type(error).__name__
            row["error"] = str(error) or repr(error)
            row["error_phase"] = "drain" if clock() >= end else "measurement"
            if clock() < start:
                row["error_phase"] = "warmup"
        finally:
            row["done_seconds"] = clock() - start
            save(row)

    async def closed_loop(session, client):
        choices = {}
        while (elapsed := clock() - start) < endpoints[-1]:
            phase = bisect.bisect_right(endpoints, elapsed) - 1
            rng = choices.setdefault(
                phase, random.Random(f"{args.seed}:{client}:{phase}")
            )
            fraction = phases[max(0, phase)].short_fraction
            before = len(requests)
            sampled = 128 if rng.random() < fraction else 2048
            length = getattr(args, "fixed_input_len", sampled)
            await request(session, length, rng.getrandbits(64))
            if len(requests) > before and "error" in requests[-1]:
                await asyncio.sleep(0.1)

    async def monitor(session):
        for boundary in endpoints:
            at = start + boundary
            while clock() < at:
                if not telemetry:
                    await asyncio.sleep(max(0, start - clock()))
                    break
                now = clock()
                server, gpus = await asyncio.gather(
                    scrape(session, args.url), gpu_sample()
                )
                telemetry.append(
                    {"seconds": now - start, "server": server, "gpus": gpus}
                )
                await asyncio.sleep(max(0, min(monitor_interval, at - clock())))
            telemetry.append(
                {
                    "seconds": clock() - start,
                    "endpoint": boundary,
                    "server": await scrape(session, args.url),
                    "gpus": await gpu_sample(),
                }
            )

    async def light_queue(session, group, target):
        # Count requests in transit as waiting too, so a stale scrape cannot
        # trigger another burst while the last sends are still being admitted.
        rng = random.Random(args.seed)
        pending = set()
        while clock() < end:
            state = await scrape(session, args.url)
            pending = {task for task in pending if not task.done()}
            running = int(state["vllm:num_requests_running"])
            waiting = int(state["vllm:num_requests_waiting"])
            room = min(
                target - max(waiting, len(pending) - running),
                args.max_num_seqs + target - len(pending),
            )
            for _ in range(max(0, room)):
                if clock() >= end:
                    break
                pending.add(
                    group.create_task(
                        request(session, args.fixed_input_len, rng.getrandbits(64))
                    )
                )
            await asyncio.sleep(max(0, min(0.35, end - clock())))
        for task in pending:
            if not task.done():
                task.cancel()

    async with (
        aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=args.request_timeout),
        ) as session,
        (
            aiohttp.ClientSession(
                # Sparse arrivals can race Uvicorn's idle close. Each replay
                # POST gets one fresh connection, with no retries.
                connector=aiohttp.TCPConnector(limit=0, force_close=True),
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
            )
            if replay_log
            else nullcontext(session)
        ) as streams,
        asyncio.TaskGroup() as group,
    ):
        group.create_task(monitor(session))
        if hook is not None:
            group.create_task(hook(session, start))
        if target := getattr(args, "target_waiting", None):
            await light_queue(session, group, target)
        elif arrivals is None:
            for client in range(args.concurrency):
                group.create_task(closed_loop(session, client))
        else:
            pending = []
            for item in arrivals:
                await asyncio.sleep(max(0, start + item["at"] - clock()))
                task = group.create_task(
                    request(streams, item["input_len"], item["seed"], item["at"], item)
                )
                if stop_at_cutoff:
                    pending.append(task)
            if stop_at_cutoff:
                # Give even the last arrival a chance to register before cancellation.
                await asyncio.sleep(0)
                await asyncio.sleep(max(0, end - clock()))
                for task in pending:
                    if not task.done():
                        task.cancel()

    requests.sort(key=lambda row: (row["cohort_seconds"], row["seed"]))
    marks = [point["server"] for point in telemetry if "endpoint" in point]

    def window(left, right, first, last, output):
        duration = right - left
        arrivals = [r for r in requests if left <= r["cohort_seconds"] < right]
        completions = [
            r
            for r in requests
            if left <= r["done_seconds"] < right
            and (not replay_log or r["cohort_seconds"] >= 0)
            and "error" not in r
            and not r.get("censored_at_cutoff")
            and not r.get("censored_at_drain")
        ]
        good = [
            r
            for r in completions
            if r["cohort_seconds"] >= 0
            and r["ttft_ms"] <= args.slo_ttft_ms
            and r.get("tpot_ms", math.inf) <= args.slo_tpot_ms
        ]
        prompt = last["vllm:prompt_tokens_total"] - first["vllm:prompt_tokens_total"]
        queue = [s["server"] for s in telemetry if left <= s["seconds"] < right]
        return {
            "start": left,
            "end": right,
            "output_tokens": output,
            "prompt_tokens": prompt,
            "output_tokens_per_s": output / duration,
            "total_tokens_per_s": (output + prompt) / duration,
            "requests_per_s": len(completions) / duration,
            "slo_goodput_per_s": len(good) / duration,
            "offered_requests": len(arrivals),
            "failed_requests": sum("error" in r for r in arrivals),
            "unfinished_at_cutoff": sum(
                r["cohort_seconds"] < right <= r["done_seconds"]
                and (not replay_log or r["cohort_seconds"] >= 0)
                for r in requests
            ),
            "preemptions": last["vllm:num_preemptions_total"]
            - first["vllm:num_preemptions_total"],
            "mean_running": statistics.fmean(
                s["vllm:num_requests_running"] for s in queue
            )
            if queue
            else None,
            "mean_waiting": statistics.fmean(
                s["vllm:num_requests_waiting"] for s in queue
            )
            if queue
            else None,
            **latency_percentiles(arrivals),
        }

    result = {
        "start_epoch": wall_start,
        "summary": window(0, endpoints[-1], marks[0], marks[-1], sum(tokens)),
        "phases": [
            {
                **window(a, b, marks[i], marks[i + 1], tokens[i]),
                "short_fraction": phases[i].short_fraction,
            }
            for i, (a, b) in enumerate(zip(endpoints, endpoints[1:]))
        ],
        "requests": requests,
        "telemetry": telemetry,
    }
    if replay_log:
        result["drain"] = {
            "limit_seconds": 0 if stop_at_cutoff else drain_seconds,
            "deadline_seconds": endpoints[-1]
            + (0 if stop_at_cutoff else drain_seconds),
            "last_result_seconds": max(
                (r["done_seconds"] for r in requests), default=None
            ),
            "completed_after_cutoff": sum(
                r["done_seconds"] >= endpoints[-1] and "tokens_sha256" in r
                for r in requests
            ),
            "censored_at_drain": sum(
                bool(r.get("censored_at_drain")) for r in requests
            ),
            "censored_at_cutoff": sum(
                bool(r.get("censored_at_cutoff")) for r in requests
            ),
            "errors_by_phase": {
                phase: sum(r.get("error_phase") == phase for r in requests)
                for phase in ("warmup", "measurement", "drain")
            },
        }
    if bin_seconds:
        assert sum(bins) == sum(tokens)
        result["throughput_bins"] = [
            {
                "start_seconds": i * bin_seconds,
                "end_seconds": min((i + 1) * bin_seconds, endpoints[-1]),
                "output_tokens": n,
            }
            for i, n in enumerate(bins)
        ]
    return result
