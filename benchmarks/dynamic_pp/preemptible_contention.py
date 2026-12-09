# SPDX-License-Identifier: Apache-2.0
"""Fixed-edge compute-competition replay using the existing PP migration API."""

import argparse
import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import aiohttp

from benchmarks.dynamic_pp import gpu_control
from benchmarks.dynamic_pp.partition_search import (
    common_arguments, current_settings, locked_directory, partition,
    recovered, server, start_attempt, write_json,
)
from benchmarks.dynamic_pp.preemptible_policy import Policy
from benchmarks.dynamic_pp.workload_trace import Phase, make_open_trace, measure_trace
from benchmarks.overheads.molink_serving import scrape


def pressure(gate, ready, size, duty, kind):
    import torch

    device = torch.device("cuda:1")
    torch.cuda.set_device(device)
    if kind != "memory":
        a = torch.rand((size, size), device=device, dtype=torch.bfloat16)
        b = torch.rand_like(a)
        out = torch.empty_like(a)
    if kind != "gemm":
        src = torch.empty(24 << 20, device=device)
        dst = torch.empty_like(src)
        src.fill_(1)

    def work():
        if kind != "memory":
            torch.mm(a, b, out=out)
        if kind != "gemm":
            for _ in range(2):
                dst.copy_(src)
                src.copy_(dst)
        torch.cuda.synchronize(device)

    work()
    write_json(ready, {"pid": os.getpid(), "device": 1, "size": size, "duty": duty})
    active = False
    next_poll = 0.0
    next_log = time.perf_counter() + 1.0
    loops = 0
    while True:
        now = time.perf_counter()
        if now >= next_log:
            print(json.dumps({"time": now, "active": active, "completed_loops": loops}), flush=True)
            next_log, loops = now + 1.0, 0
        if now >= next_poll:
            active = gate.read_text().strip() == "busy"
            next_poll = now + 0.05
        if active:
            work()
            loops += 1
            if duty < 1:
                time.sleep((1 / duty - 1) * (time.perf_counter() - now))
        else:
            time.sleep(0.02)


@contextlib.contextmanager
def contention(args, attempt):
    gate = attempt / "pressure-state"
    gate.write_text("normal\n")
    with contextlib.ExitStack() as cleanup:
        children = []
        for i in range(args.pressure_clients):
            suffix = "" if i == 0 else f"-{i+1}"
            ready = attempt / f"pressure-ready{suffix}.json"
            log = cleanup.enter_context((attempt / f"pressure{suffix}.log").open("w"))
            child = subprocess.Popen([
                sys.executable, "-m", "benchmarks.dynamic_pp.preemptible_contention",
                "pressure", str(gate), str(ready), str(args.gemm_size), str(args.duty),
                args.pressure_kind,
            ], stdout=log, stderr=log, start_new_session=True)
            cleanup.callback(gpu_control.stop_child, child)
            children.append((child, ready))
        deadline = time.monotonic() + 75
        while not all(ready.is_file() for _, ready in children):
            if any(child.poll() is not None for child, _ in children) or time.monotonic() >= deadline:
                raise RuntimeError("rank-1 pressure client did not initialize")
            time.sleep(0.1)
        yield gate
        if any(child.poll() is not None for child, _ in children):
            raise RuntimeError("rank-1 pressure client exited during measurement")


async def measure(args, url, gate, attempt, initial):
    trace = [Phase(args.period, 1.0) for _ in range(args.periods)]
    arrivals = list(make_open_trace(trace, args.seed, args.rate, args.warmup)) if args.rate else None
    if arrivals:
        # Exactly the same input/output distribution for all resource states.
        for item in arrivals:
            item["input_len"] = args.input_length
    events = []
    current = initial
    pending = None

    async def migrate(session, start, desired, old):
        before = time.perf_counter()
        payload = {"boundary": desired, "mode": "async", "expected_boundary": old}
        async with session.post(f"{url}/molink/reconfigure", json=payload) as response:
            result = await response.text()
            row = {"from": old, "to": desired, "start": before - start,
                   "seconds": time.perf_counter() - before, "status": response.status,
                   "body": result}
            events.append(row)
            write_json(attempt / "timeline.json", events)
            return response.ok

    async def change(session, start):
        nonlocal current, pending
        for i in range(len(trace)):
            await asyncio.sleep(max(0, start + args.period * i - time.perf_counter()))
            busy = bool(i % 2)
            tmp = gate.with_suffix(".tmp")
            tmp.write_text("busy\n" if busy else "normal\n")
            tmp.replace(gate)
            events.append({"phase": i, "seconds": time.perf_counter() - start, "busy": busy})
            write_json(attempt / "timeline.json", events)
            if pending is not None:
                if not pending.done():
                    events.append({"phase": i, "reason": "switch_in_progress"})
                    continue
                applied, prev = await pending
                if applied:
                    current = prev
                pending = None
            if args.replay:
                desired = args.replay[1 if busy else 0]
                if desired != current:
                    async def dispatch(target=desired, old=current):
                        return await migrate(session, start, target, old), target
                    pending = asyncio.create_task(dispatch())
        if pending:
            await pending

    async def observe(session, start):
        profile = json.loads(args.policy_profile.read_text())
        policy = Policy(profile["rates"], profile["lost_tokens"],
                        dwell_aware=args.policy == "dwell-aware",
                        horizon=profile["horizon_s"], cooldown=profile.get("cooldown_s", 20),
                        separation=profile.get("separation", 0.12))
        sample_s = float(profile.get("sample_s", 5))
        if not 2 <= sample_s <= 15:
            raise ValueError("policy sample interval must be 2–15 seconds")
        nonlocal current
        await asyncio.sleep(max(0, start - time.perf_counter()))
        end = start + sum(p.seconds for p in trace)
        previous = await scrape(session, url)
        previous_at = time.perf_counter()
        gen = "vllm:generation_tokens_total"
        if gen not in previous:
            raise ValueError("generation token counter not available")
        while previous_at + sample_s < end:
            await asyncio.sleep(max(0, previous_at + sample_s - time.perf_counter()))
            snapshot = await scrape(session, url)
            now = time.perf_counter()
            output_rate = (snapshot[gen] - previous[gen]) / (now - previous_at)
            previous_at, previous = now, snapshot
            decision = policy.observe(now, current, output_rate)
            events.append({"policy": args.policy, "seconds": now - start,
                           "observed_rate": output_rate, "boundary": current,
                           **asdict(decision)})
            write_json(attempt / "timeline.json", events)
            if decision.target != current:
                if await migrate(session, start, decision.target, current):
                    current = decision.target
                    policy.committed(time.perf_counter())
                else:
                    raise RuntimeError("policy migration rejected; see timeline.json")
                # Never classify a state with a mixed pre/post-migration sample.
                previous = await scrape(session, url)
                previous_at = time.perf_counter()

    async def scenario(session, start):
        if args.policy_profile:
            async with asyncio.TaskGroup() as group:
                group.create_task(change(session, start))
                group.create_task(observe(session, start))
        else:
            await change(session, start)

    bench = argparse.Namespace(
        url=url, model=args.model.name, seed=args.seed, warmup=args.warmup,
        output_len=args.output_length, concurrency=args.concurrency,
        request_timeout=args.request_timeout, slo_ttft_ms=args.slo_ttft_ms,
        slo_tpot_ms=args.slo_tpot_ms, fixed_input_len=args.input_length,
    )
    return await measure_trace(bench, trace, arrivals, hook=scenario)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "pressure":
        _, _, gate, ready, size, duty, *kind = sys.argv
        pressure(Path(gate), Path(ready), int(size), float(duty), kind[0] if kind else "gemm")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser, default_environment="H0")
    parser.add_argument("--partitions", type=partition, nargs="+", required=True)
    parser.add_argument("--replay", type=partition, nargs=2, metavar=("NORMAL", "BUSY"))
    parser.add_argument("--policy-profile", type=Path)
    parser.add_argument("--policy", choices=("lrp-inspired", "dwell-aware"))
    parser.add_argument("--period", type=float, default=60)
    parser.add_argument("--periods", type=int, default=4)
    parser.add_argument("--input-length", type=int, default=512)
    parser.add_argument("--gemm-size", type=int, default=3072)
    parser.add_argument("--pressure-kind", choices=("gemm", "mixed", "memory"), default="gemm")
    parser.add_argument("--pressure-clients", type=int, choices=(1, 2), default=1)
    parser.add_argument("--duty", type=float, default=0.95)
    users = parser.add_mutually_exclusive_group(required=True)
    users.add_argument("--concurrency", type=int)
    users.add_argument("--rate", type=float)
    args = parser.parse_args()
    if args.environment != "H0" or not 0 < args.duty <= 1 or not 128 <= args.gemm_size <= 8192:
        parser.error("Require unmodified H0 and a bounded contention client")
    if not (2 <= args.periods <= 24 and 5 <= args.period <= 600):
        parser.error("Use 2–24 phases of 5–600 seconds")
    if not 0 < args.input_length <= 4096 - args.output_length or args.output_length <= 0:
        parser.error("Request length exceeds model context")
    if args.rate is not None and not 0 < args.rate <= 50:
        parser.error("Request rate must be positive and bounded")
    if args.concurrency is not None and not 0 < args.concurrency <= 64:
        parser.error("Concurrency must be in 1–64")
    if bool(args.policy) != bool(args.policy_profile) or (args.policy and (args.replay or args.rate)):
        parser.error("Policy and profile are paired, exclusive with replay and restricted to matched closed-loop loads")
    if args.policy_profile and not args.policy_profile.is_file():
        parser.error("Policy profile file is missing")
    signal.signal(signal.SIGTERM, gpu_control.interrupt)
    settings = current_settings(args.environment)
    with locked_directory(args.output_dir):
        for b in args.partitions:
            attempt = start_attempt(args.output_dir / f"b{b}")
            row = {"settings": settings, "args": vars(args).copy(), "initial_boundary": b}
            try:
                # Expose identical serving and monitoring features in both modes.
                with server(args, settings, b, "manual", attempt) as (url, capacity):
                    with contention(args, attempt) as gate:
                        row.update(kv_capacity=capacity, metrics=asyncio.run(
                            measure(args, url, gate, attempt, b)))
                        row["status"] = "ok" if not row["metrics"]["summary"]["failed_requests"] else "invalid"
                print(f"boundary {b}: {row['status']}", flush=True)
            except (RuntimeError, ValueError, OSError, ExceptionGroup) as error:
                row.update(status="failed", reason=repr(error))
                print(f"boundary {b}: {row['reason']}", flush=True)
            finally:
                write_json(attempt / "result.json", row)
                recovered(settings)


if __name__ == "__main__":
    main()
