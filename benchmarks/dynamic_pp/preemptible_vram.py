# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP serving under actual idle CUDA memory reservations, not compute pressure."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import os
import select
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import aiohttp

from benchmarks.dynamic_pp import gpu_control, h12, replay
from benchmarks.dynamic_pp.partition_search import (
    common_arguments,
    current_settings,
    locked_directory,
    partition,
    recovered,
    server,
    signature,
    start_attempt,
    write_json,
)
from benchmarks.dynamic_pp.workload_trace import Phase, make_open_trace, measure_trace

MIB = 1 << 20
HEADROOM = 1536 * MIB
MIGRATION_SCRATCH = 128 * MIB


STRATEGIES = {
    "static": "fixed",
    "dynamic": "D-Capacity",
    "profile-moves": "migration-calibration",
    "full": "D-Full",
}


def timed_release(
    torch,
    reserved,
    sizes,
    command,
    allocated,
    *,
    clock=time.perf_counter,
    wait=lambda seconds: select.select([sys.stdin], [], [], seconds),
):
    # The holder enforces the timer even if the controller is waiting on a slow RPC.
    # A closed stdin also wakes it so interrupted runs do not strand VRAM.
    until = replay.release_at(command, allocated)
    wait(max(0, until - clock()))
    for i, size in enumerate(sizes):
        if size:
            reserved[i] = None
            sizes[i] = 0
            with torch.accelerator.device_index(i):
                torch.accelerator.empty_cache()
    return {"release_monotonic": clock(), "target_monotonic": until}


def holder():
    import torch

    reserved = [None, None]
    sizes = [0, 0]
    for row in sys.stdin:
        try:
            request = json.loads(row)
            timing = request.get("timing") if isinstance(request, dict) else None
            desired = request["sizes"] if timing else request
            if timing and time.perf_counter() >= timing["until"]:
                raise ValueError("reservation window has closed")
            if len(desired) != 2 or any(type(x) is not int or x < 0 for x in desired):
                raise ValueError("expected two nonnegative reservation sizes")
            for i, size in enumerate(desired):
                if size != sizes[i]:
                    reserved[i] = None
                    sizes[i] = 0
                    with torch.accelerator.device_index(i):
                        torch.accelerator.empty_cache()
            before = [torch.accelerator.get_memory_info(i)[0] for i in range(2)]
            for i, size in enumerate(desired):
                if size == sizes[i]:
                    continue
                if size + HEADROOM > before[i]:
                    raise RuntimeError(
                        f"rank {i}: not enough free VRAM for a safe reservation "
                        f"(free={before[i]}, requested={size}, reserve={HEADROOM})"
                    )
                # Allocates capacity without ongoing compute or copies.
                reserved[i] = torch.empty(size, device=f"cuda:{i}", dtype=torch.uint8)
                sizes[i] = reserved[i].numel()
            allocated = time.perf_counter()
            print(
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "allocation_monotonic": allocated,
                        "reserved_bytes": sizes,
                        "free_before_bytes": before,
                        "free_after_bytes": [
                            torch.accelerator.get_memory_info(i)[0] for i in range(2)
                        ],
                    }
                ),
                flush=True,
            )
            if timing:
                released = timed_release(torch, reserved, sizes, timing, allocated)
                print(json.dumps(released), flush=True)
        except (RuntimeError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


@contextlib.contextmanager
def reservation(attempt):
    with (attempt / "holder.log").open("w") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "benchmarks.dynamic_pp.preemptible_vram", "holder"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
        )
        try:

            def update(sizes, timing=None):
                if sizes is not None:
                    command = dict(sizes=sizes, timing=timing) if timing else sizes
                    child.stdin.write(json.dumps(command) + "\n")
                    child.stdin.flush()
                result = json.loads(child.stdout.readline())
                if timing or sizes is None:
                    with (attempt / "holder.jsonl").open("a") as journal:
                        print(json.dumps(result), file=journal)
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result

            update([0, 0])  # Initialize CUDA contexts prior to the measured trace.
            yield update
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                gpu_control.stop_child(child)
            child.stdout.close()


def projected_blocks(workers, reserve_bytes, block_cap, *, migrating):
    """Use per-rank budgets and slab rounding, with a safety margin for the holder."""
    by_stage = {w["stage"]: w["capacity_memory"] for w in workers}
    limits = []
    budgets = []
    for i, requested in enumerate(reserve_bytes):
        m = by_stage[i]
        cuda_budget = (
            m["non_kv_bytes"]
            + m["kv_physical_bytes"]
            + m["allocator_reusable_bytes"]
            + m["device_free_bytes"]
            - requested
            - (HEADROOM if requested else 0)
        )
        budget = min(m["budget_bytes"], cuda_budget)
        budgets.append(budget)
        weight = m["non_kv_bytes"] + m["incoming_weights_bytes"]
        peak = budget - weight - MIGRATION_SCRATCH
        final = peak + by_stage[1 - i]["incoming_weights_bytes"]
        groups_and_budgets = [(m["final_layer_groups"], final)]
        if migrating:
            groups_and_budgets.append((m["intermediate_layer_groups"], peak))
        for groups, available in groups_and_budgets:
            limits.append(
                max(0, available // (groups * m["slab_bytes"])) * m["slots_per_slab"]
            )
    return min(block_cap, *limits), budgets


def post_handoff_block_ceiling(workers, free_bytes, current):
    """Additional physically allocatable slabs after the holder has reserved memory."""
    limits = []
    for worker in workers:
        m = worker["capacity_memory"]
        bytes_per_row = m["slab_bytes"] * m["final_layer_groups"]
        free = free_bytes[worker["stage"]]
        rows = max(0, free - HEADROOM - MIGRATION_SCRATCH) // bytes_per_row
        limits.append(current + rows * m["slots_per_slab"])
    return min(limits)


def project_cuts(workers, old, candidates, reserve_bytes, block_cap):
    """Project every aligned cut from one snapshot plus the new byte budgets."""
    out = {}
    estimated = {}
    for b in candidates:
        adjusted = []
        for w in workers:
            i = w["stage"]
            have, want = (old, b) if i == 0 else (32 - old, 32 - b)
            m = w["capacity_memory"]
            adjusted.append(
                {
                    "stage": i,
                    "capacity_memory": {
                        **m,
                        "incoming_weights_bytes": max(0, want - have)
                        * m["weight_bytes_per_layer"],
                        "intermediate_layer_groups": max(have, want) // 2,
                        "final_layer_groups": want // 2,
                    },
                }
            )
        out[b], estimated[b] = projected_blocks(
            adjusted, reserve_bytes, block_cap, migrating=False
        )
    return out, estimated


async def prepare_move(
    call,
    resize,
    row,
    target,
    projected,
    minimum,
    deadline,
    decision,
    *,
    clock=time.perf_counter,
):
    """Check live capacity and the same absolute handoff budget before commit."""

    async def probe():
        return await call("GET", "migration_capacity", boundary=target)

    def veto(reason):
        row["decision_veto"] = reason
        if decision is None or decision.required:
            raise RuntimeError(f"cannot execute required move: {reason}")
        return False

    peak = await probe()
    limit = min(projected[target], peak["capacity"])
    if limit < minimum:
        return veto("live_capacity")
    if deadline is not None and clock() + decision.cost_s >= deadline:
        return veto("deadline_before_resize")
    if peak["num_blocks"] > limit:
        row["pre_move_resize_ms"] = await resize(limit, row)
        peak = await probe()
    if not peak["feasible"] or peak["capacity"] < minimum:
        return veto("peak_infeasible")
    if deadline is not None and clock() + decision.tail_s >= deadline:
        return veto("deadline_before_commit")
    return True


async def measure(
    args, url, attempt, initial, update, plan=None, trace=None, policy=None
):
    targets = None
    if args.method == "profile-moves" and args.seed in h12.PROBES:
        _, targets = h12.cost_probe(args.seed)
    events = []
    boundary = initial
    phases = (
        [Phase(plan["duration_s"], 1)]
        if plan
        else [Phase(args.period, 1) for _ in args.reserve_rank]
    )
    # One maximum-context request plus the null block; concurrency may queue.
    minimum = 257
    demand = min(
        args.fixed_blocks,
        1 + args.concurrency * ((args.input_length + args.output_length + 15) // 16),
    )
    bench = argparse.Namespace(
        url=url,
        model=args.model.name,
        seed=args.seed,
        warmup=args.warmup,
        output_len=args.output_length,
        concurrency=args.concurrency,
        request_timeout=args.request_timeout,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_tpot_ms=args.slo_tpot_ms,
        fixed_input_len=args.input_length,
        throughput_bin_seconds=(
            args.throughput_bin_seconds
            if plan or args.request_rate is not None or args.target_waiting
            else None
        ),
        monitor_interval_seconds=min(2, args.throughput_bin_seconds),
        stop_at_cutoff=args.stop_at_cutoff,
        drain_seconds=args.drain_seconds,
        target_waiting=args.target_waiting,
        max_num_seqs=args.max_num_seqs,
        replay_log=attempt / "requests.jsonl" if plan else None,
    )

    async def hook(session, start):
        nonlocal boundary

        async def call(method, route, payload=None, **query):
            async with session.request(
                method, f"{url}/molink/{route}", json=payload, params=query
            ) as response:
                body = await response.json()
                if not response.ok:
                    raise RuntimeError(f"{route}: HTTP {response.status}: {body}")
                return body

        async def resize(blocks, row, lease=None):
            t = time.perf_counter()

            entry = {"target": blocks}
            row.setdefault("resizes", []).append(entry)

            async def apply(recompute=False):
                result = await call(
                    "POST", "resize_kv", {"num_blocks": blocks, "recompute": recompute}
                )
                entry["recompute_requests"] = result.get("recompute_requests", 0)
                entry["reclaimed_slab_bytes"] = [
                    w["reclaimed_slab_bytes"]
                    for w in result.get("workers", [])
                    if "reclaimed_slab_bytes" in w
                ]

            try:
                await apply()
            except RuntimeError as exc:
                if "KV shrink would release active request blocks" not in str(exc):
                    raise
                state = await call("GET", "monitor")
                entry["used_at_conflict"] = state["used_blocks"]
                grace = min(args.resize_grace, args.period / 2)
                owner = lease or f"vram-{os.getpid()}"
                if lease is None:
                    await call(
                        "POST",
                        "admission",
                        {"action": "open", "owner": owner, "timeout": grace + 2},
                    )
                try:
                    async with asyncio.timeout(grace):
                        while True:
                            await asyncio.sleep(0.1)
                            try:
                                await apply()
                                break
                            except RuntimeError as retry:
                                if (
                                    "KV shrink would release active request blocks"
                                    not in str(retry)
                                ):
                                    raise
                except TimeoutError:
                    if not args.recompute_shrink:
                        raise
                    state = await call("GET", "monitor")
                    entry["used_before_recompute"] = state["used_blocks"]
                    await apply(recompute=True)
                finally:
                    if lease is None:
                        await call(
                            "POST", "admission", {"action": "close", "owner": owner}
                        )
            return (time.perf_counter() - t) * 1000

        schedule = (
            replay.steps(plan)
            if plan
            else (
                dict(at_s=args.period * i, rank=r, mib=args.reserve_mib)
                for i, r in enumerate(args.reserve_rank)
            )
        )
        for i, step in enumerate(schedule):
            rank = step["rank"]
            deadline = start + (
                step["at_s"] if step["at_s"] is not None else events[-1]["released_s"]
            )
            timing = (
                replay.lease_command(step, start, plan["duration_s"])
                if plan and rank >= 0
                else None
            )
            lead = args.notice_seconds if rank >= 0 else 0
            await asyncio.sleep(max(0, deadline - lead - time.perf_counter()))
            lease = None
            requested = [step["mib"] * MIB if k == rank else 0 for k in range(2)]
            row = {
                "phase": i,
                "scheduled_seconds": deadline - start,
                "rank": rank,
                "requested_bytes": requested,
                "from": boundary,
            }
            events.append(row)
            try:
                if lead:
                    owner = f"vram-pre-{os.getpid()}"
                    await call(
                        "POST",
                        "admission",
                        {
                            "action": "open",
                            "owner": owner,
                            "timeout": lead + min(20, args.period / 2) + 15,
                        },
                    )
                    lease = owner
                    row["notice_seconds"] = time.perf_counter() - start
                    row["kv_blocks_at_notice"] = (await call("GET", "monitor"))[
                        "used_blocks"
                    ]
                await asyncio.sleep(max(0, deadline - time.perf_counter()))
                event = time.perf_counter()
                row["seconds"] = event - start
                if lead:
                    row["kv_blocks_at_reclaim"] = (await call("GET", "monitor"))[
                        "used_blocks"
                    ]
                physical = await asyncio.to_thread(update, [0, 0])
                row["previous_holder_released_seconds"] = time.perf_counter() - start
                current = await call("GET", "migration_capacity", boundary=boundary)
                plan_at = time.perf_counter()
                candidates = (
                    [boundary]
                    if args.method == "static"
                    else sorted(set(args.candidates) | {boundary})
                )
                projected, budgets = project_cuts(
                    current["workers"],
                    boundary,
                    candidates,
                    requested,
                    args.fixed_blocks,
                )
                ordered = sorted(
                    candidates,
                    key=lambda b: (
                        min(projected[b], demand),
                        -abs(b - 16),
                        b == boundary,
                    ),
                    reverse=True,
                )
                available = projected[boundary]
                row.update(
                    budget_bytes=budgets[boundary],
                    candidates=projected,
                    predicted_cut=ordered[0],
                    predictor_ms=(time.perf_counter() - plan_at) * 1000,
                    snapshot_ms=(plan_at - event) * 1000,
                )
                profiling = args.method == "profile-moves"
                decision = cutoff = None
                if policy is not None:
                    if rank >= 0:
                        cutoff = deadline + args.handoff_deadline
                    state = await call("GET", "monitor")
                    decision = policy.choose(
                        observed=event,
                        now=time.perf_counter(),
                        deadline=cutoff,
                        current=boundary,
                        rank=rank,
                        mib=sum(requested) // MIB,
                        projected=projected,
                        ordered=ordered,
                        minimum=minimum,
                        saturated=state["waiting_requests"] > 0,
                    )
                    row["decision"] = asdict(decision)
                    row["waiting_at_decision"] = state["waiting_requests"]
                    row["capacity_cut"] = ordered[0]
                    row["predicted_cut"] = decision.target
                    ordered = [decision.target]
                elif profiling:
                    state = await call("GET", "monitor")
                    row["used_before_move"] = state["used_blocks"]
                    row["waiting_at_decision"] = state["waiting_requests"]
                    row["capacity_cut"] = ordered[0]
                    ordered = [ordered[0] if targets is None else targets[i]]
                    row["predicted_cut"] = ordered[0]
                early = (
                    profiling
                    or policy is not None
                    or (
                        rank >= 0
                        and args.method == "dynamic"
                        and available * 4 < demand * 3
                    )
                )
                if early and ordered[0] != boundary:
                    target = ordered[0]
                    if profiling or policy is not None:
                        ready = await prepare_move(
                            call,
                            resize,
                            row,
                            target,
                            projected,
                            minimum,
                            cutoff,
                            decision,
                        )
                        if not ready:
                            ordered = [boundary]
                            current = await call(
                                "GET", "migration_capacity", boundary=boundary
                            )
                            physical = await asyncio.to_thread(update, [0, 0])
                    else:
                        peak = await call("GET", "migration_capacity", boundary=target)
                        ready = peak["feasible"]
                    if ready:
                        move = await call(
                            "POST",
                            "reconfigure",
                            {
                                "boundary": target,
                                "mode": "async",
                                "expected_boundary": boundary,
                                "kv_block_limit": projected[target],
                                "bounded_patch_wait": True,
                            },
                        )
                        row["migration_before_handoff"] = rank >= 0
                        row["migration_ms"] = move.get("total_ms")
                        row["migration_pause_ms"] = move.get("pause_ms")
                        boundary = target
                        current = await call(
                            "GET", "migration_capacity", boundary=boundary
                        )
                        physical = await asyncio.to_thread(update, [0, 0])
                        projected, budgets = project_cuts(
                            current["workers"],
                            boundary,
                            candidates,
                            requested,
                            args.fixed_blocks,
                        )
                        ordered = [boundary]
                        available = projected[boundary]
                        row["budget_bytes"] = budgets[boundary]
                if available < minimum:
                    raise RuntimeError(
                        f"current cut cannot retain {minimum} KV blocks "
                        f"under the budget: {available}"
                    )
                old_blocks = current["num_blocks"]
                capped = min(old_blocks, available)
                if capped < old_blocks:
                    row["pre_reservation_resize_ms"] = await resize(capped, row, lease)
                    old_blocks = capped
                    physical = await asyncio.to_thread(update, [0, 0])
                if rank >= 0:
                    m = next(
                        w["capacity_memory"]
                        for w in current["workers"]
                        if w["stage"] == rank
                    )
                    bytes_per_row = m["slab_bytes"] * m["final_layer_groups"]
                    # The holder needs physically free pages, not reusable
                    # bytes counted in vLLM's private caching allocator.
                    for _ in range(4):
                        free = physical["free_after_bytes"][rank]
                        deficit = requested[rank] + HEADROOM + 128 * MIB - free
                        if deficit <= 0:
                            break
                        drop = (1 + math.ceil(deficit / bytes_per_row)) * m[
                            "slots_per_slab"
                        ]
                        capped = max(minimum, capped - drop)
                        if capped >= old_blocks or old_blocks == minimum:
                            break
                        row["physical_shrink_ms"] = row.get(
                            "physical_shrink_ms", 0
                        ) + await resize(capped, row, lease)
                        old_blocks = capped
                        physical = await asyncio.to_thread(update, [0, 0])
                row["pre_handoff_free_bytes"] = physical["free_after_bytes"]
                if lease:
                    state = await call("GET", "monitor")
                    row["kv_before_handoff"] = state["used_blocks"]
                    row["pool_before_handoff"] = state["num_blocks"]
                    if not state["migration_admission_gate"]["enabled"]:
                        raise RuntimeError(
                            "notice admission lease expired before handoff"
                        )
                    if state["used_blocks"] > capped or state["num_blocks"] > capped:
                        raise RuntimeError("active KV exceeds the handoff capacity")
                row["holder"] = (
                    await asyncio.to_thread(update, requested, timing)
                    if timing
                    else await asyncio.to_thread(update, requested)
                )
                handoff_at = time.perf_counter()
                row["holder_ack_seconds"] = handoff_at - start
                row["handoff_ms"] = (handoff_at - event) * 1000
                row["handoff_from_scheduled_ms"] = (handoff_at - deadline) * 1000
                if args.handoff_deadline is not None and rank >= 0:
                    row["handoff_on_time"] = (
                        row["handoff_from_scheduled_ms"] <= 1000 * args.handoff_deadline
                    )
                if lease:
                    row["admission"] = await call(
                        "POST", "admission", {"action": "close", "owner": lease}
                    )
                    lease = None
                desired = None
                for b in ordered:
                    if projected[b] < minimum:
                        continue
                    v = await call("GET", "migration_capacity", boundary=b)
                    if v["feasible"] and v["capacity"] >= minimum:
                        desired = b
                        break
                if desired is None:
                    raise RuntimeError(
                        "no executable partition under the current budget"
                    )
                applied = min(
                    projected[desired],
                    *(w["max_final_blocks"] for w in v["workers"]),
                )
                if rank >= 0 and desired == boundary:
                    # A GPU swap can make the same cut feasible with more KV.
                    # Grow only after the new reservation completes, and only
                    # from measured physical headroom, not torch reusable bytes.
                    post_ceiling = post_handoff_block_ceiling(
                        v["workers"], row["holder"]["free_after_bytes"], capped
                    )
                    row["post_handoff_block_ceiling"] = post_ceiling
                    applied = min(applied, post_ceiling)
                row.update(
                    to=desired, validated_blocks=v["capacity"], applied_blocks=applied
                )
                if desired != boundary:
                    move = await call(
                        "POST",
                        "reconfigure",
                        {
                            "boundary": desired,
                            "mode": "async",
                            "expected_boundary": boundary,
                            "kv_block_limit": applied,
                            "bounded_patch_wait": True,
                        },
                    )
                    row["migration_ms"] = move.get("total_ms")
                    row["migration_pause_ms"] = move.get("pause_ms")
                    boundary = desired
                else:
                    live = await call("GET", "migration_capacity", boundary=boundary)
                    if live["num_blocks"] != applied:
                        row["post_reservation_resize_ms"] = await resize(applied, row)
                row["effective_ms"] = (time.perf_counter() - event) * 1000
                if plan:
                    state = await call("GET", "monitor")
                    row["pool_after"] = state["num_blocks"]
                    row["used_after"] = state["used_blocks"]
                    row["admission_blocked"] = state["migration_admission_gate"][
                        "enabled"
                    ]
                    if (
                        row["admission_blocked"]
                        or state["used_blocks"] > state["num_blocks"]
                    ):
                        raise RuntimeError("admission or KV invariant failed")
                if timing:
                    allocated = row["holder"]["allocation_monotonic"]
                    row["ack_delay_s"] = handoff_at - allocated
                    write_json(attempt / "timeline.json", events)
                    await asyncio.sleep(
                        max(
                            0,
                            replay.release_at(timing, allocated) - time.perf_counter(),
                        )
                    )
                    released = await asyncio.to_thread(update, None)
                    row["release_ack_s"] = time.perf_counter() - start
                    row.update(
                        replay.account(
                            plan,
                            step,
                            allocated - start,
                            released["release_monotonic"] - start,
                        )
                    )
                    if plan["protocol"] == "H" and not row["handoff_on_time"]:
                        raise RuntimeError(
                            "H deadline missed, cannot guarantee the remaining schedule"
                        )
            except Exception as exc:
                row["error"] = repr(exc)
                raise
            finally:
                try:
                    if lease:
                        row["admission"] = await call(
                            "POST", "admission", {"action": "close", "owner": lease}
                        )
                finally:
                    write_json(attempt / "timeline.json", events)

    if args.steady:
        # Enforce real capacity before submitting even the warm-up requests.
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=args.request_timeout)
        ) as session:
            await hook(session, time.perf_counter())
        return await measure_trace(bench, phases, None)
    arrivals = trace
    if args.request_rate is not None:
        arrivals = [
            {**r, "input_len": args.input_length}
            for r in make_open_trace(phases, args.seed, args.request_rate, args.warmup)
        ]
    measured = await measure_trace(bench, phases, arrivals, hook=hook)
    if plan:
        measured["leases"] = replay.totals(plan, events)
        rows = measured["requests"]
        if len(rows) != len(trace) or any(r.get("not_dispatched") for r in rows):
            raise RuntimeError("trace dispatch incomplete")
        if (
            sum(r["window_tokens"] for r in rows)
            != measured["summary"]["output_tokens"]
        ):
            raise RuntimeError("inconsistent stream totals")
    measured["handoff_misses"] = sum(
        not row.get("handoff_on_time", True) for row in events
    )
    measured["recompute_requests_at_handoff"] = sum(
        resize.get("recompute_requests", 0)
        for row in events
        for resize in row.get("resizes", [])
    )
    return measured


def main():
    if sys.argv[1:] == ["holder"]:
        holder()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser, default_environment="H0")
    parser.add_argument("--method", choices=tuple(STRATEGIES), required=True)
    parser.add_argument("--partitions", type=partition, nargs="+", required=True)
    parser.add_argument(
        "--candidates", type=partition, nargs="+", default=list(range(2, 32, 2))
    )
    parser.add_argument("--reserve-mib", type=int)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--reclaim-profile", type=Path)
    parser.add_argument(
        "--reserve-rank",
        type=int,
        choices=(-1, 0, 1),
        nargs="+",
        default=None,
    )
    parser.add_argument("--input-length", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--period", type=float, default=40)
    parser.add_argument("--notice-seconds", type=float, default=0)
    parser.add_argument("--resize-grace", type=float, default=20)
    parser.add_argument("--recompute-shrink", action="store_true")
    parser.add_argument("--handoff-deadline", type=float)
    load = parser.add_mutually_exclusive_group()
    load.add_argument("--request-rate", type=float)
    load.add_argument("--target-waiting", type=int, choices=(1, 2))
    parser.add_argument("--throughput-bin-seconds", type=float, default=5)
    parser.add_argument("--stop-at-cutoff", action="store_true")
    parser.add_argument(
        "--drain-seconds",
        type=float,
        help="Shared replay drain cap after measurement (default 600 s)",
    )
    parser.add_argument(
        "--steady", action="store_true", help="Apply one fixed budget before warm-up"
    )
    args = parser.parse_args()
    if (args.method == "full") != bool(args.reclaim_profile) or (
        args.method == "full" and not args.events
    ):
        parser.error("full requires replay and its own --reclaim-profile")
    if args.method == "profile-moves":
        if not args.events or args.partitions != [16]:
            parser.error("migration calibration requires replay from 16/16")
        if args.seed == 31003:
            args.candidates = [14, 16, 18]
        elif args.seed not in h12.PROBES or tuple(args.candidates) != h12.CUTS:
            parser.error("invalid migration probe seed or candidates")
    plan = trace = None
    if args.events or args.trace:
        if not (args.events and args.trace) or any(
            (
                args.request_rate is not None,
                args.reserve_rank,
                args.reserve_mib is not None,
                args.target_waiting,
                args.steady,
                args.notice_seconds,
                args.retry_failed,
                args.handoff_deadline is not None,
            )
        ):
            parser.error("--trace and --events exclude legacy load/reservation options")
        try:
            plan, trace, hashes = replay.inputs(args.events, args.trace, args.warmup)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            parser.error(f"invalid replay inputs: {exc}")
        if len(set(args.partitions)) != len(args.partitions):
            parser.error("duplicate replay partitions")
        if args.drain_seconds is None:
            args.drain_seconds = 0 if args.stop_at_cutoff else 600
        elif args.stop_at_cutoff or not 0 < args.drain_seconds <= 3600:
            parser.error(
                "--drain-seconds requires 0 < seconds <= 3600 and no --stop-at-cutoff"
            )
        if (
            args.method == "profile-moves"
            and args.seed in h12.PROBES
            and (
                plan != h12.cost_probe(args.seed)[0]
                or args.warmup != h12.PROBES[args.seed][1]
            )
        ):
            parser.error("unexpected migration probe plan or warmup")
        args.duration = plan["duration_s"]
        args.handoff_deadline = plan["handoff_deadline_s"]
    else:
        if args.drain_seconds is not None:
            parser.error("--drain-seconds requires replay inputs")
        args.reserve_rank = args.reserve_rank or [-1, 1, 0, -1]
        if args.reserve_mib is None:
            parser.error("legacy mode requires --reserve-mib")
    if not (
        args.environment == "H0"
        and args.fixed_blocks
        and 0 <= args.notice_seconds <= min(args.warmup, args.period / 2)
        and 0 < args.resize_grace <= 60
        and (
            args.handoff_deadline is None
            or plan
            or 0 < args.handoff_deadline <= args.period
        )
        and (args.request_rate is None or args.request_rate > 0)
        and 0.25 <= args.throughput_bin_seconds <= args.period
        and (
            not args.stop_at_cutoff
            or plan
            or args.request_rate is not None
            or args.target_waiting
        )
        and (not args.target_waiting or (args.stop_at_cutoff and not args.steady))
        and (plan or 0 < args.reserve_mib <= 13824)
        and 5 <= args.period <= 600
        and 0 < args.input_length + args.output_length <= 4096
        and 0 < args.concurrency <= 64
        and all(b % 2 == 0 for b in args.partitions + args.candidates)
    ):
        parser.error(
            "require H0, a KV ceiling, bounded load/reservations and aligned cuts"
        )
    # Keep enough KV for every running sequence to reach its output limit.
    # Requests above this cap can wait without holding KV.
    args.max_num_seqs = (
        min(
            64,
            (args.fixed_blocks - 1)
            // ((args.input_length + args.output_length + 15) // 16),
        )
        if args.target_waiting
        else 64
    )
    if args.max_num_seqs < 1:
        parser.error("the KV budget cannot hold one full request")
    if args.steady and (
        args.method != "static" or len(args.reserve_rank) != 1 or args.notice_seconds
    ):
        parser.error("--steady needs a static cut, one reserve rank and no notice")
    signal.signal(signal.SIGTERM, gpu_control.interrupt)
    settings = current_settings(args.environment)
    profile = None
    if args.reclaim_profile:
        from benchmarks.dynamic_pp.reclaim_calibration import conditions
        from benchmarks.dynamic_pp.reclaim_policy import ReclaimPolicy

        raw = args.reclaim_profile.read_bytes()
        profile = json.loads(raw)
        hashes["profile_sha256"] = hashlib.sha256(raw).hexdigest()
        if profile["conditions"] != conditions(
            signature(args, settings, cli=vars(args))
        ):
            parser.error("incompatible profile hardware, model or controls")
    failed = False
    with locked_directory(args.output_dir):
        if plan and any(args.output_dir.glob("b*/attempt-*")):
            parser.error("existing replay attempts: choose a fresh directory")
        for b in args.partitions:
            policy = ReclaimPolicy(profile) if profile is not None else None
            attempt = start_attempt(args.output_dir / f"b{b}")
            row = {
                "args": vars(args).copy(),
                "initial_boundary": b,
                "status": "interrupted",
            }
            if plan:
                config = signature(
                    args,
                    settings,
                    **hashes,
                    plan=plan,
                    initial_boundary=b,
                    strategy=STRATEGIES[args.method],
                    cli=vars(args),
                )
                write_json(attempt / "manifest.json", config)
                write_json(attempt / "result.json", row)
            try:
                with (
                    server(args, settings, b, "manual", attempt) as (url, capacity),
                    reservation(attempt) as update,
                ):
                    row.update(
                        startup_capacity=capacity,
                        metrics=asyncio.run(
                            measure(args, url, attempt, b, update, plan, trace, policy)
                        ),
                    )
                invalid = row["metrics"]["summary"]["failed_requests"] or row[
                    "metrics"
                ].get("handoff_misses", 0)
                if plan:
                    invalid |= not row["metrics"]["leases"]["valid"]
                    invalid |= bool(row["metrics"]["drain"]["censored_at_drain"])
                    invalid |= any("error" in r for r in row["metrics"]["requests"])
                row["status"] = "invalid" if invalid else "ok"
            except Exception as exc:
                row.update(status="failed", reason=repr(exc))
            finally:
                write_json(attempt / "result.json", row)
                recovered(settings)
            failed |= row["status"] != "ok"
            print(f"boundary {b}: {row['status']} {row.get('reason', '')}", flush=True)
    if plan and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
