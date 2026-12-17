# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reconcile requests, token counts, submitted GPU work and PP transactions."""

import json
import math
from collections import Counter
from statistics import mean

import numpy as np

from .pressure import SLOTS_PER_SECOND
from .trial import Trial
from .workload import arrivals, body, order


def check(ok, message):
    if not ok:
        raise ValueError(message)


def requests(plan, events, references):
    """Validate every request, including completions in warmup and drain."""
    items = sorted(
        (x for x in events if x["kind"] == "request"), key=lambda x: x["index"]
    )
    final = events[-1]
    check(not any(x["kind"] == "failure" for x in events), "failed requests")
    check(len(items) == final["completed"] and items, "invalid completion count")
    check(sum(x["n"] for x in items) == final["total_delivered"], "token mismatch")
    all_tokens = final["tokens"]
    check(
        len(all_tokens) == plan.duration
        and all(type(n) is int and n >= 0 for n in all_tokens)
        and sum(all_tokens) == round(final["tps"] * plan.duration),
        "bad token window",
    )
    low = high = 0
    warm, regular = order(plan.seed + 10**7), order(plan.seed)
    for index, r in enumerate(items):
        t, case = r["arrival"], r["case"]
        check(
            index == r["index"]
            and case == next(warm if t < 0 else regular)
            and r["digest"] == references[case]
            and -plan.warmup <= t < plan.duration
            and t <= r["sent"] <= r["first"] <= r["last"],
            f"invalid request {index}",
        )
        info = body(case)
        check(
            (r["prompt"], r["n"]) == (len(info["prompt"]), info["max_tokens"]),
            "wrong request lengths",
        )
        if r["first"] >= 0 and r["last"] < plan.duration:
            low += r["n"]
        if r["last"] >= 0 and r["first"] < plan.duration:
            high += r["n"]
    check(low <= sum(all_tokens) <= high, "impossible in-window total")
    if plan.rate is not None:
        warm_times = arrivals(plan.seed + 10**7, plan.rate, plan.warmup)
        expected = [x - plan.warmup for x in warm_times]
        expected.extend(arrivals(plan.seed, plan.rate, plan.duration))
        check(expected == [r["arrival"] for r in items], "wrong open arrival schedule")
    return [r for r in items if r["arrival"] >= 0]


def latency(items, duration):
    """TTFT includes time waiting at the client. TPOT excludes the first token."""
    check(items, "no measured requests")
    ttft = [1000 * (r["first"] - r["arrival"]) for r in items]
    tpot = [1000 * (r["last"] - r["first"]) / (r["n"] - 1) for r in items]
    e2e = [1000 * (r["last"] - r["arrival"]) for r in items]
    result = {
        "arrivals": len(items),
        "completed_in_window": sum(r["last"] < duration for r in items),
        "delayed_send_ms": 1000 * max(r["sent"] - r["arrival"] for r in items),
        "max_gap_ms": 1000 * max(r["max_gap"] for r in items),
        "input_mean": mean(r["prompt"] for r in items),
        "output_mean": mean(r["n"] for r in items),
    }
    for key, data in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
        for p, value in zip([50, 95, 99], np.percentile(data, [50, 95, 99])):
            result[f"{key}_p{p}_ms"] = float(value)
    for wait, step in ((1500, 100), (5000, 100), (10000, 100), (10000, 150)):
        count = sum(
            r["last"] < duration and a <= wait and b <= step
            for r, a, b in zip(items, ttft, tpot)
        )
        result[f"goodput_{wait}_{step}"] = count / duration
    return result


def pressure(plan, events):
    samples = [e for e in events if e["kind"] == "gpu"]
    switches = [e for e in events if e["kind"] == "switch"]
    check([x["gpu"] for x in switches] == plan.trace, "wrong GPU switches")
    check(len(samples) == plan.duration, "incomplete GPU telemetry")
    for t, item in enumerate(samples):
        i, offset = divmod(t, plan.period)
        extra = plan.trace[i] is not None and plan.units > 0
        check(
            (item["phase"], item["second"], item["gpu"]) == (i, offset, plan.trace[i])
            and item["base_slots"] + item["late"] == SLOTS_PER_SECOND
            and item["slots"] + item["paused"] == item["base_slots"] * extra
            and item["units"] == item["slots"] * plan.units,
            f"GPU schedule mismatch at second {t}",
        )
    return samples, max(abs(x["s"] - i * plan.period) for i, x in enumerate(switches))


def exposure(samples):
    result = {
        "scheduled": sum(r["gpu"] is not None for r in samples) * SLOTS_PER_SECOND,
        "slots": sum(r["slots"] for r in samples),
        "late": sum(r["late"] for r in samples),
        "held": sum(r["paused"] for r in samples),
        "base_slots": sum(r["base_slots"] for r in samples),
    }
    for i in range(2):
        metrics = [r["metrics"][i] for r in samples]
        result[f"peak_temp_{i}"] = max(r["temperature"] for r in metrics)
        for key in ("utilization", "watts", "sm_mhz", "sw_thermal", "hw_thermal"):
            result[f"{key}_{i}"] = mean(float(r[key]) for r in metrics)
    return result


def exposure_balance(phases):
    """Compare actual to scheduled extra GPU work within each matched block."""
    active = [p for p in phases if p["scheduled"]]
    arms = sorted({p["arm"] for p in active})

    def rates(rows):
        delivered = Counter()
        scheduled = Counter()
        for row in rows:
            delivered[row["arm"]] += row["slots"]
            scheduled[row["arm"]] += row["scheduled"]
        check(sorted(scheduled) == arms, "incomplete exposure comparison")
        return {a: delivered[a] / scheduled[a] for a in arms}

    def gap(rows):
        fractions = rates(rows).values()
        return max(fractions) - min(fractions)

    by_arm: dict[str, dict] = {a: {} for a in arms}
    for gpu in sorted({p["gpu"] for p in active}):
        for arm, v in rates(p for p in active if p["gpu"] == gpu).items():
            by_arm[arm][gpu] = v
    by_block = {}
    side_gaps = []
    for block in sorted({p["block"] for p in active}):
        rows = [p for p in active if p["block"] == block]
        by_block[block] = gap(rows)
        for gpu in {p["gpu"] for p in rows}:
            side_gaps.append(gap(p for p in rows if p["gpu"] == gpu))
    return dict(
        by_arm=by_arm,
        by_block=by_block,
        max_gap=max(by_block.values(), default=None),
        max_side_gap=max(side_gaps, default=None),
    )


def transactions(path, start, end, plan):
    moves = []
    for file in path.glob("migrations/*/transaction.log"):
        trans = json.loads(file.read_text())
        check(trans["status"] == "resumed", f"failed migration at {file}")
        counters = trans["output_counters"]
        begin = counters["start"]["time"] - start
        resumed = counters["resumed"]["time"] - start
        finish = counters["end"]["time"] - start
        check(begin <= resumed <= finish, "invalid transaction timestamps")
        metrics = trans["metrics"]
        check(
            trans["snapshot"]["boundary"] == trans["boundary"]
            and not trans["snapshot"]["paused"],
            "invalid migration snapshot",
        )
        moves.append(
            dict(
                run_id=trans["run_id"],
                begin=begin,
                resumed=resumed,
                end=finish,
                target=trans["boundary"],
                window=begin < end and finish >= 0,
                total_ms=trans["total_ms"],
                pause_ms=trans["pause_ms"],
                enter_pause_ms=trans["timings_ms"].get("pause_for_live_enter", 0),
                history_bytes=metrics.get("history_bytes", 0),
                patch_bytes=metrics.get("patch_bytes", 0),
                steps=metrics.get("inference_steps_during_migration", 0),
                output=counters["end"]["tokens"] - counters["start"]["tokens"],
            )
        )
    moves.sort(key=lambda x: x["begin"])
    old = plan.initial
    for m in moves:
        m["source"], old = old, m["target"]
    return moves, old


def controller(path, plan, events, moves, method):
    def lines(kind):
        f = path / "adaptive" / (kind + ".log")
        if not f.exists():
            return []
        return [json.loads(line) for line in f.read_text().splitlines()]

    decisions, outcomes = lines("decision"), lines("outcome")
    if method == "portfolio":
        decisions = [
            json.loads(x) for x in (path / "portfolio.jsonl").read_text().splitlines()
        ]
        check(
            decisions
            and [x["run_id"] for x in decisions if "run_id" in x]
            == [m["run_id"] for m in moves],
            "portfolio receipts disagree",
        )
    elif plan.arm == "static":
        check(not moves and not decisions, "unexpected control activity")
    elif plan.arm == "manual":
        expected = []
        last = plan.initial
        for target in plan.targets:
            if target != last:
                expected.append(target)
            last = target
        check(expected == [m["target"] for m in moves], "different manual schedule")
        check(
            [x["run_id"] for x in events if x["kind"] == "move"]
            == [m["run_id"] for m in moves],
            "manual receipts disagree",
        )
    else:
        report = next(e for e in events if e["kind"] == "adaptive")
        check(
            report["running"] and not report["failure_latched"] and decisions,
            "inactive scheduler",
        )
        success = [r["result"]["run_id"] for r in outcomes if r["status"] == "resumed"]
        check(success == [m["run_id"] for m in moves], "scheduler receipts disagree")
    reasons = Counter(e["reason"] for e in decisions)
    return dict(
        decisions=len(decisions),
        sample_errors=len(lines("sample_error")),
        rejections=sum(r["status"] != "resumed" for r in outcomes),
        reasons=json.dumps(reasons, sort_keys=True),
    )


def audit(path, job, events, refs):
    plan = Trial(**job["plan"])
    start, final = events[0], events[-1]
    lifecycle = json.loads((path / "lifecycle.json").read_text())
    check(lifecycle["exit"] in (0, -15), "abnormal server exit")
    check(
        start["initial"]["boundary"] == plan.initial
        and start["initial"]["scheduler_num_blocks"] == 2048
        and final["communication"] == ["IDLE", "IDLE"]
        and not final["final"]["scheduler_paused"]
        and not final["final"]["gate_active"]
        and not final["final"]["scheduler_kv_used_blocks"],
        "invalid initial layout, KV capacity, or drain",
    )
    measured = requests(plan, events, refs)
    gpus, drift = pressure(plan, events)
    moves, cut = transactions(path, start["start_clock"], plan.duration, plan)
    check(cut == final["final"]["boundary"], "incorrect final cut")
    active = [m for m in moves if m["window"]]
    samples = [s for s in events if s["kind"] == "sample"]
    check(len(samples) == math.ceil(plan.duration / 2), "incomplete health checks")
    metrics = [s["metrics"] for s in samples]
    waiting = [x["vllm:num_requests_waiting"] for x in metrics]
    direction = next((gpu for gpu in plan.trace if gpu is not None), "none")
    method = job.get("method", plan.arm)
    arm = dict(block=job["block"], arm=method)
    windows = []
    for i, gpu in enumerate(plan.trace):
        offset = i * plan.period
        span = slice(offset, offset + plan.period)
        t = final["tokens"][span]
        windows.append(
            dict(
                **arm,
                phase=i,
                gpu="base" if gpu is None else str(gpu),
                tps=mean(t),
                first_15=mean(t[:15]),
                last_45=mean(t[-45:]),
                **exposure(gpus[span]),
            )
        )
    summary = dict(
        **arm,
        seed=plan.seed,
        trace=json.dumps(plan.trace),
        direction=direction,
        period=plan.period,
        rate=plan.rate,
        units=plan.units,
        initial=plan.initial,
        duration=plan.duration,
        tokens=sum(final["tokens"]),
        tps=final["tps"],
        inclusive_tps=final["total_delivered"]
        / (plan.warmup + plan.duration + final["drain_s"]),
        completed=final["completed"],
        preemptions=final["preemptions"],
        errors=final["errors"],
        drain_s=final["drain_s"],
        start_time=start["start_wall"],
        start_s=lifecycle["ready"] - lifecycle["time"],
        shutdown_s=lifecycle["end"] - lifecycle["stop"],
        switch_drift_ms=drift * 1000,
        migrations=len(active),
        all_moves=len(moves),
        migration_s=sum(m["total_ms"] for m in active) / 1000,
        final_pause_s=sum(m["pause_ms"] for m in active) / 1000,
        running=mean(x["vllm:num_requests_running"] for x in metrics),
        waiting=mean(waiting),
        queued_fraction=mean(float(w > 0) for w in waiting),
        peak_kv=max(x["vllm:kv_cache_usage_perc"] for x in metrics),
        resource_conflicts=sum(s["server"].get("status") == 503 for s in samples),
        **controller(path, plan, events, moves, method),
        **latency(measured, plan.duration),
        **exposure(gpus),
    )
    return summary, windows, [dict(**arm, **m) for m in moves]
