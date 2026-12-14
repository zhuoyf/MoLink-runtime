# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable open-loop inputs and physical VRAM lease accounting for PP2."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from benchmarks.dynamic_pp import h12
from benchmarks.dynamic_pp.workload_trace import Phase, make_open_trace


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate(plan):
    protocol = plan["protocol"]
    end = plan["duration_s"]
    limit = plan["handoff_deadline_s"]
    if (
        protocol not in ("H", "F")
        or not number(end)
        or not number(limit)
        or not 0 < limit < end <= 600
        or not isinstance(plan["events"], list)
    ):
        raise ValueError("invalid protocol, duration or deadline")
    previous = 0
    for e in plan["events"]:
        at, rank, mib = e["at_s"], e["rank"], e["mib"]
        if (
            not number(at)
            or at < previous
            or type(rank) is not int
            or rank not in (0, 1)
            or type(mib) is not int
            or not 0 < mib <= 13824
        ):
            raise ValueError("overlapping or unsafe event")
        if protocol == "H":
            if "release_s" in e or not number(e["hold_s"]) or e["hold_s"] <= 0:
                raise ValueError("H requires a positive physical hold")
            previous = at + limit + e["hold_s"]
        else:
            if (
                "hold_s" in e
                or not number(e["release_s"])
                or e["release_s"] <= at + limit
            ):
                raise ValueError("F requires an absolute release after the deadline")
            previous = e["release_s"]
        if previous > end:
            raise ValueError("lease can extend past the observation window")


def parse_trace(data, warmup, duration):
    rows = []
    seen = set()
    last = -warmup
    for line in data.splitlines():
        item = json.loads(line)
        at, key = item["arrival_s"], item["request_id"]
        n, m, seed = item["input_tokens"], item["output_tokens"], item["prompt_seed"]
        if (
            not number(at)
            or not last <= at < duration
            or type(key) not in (int, str)
            or key in seen
            or any(type(x) is not int for x in (n, m, seed))
            or min(n, m) < 1
            or n + m > 4096
        ):
            raise ValueError(f"invalid or duplicate request {key!r}")
        seen.add(key)
        rows.append(dict(at=at, input_len=n, output_len=m, seed=seed, request_id=key))
        last = at
    if not rows or last < 0:
        raise ValueError("no measured arrivals")
    return rows


def inputs(event_path, trace_path, warmup):
    raw_plan, raw_trace = event_path.read_bytes(), trace_path.read_bytes()
    plan = json.loads(raw_plan)
    validate(plan)
    arrivals = parse_trace(raw_trace, warmup, plan["duration_s"])
    hashes = dict(
        events_sha256=hashlib.sha256(raw_plan).hexdigest(),
        trace_sha256=hashlib.sha256(raw_trace).hexdigest(),
    )
    return plan, arrivals, hashes


def steps(plan):
    """Release-only steps restore KV in gaps. Adjacent F windows swap directly."""
    events = plan["events"]
    if not events or events[0]["at_s"] > 0:
        yield dict(at_s=0, rank=-1, mib=0)
    for i, e in enumerate(events):
        yield e
        gap = i + 1 == len(events) or e.get("release_s") != events[i + 1]["at_s"]
        if gap:
            # The caller has already received the release from the holder.
            yield dict(at_s=None, rank=-1, mib=0)


def lease_command(event, start, end):
    return dict(hold_s=event.get("hold_s"), until=start + event.get("release_s", end))


def release_at(command, allocated):
    if command["hold_s"] is None:
        return command["until"]
    return min(command["until"], allocated + command["hold_s"])


def account(plan, event, allocated, released):
    """Times relative to the common origin, measured in the holder process."""
    at = event["at_s"]
    end = event.get("release_s", plan["duration_s"])
    delay = allocated - at
    duration = released - allocated
    if duration < 0 or delay < 0:
        raise ValueError("non-monotonic holder timestamps")
    target = event.get("hold_s", end - at)
    expected = event.get("release_s", allocated + target)
    return dict(
        allocated_s=allocated,
        released_s=released,
        held_s=duration,
        delivery_s=delay,
        late_s=max(0.0, delay - plan["handoff_deadline_s"]),
        handoff_on_time=delay <= plan["handoff_deadline_s"],
        release_error_s=released - expected,
        physical_gib_s=duration * event["mib"] / 1024,
        target_gib_s=target * event["mib"] / 1024,
        delivered_gib_s=max(0.0, min(end, released) - allocated) * event["mib"] / 1024,
    )


def totals(plan, rows):
    actual = [r for r in rows if r["rank"] >= 0]
    if len(actual) != len(plan["events"]):
        raise ValueError("incomplete event log")
    result = {
        k: sum(r[k] for r in actual)
        for k in ("target_gib_s", "physical_gib_s", "delivered_gib_s", "late_s")
    }
    target = result["target_gib_s"]
    result["coverage"] = result["delivered_gib_s"] / target if target else None
    result["valid"] = all(
        r["handoff_on_time"]
        and abs(r["release_error_s"]) <= 0.5
        and r["holder"]["reserved_bytes"] == r["requested_bytes"]
        and r["released_s"] <= nxt
        for r, nxt in zip(
            actual, [e["at_s"] + 0.5 for e in plan["events"][1:]] + [plan["duration_s"]]
        )
    )
    if plan["protocol"] == "H" and target:
        result["valid"] &= abs(result["coverage"] - 1) <= 0.01
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rate", type=float, default=0.60)
    parser.add_argument("--warmup", type=float, default=75)
    short = parser.add_mutually_exclusive_group()
    short.add_argument(
        "--move-sweep",
        action="store_true",
        help="Generate a pre-registered H12 migration probe",
    )
    short.add_argument(
        "--gate-full", action="store_true", help="Emit a 145-second H12 policy probe"
    )
    short.add_argument(
        "--screen-h12",
        action="store_true",
        help="Emit a 64-second capacity probe, excluded from S-Cal",
    )
    args = parser.parse_args()
    if not number(args.rate) or not 0 < args.rate <= 100 or not 0 <= args.warmup <= 600:
        parser.error("invalid rate or warmup")
    if args.move_sweep:
        if args.seed not in h12.PROBES:
            parser.error("unregistered migration probe")
        args.rate, args.warmup, _ = h12.PROBES[args.seed]
    args.directory.mkdir(parents=True, exist_ok=False)
    duration = 145 if args.gate_full else 64 if args.screen_h12 else 600
    if args.move_sweep:
        duration = h12.cost_probe(args.seed)[0]["duration_s"]
    profiles = ("H12",) if duration < 600 else ("N", "H8", "H10", "H12", "F12")
    for name in profiles:
        events = []
        if args.move_sweep:
            events = h12.cost_probe(args.seed)[0]["events"]
        elif duration < 600:
            times, hold = ((20, 80), 40) if args.gate_full else ((8, 34), 8)
            events = [
                dict(at_s=t, rank=r, mib=12288, hold_s=hold)
                for t, r in zip(times, (1, 0))
            ]
        elif name != "N":
            for t, rank in zip((100, 200, 300, 400), (1, 0, 1, 0)):
                timing = dict(hold_s=80) if name[0] == "H" else dict(release_s=t + 100)
                events.append(
                    dict(at_s=t, rank=rank, mib=int(name[1:]) * 1024, **timing)
                )
        plan = dict(
            protocol="F" if name == "F12" else "H",
            duration_s=duration,
            handoff_deadline_s=15,
            events=events,
        )
        validate(plan)
        (args.directory / f"{name}.json").write_text(json.dumps(plan, indent=2) + "\n")
    with (args.directory / "requests.jsonl").open("x") as out:
        for i, r in enumerate(
            make_open_trace([Phase(duration, 1)], args.seed, args.rate, args.warmup)
        ):
            print(
                json.dumps(
                    dict(
                        request_id=i,
                        arrival_s=r["at"],
                        input_tokens=2048,
                        output_tokens=512,
                        prompt_seed=r["seed"],
                    )
                ),
                file=out,
            )


if __name__ == "__main__":
    main()
