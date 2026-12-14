# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-registered H12 controls. Scripted actions are for cost probes only."""

from benchmarks.dynamic_pp.select_static import CUTS

# Counterbalance instrumented pressure, direction and run order.
# Values are arrivals/s, warmup seconds and whether ranks are mirrored.
PROBES = {
    31011: (0.18, 45, False),
    31012: (0.60, 75, True),
    31013: (0.60, 75, False),
    31014: (0.18, 45, True),
}
PILOT = 41001
TEST_SEEDS = tuple(range(51001, 51009))
S_CAL = 16
FIXED_CUTS = (14, 16, 18)
CELLS = tuple(("static", b) for b in FIXED_CUTS) + (("dynamic", S_CAL), ("full", S_CAL))
# Pressure rank, cut under reclaim, cut on release. All six normal-state
# directed edges within 14/16/18 and the capacity baseline's wide moves.
ROUTE = (
    (1, 20, 16),
    (0, 12, 16),
    (1, 18, 16),
    (0, 14, 18),
    (0, 16, 14),
    (1, 18, 14),
    (1, 16, 18),
    (0, 14, 16),
)


def cost_probe(seed):
    mirror = PROBES[seed][2]
    events = []
    targets = [16]
    for i, (rank, b, after) in enumerate(ROUTE):
        if mirror:
            rank, b, after = 1 - rank, 32 - b, 32 - after
        events.append(dict(at_s=12 + 36 * i, rank=rank, mib=12288, hold_s=8))
        targets.extend((b, after))
    return dict(
        protocol="H", duration_s=300, handoff_deadline_s=15, events=events
    ), targets


def expected_edges(seed):
    plan, targets = cost_probe(seed)
    keys = []
    for i, e in enumerate(plan["events"]):
        a, b, c = targets[2 * i : 2 * i + 3]
        keys.extend((f"{e['rank']}:12288:{a}:{b}", f"-1:0:{b}:{c}"))
    return keys


def evaluation_matrix():
    return dict(
        seeds=TEST_SEEDS,
        s_cal=S_CAL,
        fixed_cuts=FIXED_CUTS,
        dynamic_initial_cut=S_CAL,
        cell_fields=("method", "initial_boundary"),
        stream_transport="fresh_connection_per_post",
        candidates=CUTS,
        order={
            seed: CELLS[i % len(CELLS) :] + CELLS[: i % len(CELLS)]
            for i, seed in enumerate(TEST_SEEDS)
        },
        rate=0.60,
        warmup_s=75,
        duration_s=600,
        drain_s=600,
        input_tokens=2048,
        output_tokens=512,
        kv_ceiling=4096,
        protocol="H",
        mib=12288,
        events=[(100, 1), (200, 0), (300, 1), (400, 0)],
        deadline_s=15,
        hold_s=80,
        ttft_ms=1500,
        tpot_ms=100,
    )
