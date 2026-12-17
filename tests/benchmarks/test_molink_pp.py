# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check PP serving experiment design and audit rules without a GPU server."""

import itertools
from collections import Counter
from dataclasses import asdict

import pytest

from benchmarks.overheads.molink_pp.audit import exposure_balance, latency, pressure
from benchmarks.overheads.molink_pp.capacity import CUTS
from benchmarks.overheads.molink_pp.design import (
    ARMS,
    STATES,
    choose,
    grid,
    paired,
    select,
)
from benchmarks.overheads.molink_pp.paired_stats import (
    compare,
    meets_threshold,
    order_randomization,
    sign_p,
)
from benchmarks.overheads.molink_pp.trial import Trial
from benchmarks.overheads.molink_pp.workload import CASES, arrivals, body, order


@pytest.fixture
def selection():
    return choose({16: [180, 123, 120], 12: [146, 147, 105], 20: [151, 101, 151]})


def test_independent_grid_reverses_phases_and_preserves_balanced_orders():
    jobs = grid({str(i): {"eligible": True} for i in CUTS}, units=7)
    orders = Counter(tuple(j["plan"]["trace"]) for j in jobs)
    assert orders == {seq: 5 for seq in itertools.permutations(STATES)}
    for cut in CUTS:
        a, b = [j["plan"] for j in jobs if j["plan"]["initial"] == cut]
        assert a["seed"] != b["seed"]
        assert a["trace"] == b["trace"][::-1]


def test_selection_uses_only_steady_tokens_and_requires_both_seeds():
    trials = [
        (
            Trial("static", seed, [1, None, 0], 7, period=16, initial=cut),
            [9999] * 15 + [b] + [9999] * 15 + [n] + [9999] * 15 + [a],
        )
        for seed in [6101, 6102]
        for cut, n, a, b in [
            (12, 150, 155, 105),
            (16, 180, 120, 120),
            (20, 150, 105, 155),
        ]
    ]
    choice = select(trials)
    assert choice["static"] == 16
    assert choice["targets"] == [16, 12, 20]
    assert choice["estimate"] == pytest.approx(165.0)
    with pytest.raises(ValueError, match="incomplete grid"):
        select(trials[:-1])


def test_static_selection_breaks_ties_by_distance_then_cut():
    rates = {k: [120, 100, 100] for k in [18, 14, 20]}
    assert choose(rates)["static"] == 14
    rates[16] = [120, 100, 100]
    assert choose(rates)["static"] == 16


def test_primary_schedule_pairs_seeds_and_balances_each_direction(selection):
    jobs = paired("main", 7, selection)
    sequences = []
    for _, rows in itertools.groupby(jobs, key=lambda j: j["block"]):
        plans = [Trial(**j["plan"]) for j in rows]
        first = plans[0]
        assert first.duration == 1200
        sequences.append((first.trace[1], tuple(t.arm for t in plans)))
        for t in plans:
            assert (t.trace, t.seed) == (first.trace, first.seed)
            assert (t.targets is None) == (t.arm != "manual")
    assert sorted(sequences) == sorted(
        itertools.product([0, 1], itertools.permutations(ARMS))
    )


def test_open_schedule_matches_arrivals_and_cases_independent_of_runtime(selection):
    jobs = paired("open", 7, selection)
    clocks = []
    for job in jobs[:3]:
        t = Trial(**job["plan"])
        assert t.rate == pytest.approx(0.75)
        clocks.append(list(zip(arrivals(t.seed, t.rate, t.duration), order(t.seed))))
    assert clocks[0] == clocks[1] == clocks[2]
    assert len(clocks[0]) > CASES
    lengths = Counter(
        (len(body(i)["prompt"]), body(i)["max_tokens"]) for i in range(CASES)
    )
    assert len(lengths) == 16
    assert set(lengths.values()) == {6}


def test_latency_includes_client_delay_and_excludes_late_completions_from_goodput():
    item = dict(arrival=0, sent=0.8, first=1, last=1.25, n=6, prompt=128, max_gap=0.06)
    metrics = latency([item, dict(item, arrival=1, sent=1.8, first=2, last=2.25)], 2)
    assert metrics["ttft_p50_ms"] == 1000
    assert metrics["tpot_p50_ms"] == 50
    assert metrics["goodput_1500_100"] == 0.5


def test_thermal_holds_are_accounted_for_and_never_silently_filled():
    t = Trial("static", 4, [1], 7, period=1)
    slot = dict(
        kind="gpu",
        gpu=1,
        phase=0,
        second=0,
        late=0,
        base_slots=20,
        slots=0,
        paused=20,
        units=0,
    )
    events = [dict(kind="switch", gpu=1, s=0.0001), slot]
    assert pressure(t, events)[0][0]["slots"] == 0
    slot["units"] = 140
    with pytest.raises(ValueError, match="schedule mismatch"):
        pressure(t, events)


def test_statistics_resample_whole_matched_blocks_and_reject_missing_pairs(selection):
    plans = [
        job for job in paired("main", 7, selection) if job["plan"]["arm"] != "manual"
    ]
    rows = []
    for job in plans:
        t = Trial(**job["plan"])
        baseline = t.seed - 7100
        rows.append(
            dict(
                block=job["block"],
                **asdict(t),
                direction=t.trace[1],
                tps=baseline * (1 if t.arm == "static" else 1.1),
            )
        )
    r = compare(rows)
    assert r["n"] == 12
    assert r["gain"] == pytest.approx(0.1)
    assert r["interval"] == pytest.approx([0.1, 0.1])
    assert r["p"] == 2 / 4096
    assert meets_threshold(r, clean=True)
    assert not meets_threshold(r, clean=False)
    with pytest.raises(ValueError, match="missing arm"):
        compare(rows[:-1])
    rows[-1]["seed"] += 1
    with pytest.raises(ValueError, match="mismatched seed"):
        compare(rows)


def test_randomization_preserves_directions_and_manual_positions(selection):
    rows = []
    for position, job in enumerate(paired("main", 7, selection)):
        plan = job["plan"]
        rows.append(
            dict(
                position=position,
                block=job["block"],
                direction=plan["trace"][1],
                arm=plan["arm"],
                tps=110 if plan["arm"] == "adaptive" else 100,
            )
        )
    assert order_randomization(rows) == {"assignments": 64, "p": 2 / 64}
    # An identical run-order trend in every block cancels in the paired orders.
    for row in rows:
        row["tps"] = 100 + row["position"] % 3
    assert order_randomization(rows[::-1])["p"] == 1
    with pytest.raises(ValueError, match="incomplete block"):
        order_randomization(rows[:-1])
    for row in rows[:3]:
        row["direction"] = 1 - row["direction"]
    with pytest.raises(ValueError, match="unbalanced"):
        order_randomization(rows)


def test_sign_test_counts_only_non_ties():
    assert sign_p(0, 0) == 1
    assert sign_p(6, 6) == 1
    assert sign_p(10, 2) == sign_p(2, 10) == 0.03857421875


def test_portfolio_needs_repeat_evidence_and_respects_cooldown():
    from benchmarks.overheads.molink_pp.portfolio import Portfolio

    p = Portfolio({16: [180, 120], 12: [140, 156]})
    assert p.decide(0, 16, 120, True) == (16, "confirm")
    assert p.decide(5, 16, 151, True) == (16, "uncertain")
    assert p.decide(10, 16, 120, True) == (16, "confirm")
    assert p.decide(15, 16, 120, True) == (12, "switch")
    p.cooldown = 45
    assert p.decide(30, 12, 140, True) == (12, "cooldown")
    assert p.decide(45, 12, 140, False) == (12, "unsaturated")


def test_edge_balances_every_ordered_pair_and_withholds_timing(selection):
    from benchmarks.overheads.molink_pp.campaign import name

    jobs = paired("edge", 7, selection)
    assert len({name(j) for j in jobs}) == 16
    pairs: Counter[tuple[str, str]] = Counter()
    for _, block in itertools.groupby(jobs, key=lambda j: j["block"]):
        methods = [j["method"] for j in block]
        pairs.update(itertools.pairwise(methods))
    assert len(pairs) == 12 and set(pairs.values()) == {1}
    for job in jobs:
        assert job["plan"]["targets"] is None
        assert ("portfolio" in job) == (job["method"] == "portfolio")


def test_negative_controls_preserve_exposure_balance(selection):
    for name in ("steady", "rapid"):
        plans = [Trial(**j["plan"]) for j in paired(name, 7, selection)]
        assert len(plans) == 8
        for p in plans:
            assert p.duration == 300
            if name == "rapid":
                assert Counter(p.trace) == {None: 8, 0: 6, 1: 6}
                assert all(a != b for a, b in itertools.pairwise(p.trace))
            else:
                assert set(p.trace) == {None}
    with pytest.raises(ValueError, match="even split"):
        paired("even", 7, selection)


def test_exposure_checks_do_not_pool_away_unmatched_blocks_or_gpus():
    # Equal totals for the two policies conceal asymmetric delivery by block.
    phases: list[dict] = []
    for block, arm, delivered in [
        ("a", "static", 100),
        ("a", "adaptive", 60),
        ("b", "static", 60),
        ("b", "adaptive", 100),
    ]:
        phases.extend(
            dict(block=block, arm=arm, gpu=side, slots=n, scheduled=k)
            for side, n, k in [("base", 0, 0), ("0", delivered, 100), ("1", 100, 100)]
        )
    checks = exposure_balance(phases)
    assert checks["by_arm"]["adaptive"] == {"0": 0.8, "1": 1.0}
    assert checks["by_arm"]["static"] == checks["by_arm"]["adaptive"]
    assert checks["by_block"] == pytest.approx({"a": 0.2, "b": 0.2})
    assert checks["max_gap"] == pytest.approx(0.2)
    assert checks["max_side_gap"] == pytest.approx(0.4)
    assert exposure_balance([phases[0]])["max_gap"] is None


def test_sustained_uses_both_contention_rates_and_balances_exposure():
    choice = choose({12: [200, 140, 80], 16: [150, 120, 120], 20: [100, 70, 125]})
    assert choice["static"] == 12  # The usual mix includes background time.
    jobs = paired("sustained", 7, choice)
    assert len(jobs) == 12
    starts = []
    for _, group in itertools.groupby(jobs, key=lambda job: job["block"]):
        first, second = [Trial(**j["plan"]) for j in group]
        assert first.trace == second.trace
        assert first.trace in ([0, 1], [1, 0])
        assert first.period == second.period == 90
        assert first.seed == second.seed
        assert first.initial == second.initial == 16
        assert {first.arm, second.arm} == {"static", "adaptive"}
        assert first.targets is second.targets is None
        starts.append((first.trace[0], first.arm))
    assert Counter(starts) == {
        (0, "static"): 2,
        (0, "adaptive"): 1,
        (1, "static"): 1,
        (1, "adaptive"): 2,
    }


def test_sustained_freeze_keeps_the_old_grid_separate(tmp_path):
    from benchmarks.overheads.molink_pp.campaign import (
        FILES,
        digest,
        freeze,
        read,
        write,
    )

    profile = tmp_path / "profile"
    profile.mkdir()
    for f in FILES:
        write(profile / f, {})
    for subdir, cut in (("grid", 16), ("v1/grid", 12)):
        path = tmp_path / subdir
        path.mkdir(parents=True)
        write(path / "selection.json", choose({cut: [150, 120, 120]}))
    with pytest.raises(ValueError, match="calibration dose"):
        freeze(tmp_path, "sustained", 4, {})
    freeze(tmp_path, "sustained", 7, {})
    m = read(tmp_path / "sustained/manifest.json")
    assert m["selection"] == digest(tmp_path / "v1/grid/selection.json")
    assert m["pressure"]["extra_units"] == 7
    assert m["pressure"]["base_repeats"] == 4
    cuts = {job["plan"]["arm"]: job["plan"]["initial"] for job in m["jobs"]}
    assert cuts == {"static": 12, "adaptive": 16}
    freeze(tmp_path, "main", 4, {})
    main = read(tmp_path / "main/manifest.json")
    assert main["selection"] == digest(tmp_path / "grid/selection.json")
    assert main["pressure"]["extra_units"] == 4
    assert main["pressure"]["base_repeats"] == 11

    # Change the pressure and calibration only, retaining the short trace.
    for stage in ("sustained_v2", "alternating"):
        with pytest.raises(ValueError, match="calibration dose"):
            freeze(tmp_path, stage, 7, {})
    freeze(tmp_path, "sustained_v2", 4, {})
    short = read(tmp_path / "sustained_v2/manifest.json")
    assert short["selection"] == main["selection"]
    assert short["pressure"] == main["pressure"]
    assert len(short["jobs"]) == 12
    for x, y in zip(short["jobs"], m["jobs"], strict=True):
        assert x["block"].startswith("sustained_v2-")
        assert x["plan"] == dict(y["plan"], units=4, initial=16)


def test_alternating_selects_for_each_duty_cycle_and_balances_adjacent_pairs():
    # Equal weighting would select 16. Each trace favors its own 60/40 cut.
    choice = choose({12: [160, 150, 70], 16: [180, 112, 112], 20: [160, 70, 150]})
    jobs = paired("alternating", 4, choice)
    assert len(jobs) == 12
    pairs = []
    for i, (_, group) in enumerate(itertools.groupby(jobs, key=lambda j: j["block"])):
        a, b = [Trial(**job["plan"]) for job in group]
        assert {a.arm, b.arm} == {"static", "adaptive"}
        assert a.trace == b.trace and a.trace in ([0, 1, 0, 1, 0], [1, 0, 1, 0, 1])
        assert a.duration == b.duration == 1200
        assert a.seed == b.seed == 9901 + i
        assert a.units == b.units == 4
        assert a.targets is b.targets is None
        initial = {x.arm: x.initial for x in (a, b)}
        assert initial == {"static": (12, 20)[a.trace[0]], "adaptive": 16}
        pairs.append((a.trace[0], a.arm))
    for x, y in zip(pairs[::2], pairs[1::2], strict=True):
        assert x[0] != y[0] and x[1] != y[1]
    assert pairs.count((0, "static")) == 2
