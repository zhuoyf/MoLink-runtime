# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent cut calibration and counterbalanced PP comparisons."""

import itertools
import random
from collections import defaultdict
from dataclasses import dataclass
from math import comb
from statistics import mean

import numpy as np

STATES = (None, 0, 1)
METHODS = ("static", "manual", "adaptive")
SEEDS = {
    "main": 7200,
    "open": 8300,
    "steady": 9400,
    "rapid": 9500,
    "even": 9600,
    "edge": 9700,
    "sustained": 9800,
    "alternating": 9900,
    "endurance": 10200,
}


@dataclass
class Trial:
    seed: int
    method: str
    trace: list[int | None]
    period: int
    cut: int = 16
    targets: list[int] | None = None
    rate: float | None = None

    @property
    def duration(self):
        return self.period * len(self.trace)


def grid(cuts):
    """Visit each feasible cut twice, reversing the three states on pass two."""
    rng = random.Random(20110608)
    orders = list(itertools.permutations(STATES))[:3]
    rng.shuffle(orders)
    traces = {cut: list(orders[i % 3]) for i, cut in enumerate(cuts)}
    for seed in (6101, 6102):
        rng.shuffle(cuts)
        for cut in cuts:
            trace = traces[cut]
            yield Trial(seed, "static", trace if seed == 6101 else trace[::-1], 60, cut)


def calibrate(rows):
    """Average the final 45 seconds of each state across the two passes."""
    samples = {}
    for row in rows:
        plan = row["plan"]
        values = samples.setdefault(plan["cut"], [[], [], []])
        for i, gpu in enumerate(plan["trace"]):
            end = (i + 1) * plan["period"]
            values[STATES.index(gpu)].append(mean(row["tokens"][end - 45 : end]))
    return {cut: list(map(mean, values)) for cut, values in samples.items()}


def best(rates, weights):
    def score(cut):
        return sum(w * x for w, x in zip(weights, rates[cut]))

    return min(rates, key=lambda c: (-score(c), abs(c - 16), c))


def blocks(stage):
    seed = SEEDS[stage]
    rng = random.Random(seed)
    if stage in ("main", "open"):
        orders = list(itertools.permutations(METHODS))
        if stage == "main":
            pairs = list(itertools.product((0, 1), orders))
        else:
            pairs = [(int(i in (1, 2, 5)), order) for i, order in enumerate(orders)]
        random.Random(seed + 51898).shuffle(pairs)
        for a, methods in pairs:
            yield methods, [None, a, 1 - a, a, None], 240 if stage == "main" else 60
    elif stage == "edge":
        # Each method follows every other method once.
        arms = ("static", "adaptive", "compute-only", "portfolio")
        rows = list(enumerate((0, 1, 1, 0)))
        rng.shuffle(rows)
        for row, gpu in rows:
            yield [arms[(i + row) % 4] for i in (0, 1, 3, 2)], [None, gpu, None], 180
    elif stage == "endurance":
        yield ["adaptive"], [None, 0, 1, None, 0, 1, None, 1, 0, None], 240
    elif stage in ("sustained", "alternating"):
        first = ("static", "adaptive")
        second = first[::-1]
        if stage == "alternating":
            groups = [
                [(0, order), (1, order[::-1])] for order in (first, first, second)
            ]
            rng.shuffle(groups)
            for group in groups:
                rng.shuffle(group)
            for a, methods in itertools.chain.from_iterable(groups):
                yield methods, [a, 1 - a, a, 1 - a, a], 240
        else:
            pairs = [(0, first)] * 2 + [(0, second)] + [(1, second)] * 2 + [(1, first)]
            rng.shuffle(pairs)
            for a, methods in pairs:
                yield methods, [a, 1 - a], 90
    else:
        other = "even" if stage == "even" else "adaptive"
        pairs = list(itertools.product((0, 1), [(other, "static"), ("static", other)]))
        rng.shuffle(pairs)
        for a, methods in pairs:
            b = 1 - a
            if stage == "rapid":
                trace = [None, a, b, None, a, None, b, None, a, b]
                yield methods, trace + [None, b, a, None, b, None, a, b, a, None], 15
            elif stage == "steady":
                yield methods, [None] * 5, 60
            else:
                yield methods, [None, a, b, a, None], 60


def comparisons(stage, rates, limit=None):
    fixed = 16 if stage == "endurance" else best(rates, (0.4, 0.3, 0.3))
    if stage == "even" and fixed == 16:
        return
    for seed, (methods, trace, period) in enumerate(
        itertools.islice(blocks(stage), limit), SEEDS[stage] + 1
    ):
        if stage in ("edge", "sustained", "alternating"):
            fixed = best(rates, [trace.count(g) for g in STATES])
        for method in methods:
            trial = Trial(seed, method, trace, period)
            if method == "static":
                trial.cut = fixed
            if method == "manual":
                trial.targets = [best(rates, [s == g for s in STATES]) for g in trace]
            if stage == "open":
                # Expected output length of the request mix is 144 tokens.
                trial.rate = 0.9 * min(rates[fixed][1:]) / 144
            yield trial


def summarize(rows):
    """Pair by seed and resample whole blocks within each contention direction."""
    pairs = defaultdict(dict)
    for row in rows:
        plan = row["plan"]
        pairs[plan["seed"]][plan["method"]] = row
    report = {}
    for method in sorted(set(next(iter(pairs.values()))) - {"static"}):
        ratios = []
        groups = defaultdict(list)
        for pair in pairs.values():
            trace = pair[method]["plan"]["trace"]
            first = next((gpu for gpu in trace if gpu is not None), None)
            groups[first].append(len(ratios))
            ratios.append(pair[method]["tps"] / pair["static"]["tps"])
        logs = np.log(ratios)
        wins, losses = int((logs > 0).sum()), int((logs < 0).sum())
        stats = dict(
            blocks=len(ratios),
            gain=float(np.expm1(logs.mean())),
            wins=wins,
            losses=losses,
        )
        if all(len(ids) > 1 for ids in groups.values()):
            rng = np.random.default_rng(8071)
            draws = np.concatenate(
                [rng.choice(ids, (20_000, len(ids))) for ids in groups.values()], axis=1
            )
            gains = np.expm1(logs[draws].mean(axis=1))
            stats["ci95"] = np.quantile(gains, [0.025, 0.975]).tolist()
            n = wins + losses
            tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
            stats["sign_p"] = min(1.0, 2 * tail / 2**n)
        report[f"{method}_vs_static"] = stats
    return report
