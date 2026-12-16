# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic treatment assignment and split-sample cut selection."""

import itertools
import random
import statistics
from dataclasses import asdict

from .capacity import CUTS
from .trial import Trial

STATES = (None, 0, 1)
ARMS = ("static", "manual", "adaptive")
WEIGHTS = (0.4, 0.3, 0.3)
TRIM = 15


def entry(block, trial):
    return dict(block=block, plan=asdict(trial))


def grid(capacity, units):
    """Use complementary phase orders and the same seed at every cut per pass."""
    cuts = [cut for cut in CUTS if capacity[str(cut)]["eligible"]]
    rng = random.Random(20110608)
    orders = list(itertools.permutations(STATES))[:3]
    rng.shuffle(orders)
    order_at = {cut: orders[i % len(orders)] for i, cut in enumerate(cuts)}
    jobs = []
    for k, seed in enumerate([6101, 6102]):
        rng.shuffle(cuts)
        for cut in cuts:
            trace = list(order_at[cut][:: 1 if k == 0 else -1])
            trial = Trial("static", seed, trace, units, period=60, initial=cut)
            jobs.append(entry(f"g{k + 1}-{cut:02}", trial))
    return jobs


def choose(rates):
    """Select with a common feasible set and deterministic tie breaking."""
    if not rates:
        raise ValueError("no eligible boundaries")
    if any(len(x) != 3 for x in rates.values()):
        raise ValueError("expected idle and both contention rates")

    def best(scores):
        return min(scores, key=lambda k: (-scores[k], abs(k - 16), k))

    weighted = {
        cut: sum(w * v for w, v in zip(WEIGHTS, vs)) for cut, vs in rates.items()
    }
    static = best(weighted)
    targets = [best({c: v[i] for c, v in rates.items()}) for i in range(3)]
    estimate = sum(w * rates[c][i] for i, (c, w) in enumerate(zip(targets, WEIGHTS)))
    return dict(
        rates=rates,
        weighted=weighted,
        static=static,
        targets=targets,
        estimate=estimate,
    )


def select(calibration):
    """Aggregate steady periods by cut and state without using any test samples."""
    data = {}
    for plan, tokens in calibration:
        if (
            plan.period <= TRIM
            or len(tokens) != plan.duration
            or set(plan.trace) != set(STATES)
            or len(plan.trace) != 3
        ):
            raise ValueError("invalid grid trial")
        rates = []
        for state in STATES:
            i = plan.trace.index(state)
            start = i * plan.period
            rates.append(statistics.mean(tokens[start + TRIM : start + plan.period]))
        values = data.setdefault(plan.initial, {})
        if plan.seed in values:
            raise ValueError("duplicate calibration trial")
        values[plan.seed] = rates
    if any(set(x) != {6101, 6102} for x in data.values()):
        raise ValueError("incomplete grid")
    return choose(
        {c: [statistics.mean(x) for x in zip(*d.values())] for c, d in data.items()}
    )


def paired(which, units, selection):
    """Block randomization. Only Manual gets the list of desired cuts."""
    static, targets = selection["static"], selection["targets"]
    arms = list(itertools.permutations(ARMS))
    if which == "main":
        orders = list(itertools.product((0, 1), arms))
        period, seed, rate = 240, 7200, None
    elif which == "open":
        orders = [(int(i in (1, 2, 5)), perm) for i, perm in enumerate(arms)]
        period, seed = 60, 8300
        rates = selection["rates"]
        busy = rates.get(str(static), rates.get(static))[1:]
        rate = 0.90 * min(busy) / 144
    else:
        raise ValueError("unknown paired experiment")

    random.Random(51898 + seed).shuffle(orders)
    jobs = []
    for index, (gpu, order) in enumerate(orders, 1):
        trace = [None, gpu, 1 - gpu, gpu, None]
        for arm in order:
            plan = Trial(
                arm,
                seed + index,
                trace,
                units,
                period=period,
                rate=rate,
                initial=static if arm == "static" else 16,
                targets=[targets[STATES.index(s)] for s in trace]
                if arm == "manual"
                else None,
            )
            jobs.append(entry(f"{which}-{index:02}", plan))
    return jobs
