# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired inference. A whole block, never a request or phase, is one replicate."""

from collections import defaultdict
from itertools import product
from math import comb, fsum, isfinite, log

import numpy as np


def sign_p(wins, losses):
    """Two-sided exact sign test conditional on the number of non-ties."""
    if wins < 0 or losses < 0:
        raise ValueError("negative count")
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n)


def compare(rows, treatment="adaptive", reference="static", seed=8071):
    """Compare output rates, keeping the two directions balanced in resampling."""
    pairs: dict[str, dict] = defaultdict(dict)
    for row in rows:
        if row["arm"] not in (reference, treatment):
            continue
        block = pairs[row["block"]]
        if row["arm"] in block:
            raise ValueError("duplicate treatment")
        if not isfinite(row["tps"]) or row["tps"] <= 0:
            raise ValueError("log ratios require positive, finite throughput")
        block[row["arm"]] = row
    if len(pairs) < 2:
        raise ValueError("need multiple blocks")
    groups: dict[str, list] = defaultdict(list)
    ratios, differences = [], []
    for key in sorted(pairs):
        pair = pairs[key]
        if set(pair) != {reference, treatment}:
            raise ValueError(f"missing arm in {key}")
        a, b = pair[treatment], pair[reference]
        for field in ("seed", "trace", "period", "rate", "units", "direction"):
            if a[field] != b[field]:
                raise ValueError(f"mismatched {field} for {key}")
        groups[a["direction"]].append(len(ratios))
        ratios.append(a["tps"] / b["tps"])
        differences.append(a["tps"] - b["tps"])

    rng = np.random.default_rng(seed)
    draws = np.concatenate(
        [rng.choice(ids, (20_000, len(ids))) for ids in groups.values()], axis=1
    )
    logs = np.log(ratios)
    bootstrap = np.expm1(logs[draws].mean(axis=1))
    wins, losses = int((logs > 0).sum()), int((logs < 0).sum())
    loo = np.expm1((logs.sum() - logs) / (len(logs) - 1))
    return dict(
        treatment=treatment,
        reference=reference,
        n=len(logs),
        gain=float(np.expm1(logs.mean())),
        interval=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        wins=wins,
        losses=losses,
        ties=len(logs) - wins - losses,
        p=sign_p(wins, losses),
        absolute_gain=float(np.mean(differences)),
        leave_one_out=[float(loo.min()), float(loo.max())],
        by_direction={
            str(d): float(np.expm1(logs[idx].mean())) for d, idx in groups.items()
        },
        block_gains=dict(zip(sorted(pairs), (np.asarray(ratios) - 1).tolist())),
        bootstrap_seed=seed,
    )


def order_randomization(rows):
    """Exact main-study test conditional on direction and Manual's position."""
    blocks: dict[str, list] = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["position"]):
        blocks[row["block"]].append(row)

    groups: dict[tuple[int, int], dict[bool, float]] = defaultdict(dict)
    for block in blocks.values():
        arms = [r["arm"] for r in block]
        if sorted(arms) != ["adaptive", "manual", "static"]:
            raise ValueError("incomplete block")
        directions = {r["direction"] for r in block}
        if len(directions) != 1:
            raise ValueError("inconsistent direction")
        group = groups[directions.pop(), arms.index("manual")]
        first = arms.index("adaptive") < arms.index("static")
        if first in group:
            raise ValueError("unbalanced order")
        rates = {r["arm"]: r["tps"] for r in block}
        group[first] = log(rates["adaptive"]) - log(rates["static"])

    if set(groups) != set(product((0, 1), range(3))) or any(
        len(g) != 2 for g in groups.values()
    ):
        raise ValueError("unbalanced assignment")
    # Each group contains opposite A/S orders. Flipping both together
    # preserves the six distinct permutations per direction.
    sums = [fsum(g.values()) for g in groups.values()]
    observed = abs(fsum(sums))
    tail = sum(
        abs(fsum(x * s for x, s in zip(sums, signs))) >= observed
        for signs in product((-1, 1), repeat=len(sums))
    )
    n = 2 ** len(sums)
    return {"assignments": n, "p": tail / n}


def meets_threshold(summary, clean):
    return (
        clean
        and summary["n"] == 12
        and summary["interval"][0] > 0
        and summary["p"] < 0.05
        and summary["gain"] >= 0.05
    )
