# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from benchmarks.dynamic_pp.select_static import CUTS, SEEDS, select


def sweep():
    for seed in SEEDS:
        for cut in CUTS:
            cfg = dict(
                seed=seed,
                initial_boundary=cut,
                seconds=600,
                strategy="fixed",
                trace_sha256=str(seed),
                commit="A",
                cli=dict(
                    resize_grace=2,
                    recompute_shrink=True,
                    stop_at_cutoff=False,
                    drain_seconds=600,
                    concurrency=20,
                    input_length=2048,
                ),
            )
            result = dict(
                status="ok",
                metrics=dict(
                    leases=dict(valid=True, physical_delivery_s=1),
                    summary=dict(
                        output_tokens_per_s=100 - abs(cut - 14), slo_goodput_per_s=1
                    ),
                ),
            )
            yield cfg, result


def test_choose_static():
    rows = list(sweep())
    assert select(rows)["selected"] == "14/18"
    for bad in (rows[1:], rows + rows[:1]):
        with pytest.raises(ValueError):
            select(bad)
    for k, v in (("seed", 51001), ("commit", "B"), ("trace_sha256", "wrong")):
        bad = [({**rows[0][0], k: v}, rows[0][1]), *rows[1:]]
        with pytest.raises(ValueError):
            select(bad)


def test_select_rejects_screen_and_unresolved_failure():
    rows = list(sweep())
    rows[0][0]["seconds"] = 64
    with pytest.raises(ValueError):
        select(rows)
    rows[0][0]["seconds"] = 600
    rows[0][1]["status"] = "interrupted"
    with pytest.raises(ValueError):
        select(rows)
    rows[0][1]["status"] = "invalid"
    result = select(rows)
    assert 2 in result["excluded"] and 2 not in result["scores"]


def test_do_not_mix_drain_policies():
    rows = list(sweep())
    rows[0][0]["cli"]["drain_seconds"] = 300
    with pytest.raises(ValueError, match="mixed versions"):
        select(rows)
