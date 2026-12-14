# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from benchmarks.dynamic_pp.preemptible_vram import MIB, project_cuts, projected_blocks


def worker(stage, *, incoming=0, groups=8):
    return {
        "stage": stage,
        "capacity_memory": {
            "budget_bytes": 20_000 * MIB,
            "non_kv_bytes": 8_000 * MIB,
            "kv_physical_bytes": 2_000 * MIB,
            "allocator_reusable_bytes": 0,
            "device_free_bytes": 13_000 * MIB,
            "incoming_weights_bytes": incoming * MIB,
            "weight_bytes_per_layer": 450 * MIB,
            "intermediate_layer_groups": max(8, groups),
            "final_layer_groups": groups,
            "slab_bytes": 10 * MIB,
            "slots_per_slab": 128,
        },
    }


def test_budget_drop_is_seen_on_either_rank():
    workers = [worker(0), worker(1)]
    full, both = projected_blocks(workers, [0, 0], 4096, migrating=False)
    cap, first = projected_blocks(workers, [12_000 * MIB, 0], 4096, migrating=False)
    swapped, second = projected_blocks(
        workers, [0, 12_000 * MIB], 4096, migrating=False
    )
    assert (full, cap, swapped) == (4096, 2048, 2048)
    assert first == second[::-1] and first[0] < both[0] == first[1]


def test_reservation_and_incoming_weights_limit_migration_peak():
    workers = [worker(0, groups=6), worker(1, incoming=1000, groups=10)]
    final, _ = projected_blocks(workers, [12_000 * MIB, 0], 4096, migrating=False)
    peak, _ = projected_blocks(workers, [12_000 * MIB, 0], 4096, migrating=True)
    assert peak < final


def test_a_new_budget_favors_moving_layers_off_the_affected_rank():
    workers = [worker(0), worker(1)]
    a, _ = project_cuts(workers, 16, [12, 16, 20], [12_000 * MIB, 0], 4096)
    b, _ = project_cuts(workers, 16, [12, 16, 20], [0, 12_000 * MIB], 4096)
    assert a[12] > a[16] > a[20]
    assert b[20] > b[16] > b[12]


def test_recompute_shrink_only_requeues_enough_requests():
    from types import SimpleNamespace

    from vllm.distributed.pp_reconfigure.resize import plan_resize, preempt_for_resize

    # The zero block is reserved; one unused block cannot satisfy the
    # requested three-block shrink. Removing the cheaper request frees two.
    pool = SimpleNamespace(
        num_gpu_blocks=7,
        blocks=[
            SimpleNamespace(block_id=i, is_null=i == 0, ref_cnt=int(i < 6))
            for i in range(7)
        ],
    )
    by_req = {"expensive": [1, 2, 3], "cheap": [4, 5]}
    expensive = SimpleNamespace(request_id="expensive", num_computed_tokens=600)
    cheap = SimpleNamespace(request_id="cheap", num_computed_tokens=200)
    queue = []

    def requeue(request, _timestamp):
        queue.append(request.request_id)
        for block in by_req[request.request_id]:
            pool.blocks[block].ref_cnt -= 1

    scheduler = SimpleNamespace(
        running=[expensive, cheap],
        kv_cache_manager=SimpleNamespace(
            block_pool=pool, get_block_ids=lambda r: (by_req[r],)
        ),
        _preempt_request=requeue,
    )
    assert preempt_for_resize(scheduler, 4) == 1
    assert queue == ["cheap"]
    assert scheduler.running == [expensive]
    assert sorted(plan_resize(pool, 4)["remove"]) == [4, 5, 6]
    assert preempt_for_resize(scheduler, 4) == 0


def test_kv_can_expand_after_pressure_moves_to_the_other_rank():
    from benchmarks.dynamic_pp.preemptible_vram import post_handoff_block_ceiling

    workers = [worker(0), worker(1)]
    assert post_handoff_block_ceiling(workers, [12_000 * MIB, 1650 * MIB], 800) == 800
    assert post_handoff_block_ceiling(workers, [12_000 * MIB, 1824 * MIB], 800) == 1056
    assert post_handoff_block_ceiling(workers, [1744 * MIB, 12_000 * MIB], 800) == 928


def test_reclaim_policy_only_uses_past_notifications_and_paid_moves():
    from inspect import signature

    from benchmarks.dynamic_pp.reclaim_policy import ReclaimPolicy

    assert set(signature(ReclaimPolicy.choose).parameters) == {
        "self",
        "observed",
        "now",
        "deadline",
        "current",
        "rank",
        "mib",
        "projected",
        "ordered",
        "minimum",
        "saturated",
    }

    def evaluate(cost=3, elapsed=0, history=True, saturated=True, first=20):
        policy = ReclaimPolicy(
            {
                "rates": {"0:12288": {"16": 100, "14": 160, "12": 180}},
                "moves": {"0:12288:16:14": {"cost_s": cost, "tail_s": cost}}
                if cost
                else {},
            }
        )

        def observe(t, rank, mib, age):
            return policy.choose(
                observed=t,
                now=t + age,
                deadline=t + 15,
                current=16,
                rank=rank,
                mib=mib,
                projected={12: 4096, 14: 3000, 16: 1500},
                ordered=[12, 14, 16],
                minimum=257,
                saturated=saturated,
            )

        if history:
            observe(0, 1, 12288, 0)
            observe(first, -1, 0, 0)
        return observe(50, 0, 12288, elapsed)

    assert evaluate(history=False).target == 16
    assert evaluate(saturated=False).target == 16
    assert evaluate(cost=None).target == 16
    assert evaluate(first=4).reason == "switch_wont_pay_back"
    decision = evaluate(elapsed=2)
    assert (decision.target, decision.remaining_s, decision.gain_tokens) == (
        14,
        18,
        600,
    )
    assert evaluate(elapsed=12).target == 16


def test_reclaim_mandatory_migration_and_no_viable_candidate():
    import pytest

    from benchmarks.dynamic_pp.reclaim_policy import ReclaimPolicy

    def choose(current, other, deadline, priced=True):
        cost = {"1:12288:16:18": dict(cost_s=6, tail_s=4)} if priced else {}
        return ReclaimPolicy({"rates": {}, "moves": cost}).choose(
            observed=2,
            now=3,
            deadline=deadline,
            current=16,
            rank=1,
            mib=12288,
            projected={16: current, 18: other},
            ordered=[18, 16],
            minimum=257,
            saturated=False,
        )

    assert choose(257, 400, 17).target == 16
    move = choose(256, 257, 17)
    assert move.required and move.target == 18 and move.reason == "required"
    with pytest.raises(RuntimeError, match="KV floor"):
        choose(256, 256, 17)
    with pytest.raises(RuntimeError, match="deadline"):
        choose(256, 257, 8)
    with pytest.raises(RuntimeError, match="no measured"):
        choose(256, 257, 17, priced=False)


def test_reclaim_rechecks_shared_deadline_and_peak_after_compaction():
    import asyncio

    from benchmarks.dynamic_pp.preemptible_vram import prepare_move
    from benchmarks.dynamic_pp.reclaim_policy import ReclaimDecision

    async def simulate(elapsed, capacity=300):
        clock = [0]
        row = {}

        async def probe(*args, **kwargs):
            return dict(num_blocks=500, feasible=True, capacity=capacity)

        async def resize(limit, record):
            assert limit == 300
            clock[0] += elapsed
            return elapsed * 1000

        decision = ReclaimDecision(18, "1:12288", "migrate", cost_s=7, tail_s=4)
        ready = await prepare_move(
            probe, resize, row, 18, {18: 320}, 257, 15, decision, clock=lambda: clock[0]
        )
        return ready, row

    assert asyncio.run(simulate(3))[0]
    ready, row = asyncio.run(simulate(11))
    assert not ready and row["decision_veto"] == "deadline_before_commit"
    ready, row = asyncio.run(simulate(3, 250))
    assert not ready and row["decision_veto"] == "live_capacity"


def test_rate_profile_skips_transitions_and_unsaturated_intervals():
    from benchmarks.dynamic_pp.reclaim_calibration import rates_by_state

    rows = [dict(rank=1, requested_bytes=[0, 12 << 30], seconds=0, effective_ms=1000)]
    telemetry = [
        {
            "seconds": i,
            "server": {
                "vllm:generation_tokens_total": n,
                "vllm:num_requests_waiting": int(i < 3),
            },
        }
        for i, n in enumerate((0, 90, 100, 200))
    ]
    assert rates_by_state(rows, telemetry) == {"1:12288": 10}
