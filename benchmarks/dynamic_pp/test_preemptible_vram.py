# SPDX-License-Identifier: Apache-2.0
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
