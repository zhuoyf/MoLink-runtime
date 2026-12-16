# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from vllm.distributed.pp_reconfigure.adaptive.model import (
    BucketLoad,
    NodeState,
    PerformanceModel,
    RuntimeState,
    workload_bucket,
)
from vllm.distributed.pp_reconfigure.adaptive.optimizer import (
    OptimizerConfig,
    PartitionOptimizer,
)
from vllm.distributed.pp_reconfigure.adaptive.runtime import (
    AdaptiveScheduler,
    SchedulerWindow,
)
from vllm.distributed.pp_reconfigure.control import ReconfigurationController
from vllm.distributed.pp_reconfigure.errors import ReconfigurationValidationError
from vllm.distributed.pp_reconfigure.profile import calibration_plan


@pytest.fixture
def state():
    return RuntimeState(
        timestamp=100,
        version=1,
        boundary=16,
        total_layers=32,
        nodes=[
            NodeState(stage, 16, 12 << 30, 5 << 30, 200 << 20, 256 << 10, 32, 28)
            for stage in (0, 1)
        ],
        load=[BucketLoad(20, 4, 96, 0, 4, 80, pipeline_fraction=1)],
        window_seconds=10,
        prefill_tokens=160,
        decode_tokens=80,
        output_tokens=80,
        completed_output_tokens=100,
        batch=4,
        context=96,
        peak_used_blocks=30,
        mean_used_blocks=24,
        growth_blocks_per_second=1,
        preemptions=4,
        waiting=8,
        mean_waiting=8,
        running=4,
        paused=False,
        activation_bytes_per_token=16384,
        block_size=16,
        network_bandwidth=10 << 30,
        network_latency=50e-6,
        migration_bandwidth=1 << 30,
        observed_throughput=100,
        observed_seconds=5,
        saturated=True,
        max_batch=16,
        max_batch_tokens=512,
    )


def test_window_preserves_mixed_shapes_and_lifetime_outputs(monkeypatch):
    seconds = iter((10.1, 10.4, 10.6, 11.2))
    monkeypatch.setattr(
        "vllm.distributed.pp_reconfigure.adaptive.runtime.time",
        SimpleNamespace(monotonic=lambda: next(seconds)),
    )
    window = SchedulerWindow(2)
    window.record((64, 4, 384, 10.2, 8), 4, 4, 0)
    window.record((4, 64, 6144, 10.3, 16), 64, 64, 1)
    bins = window.snapshot(11.0)
    assert {
        (row.batch, row.context, row.prefill, row.decode)
        for row in AdaptiveScheduler.bucket_load(bins)
    } == {(4, 96, 64, 4), (64, 96, 4, 64)}
    bins[0]["buckets"].clear()
    assert len(window.snapshot(11.0)[0]["buckets"]) == 2
    assert window.snapshot(13) == []
    window.reset()
    window.record((0, 4, 384, 11.0, 8), 4, 4, 0)
    window.record((0, 4, 384, 11.3, 8), 4, 4, 0, gated=True)
    assert window.total_outputs == 76
    assert window.snapshot(12.2) == []


def test_mixed_samples_with_equal_total_tokens_have_distinct_keys():
    assert workload_bucket(4, 96, 12, 4) != workload_bucket(4, 96, 4, 12)


def test_bucket_clock_correction_and_expired_online_fallback(state):
    model = PerformanceModel(alpha=1, max_age=10)
    model.conditions["profile_clocks"] = [[1500, 800], [1500, 800]]
    for node in state.nodes:
        node.memory_clock_mhz = 400
    shape = state.load[0].key
    for stage in (0, 1):
        model.observe_compute(stage, 16, shape, 5, 0)
    model.freeze_compute_baseline()
    assert model.stage_times(state, 16, state.load[0]) == (10, 10)

    model.observe_compute(0, 16, shape, 14, 98, clocks=(1500, 400))
    assert model.stage_times(state, 16, state.load[0]) == (14, 10)
    assert model.stage_times(state, 18, state.load[0])[0] == pytest.approx(15.75)
    assert model.stage_times(replace(state, timestamp=110), 16, state.load[0]) == (
        10,
        10,
    )


def test_throughput_weights_time_and_learns_only_saturated_output(state):
    model = PerformanceModel(alpha=1)
    state.load = [BucketLoad(8, 1, 64, 0, 1, 8), BucketLoad(2, 8, 64, 0, 8, 16)]
    for stage in (0, 1):
        for load, ms in zip(state.load, (4, 12)):
            model.observe_compute(stage, 16, load.key, ms, 0)
    model.freeze_compute_baseline()
    for load in state.load:
        load.serial_ms = state.communication_ms(load) + (8 if load.batch == 1 else 24)
    rate, compute_rate, _ = model.throughput(state, 16)
    total_ms = sum(load.steps * load.serial_ms for load in state.load)
    assert rate == pytest.approx(24000 / total_ms)
    assert compute_rate == pytest.approx(24000 / 56)
    model.calibrate_pipeline(state, state.load, 2, rate, False, state.timestamp)
    assert model.predict("output_scale/global") is None
    model.calibrate_pipeline(state, state.load, 2, rate, True, state.timestamp)
    assert model.throughput(state, 16)[0] == pytest.approx(rate / 2)


def test_expand_kv_admits_wider_batches_and_reduces_replay(state):
    model = PerformanceModel()
    for stage in (0, 1):
        for batch, ms in ((4, 8), (8, 10), (12, 12)):
            shape = workload_bucket(batch, 96, 0, batch)
            model.observe_compute(stage, 16, shape, ms, 0)
        model.observe_compute(stage, 16, workload_bucket(1, 96, 96, 0), 8, 0)
    model.freeze_compute_baseline()
    optimizer = PartitionOptimizer()
    low, low_batch, low_preempt = optimizer.kv_throughput(state, model, 16, 32, 72)
    high, high_batch, high_preempt = optimizer.kv_throughput(state, model, 16, 96, 72)
    assert low_batch < high_batch
    assert low_preempt > high_preempt
    assert low[0] < high[0]


def test_migration_cost_uses_actual_bytes_and_overlapping_work(state):
    model = PerformanceModel(alpha=1)
    optimizer = PartitionOptimizer()
    used = 28
    history_bytes = 2 * state.nodes[1].transfer_bytes_per_block * used
    key = optimizer.migration_key(16, 18, history_bytes)
    for name, value in (
        ("weight", 0.2),
        ("setup", 0.01),
        ("commit", 0.03),
        ("cleanup", 0.01),
    ):
        model.update(key + "/" + name, value, state.timestamp)
    cost = optimizer.migration_cost(state, model, 18, used)
    phases = cost["migration_components_seconds"]
    assert cost["kv_transfer_bytes"] == history_bytes
    assert cost["kv_patch_bytes"] > 0
    assert cost["migration_total"] == pytest.approx(
        0.05 + max(phases["weight"], phases["history"]) + phases["patch"]
    )
    state.growth_blocks_per_second = 10_000
    assert not optimizer.migration_cost(state, model, 18, used)["migration_converges"]


def test_gate_cost_scores_only_future_tokens(state, monkeypatch):
    optimizer = PartitionOptimizer(OptimizerConfig(horizon=20, min_gain=0))
    state.total_layers, state.boundary = 6, 2

    def evaluate(_state, _model, boundary, _now):
        moving = boundary == 4
        return {
            "boundary": boundary,
            "valid": True,
            "throughput": 200 if moving else 100,
            "predicted_capacity_throughput": 200 if moving else 100,
            "migration_total": 2 if moving else 0,
            "migration_pause": 1 if moving else 0,
            "interference": 0.5,
            "gate_seconds": 3 if moving else 0,
            "gate_output_fraction": 0.5,
            "security_seconds": 0,
        }

    monkeypatch.setattr(optimizer, "evaluate", evaluate)
    result = optimizer.decide(state, PerformanceModel(), state.timestamp)
    moving = result["candidates"][1]
    assert result["target"] == 4
    assert moving["gate_loss_tokens"] == 150
    assert moving["output_during_migration"] == 50
    assert moving["net_output_tokens"] == 1200
    assert moving["payback_seconds"] == 8


def test_rejected_migration_resumes_workload_sampling(tmp_path):
    observations = []

    async def utility(name, *args):
        if name == "molink_migration_observation":
            observations.append(args[0])
            return {}
        assert name == "molink_migrate" and args[0] == "describe"
        raise ReconfigurationValidationError("invalid boundary")

    engine = SimpleNamespace(
        engine_core=SimpleNamespace(call_utility_async=utility),
        is_paused=AsyncMock(return_value=False),
    )
    control = ReconfigurationController(engine, tmp_path)
    with pytest.raises(ReconfigurationValidationError, match="invalid boundary"):
        asyncio.run(control.reconfigure(0, mode="async"))
    assert observations == [True, False]


def test_resource_reports_filter_snapshots_from_previous_layout(tmp_path):
    for stage, started, capacity in ((0, 9, 20), (1, 11, 24)):
        (tmp_path / f"{stage}.json").write_text(
            json.dumps(
                {
                    "sample_started": started,
                    "num_blocks": capacity,
                    "layer_range": [16 * stage, 16 * (stage + 1)],
                    "kv_capacity_bytes": 100,
                    "torch_allocated_bytes": 120,
                    "torch_reserved_bytes": 140,
                    "total_memory_bytes": 200,
                }
            )
        )

    async def utility(name):
        assert name == "molink_resource_state"
        return {
            "snapshot_dir": str(tmp_path),
            "layout_since": 10,
            "boundary": 16,
            "scheduler_kv_used_blocks": 2,
            "scheduler_num_blocks": 24,
        }

    control = ReconfigurationController(
        SimpleNamespace(engine_core=SimpleNamespace(call_utility_async=utility)),
        tmp_path,
    )
    report = asyncio.run(control.resource_state())
    assert [row["stage"] for row in report["workers"]] == [1]


def test_profile_schema_and_plan_keep_old_profiles_out(tmp_path):
    before = tmp_path / "profile.json"
    before.write_text('{"schema":1}')
    with pytest.raises(ValueError, match="schema"):
        PerformanceModel.load(before)
    caps = {"max_model_len": 2048, "max_num_seqs": 16}
    plan = calibration_plan({}, caps, 32, 2, 16)
    assert plan["boundaries"] == [16, 12, 20]
    assert {w["phase"] for w in plan["workloads"]} == {"prefill", "mixed", "decode"}
    with pytest.raises(ValueError, match="stack-aligned"):
        calibration_plan({"boundaries": [17]}, caps, 32, 2, 16)


def test_each_worker_sample_and_closed_bin_are_learned_once(monkeypatch):
    monkeypatch.setattr(
        "vllm.distributed.pp_reconfigure.adaptive.runtime.time",
        SimpleNamespace(monotonic=lambda: 100.5, time=lambda: 500),
    )
    shape = workload_bucket(4, 96, 0, 4)
    workers = [
        {
            "metrics": {
                "stage": stage,
                "pid": stage + 1,
                "sample_time": 499,
                "sample_started": 99,
                "layer_range": [16 * stage, 16 * (stage + 1)],
                "num_blocks": 32,
                "block_size": 16,
                "memory_budget_bytes": 10000,
                "weight_bytes_per_layer": 100,
                "torch_allocated_bytes": 9000,
                "kv_capacity_bytes": 8192,
                "kv_payload_bytes_per_layer_block": 16,
                "workload_samples": [
                    {
                        "sequence": i,
                        "dispatched": dispatch,
                        "timestamp": timestamp,
                        "layers": 16,
                        "bucket": shape,
                        "gpu_ms": ms,
                    }
                    for i, (dispatch, timestamp, ms) in enumerate(
                        ((95, 496, 120), (97, 400, 200), (98, 499, 8))
                    )
                ],
            }
        }
        for stage in (0, 1)
    ]
    report = {
        "workers": workers,
        "layout_epoch": 2,
        "layout_since": 95.5,
        "configuration_version": 1,
        "migration_active": False,
        "gate_active": False,
        "scheduler_paused": False,
        "boundary": 16,
        "scheduler_kv_used_blocks": 24,
        "scheduler_num_blocks": 32,
        "waiting_requests": 1,
        "running_requests": 4,
        "window_seconds": 5,
        "snapshot_time": 100.5,
        "profile_environment": {"max_num_seqs": 8, "max_num_batched_tokens": 128},
        "workload_bins": [
            {
                "second": 98,
                "buckets": {shape: [4, 0, 16, 16, 1536, 16, 80, 80, 0, 0, 0]},
            },
            {"second": 100, "buckets": {shape: [1, 0, 4, 4, 384, 4, 20, 20, 0, 0, 0]}},
        ],
    }
    scheduler = AdaptiveScheduler(None, None, None)
    assert scheduler.ingest(report, 1).output_tokens == 16
    report["configuration_version"] = 2
    assert scheduler.ingest(report, 2).output_tokens == 16
    for stage in (0, 1):
        timing = scheduler.model.estimates[
            scheduler.model.compute_key(stage, 16, shape)
        ]
        assert (timing.count, timing.value) == (1, 8)
    assert scheduler.model.estimates[f"pipeline/16/{shape}/overhead_ms"].count == 1
    assert scheduler.model.rejected == 0
    report["layout_since"] = 100
    with pytest.raises(ValueError, match="post-layout"):
        scheduler.ingest(report, 2)


def test_oracle_replay_still_uses_the_plan_without_a_profile(tmp_path, monkeypatch):
    async def core_state():
        return {"boundary": 16}

    control = SimpleNamespace(lock=asyncio.Lock(), version=0, state=core_state)
    scheduler = AdaptiveScheduler(
        control,
        None,
        tmp_path,
        OptimizerConfig(mode="oracle-replay"),
        replay=[(0, 18)],
        monitor=False,
    )

    async def migrate(state, decision, *, replay=False):
        assert state is None and replay
        assert decision["target"] == 18 and decision["version"] == 0

    monkeypatch.setattr(scheduler, "_migrate", migrate)
    asyncio.run(scheduler.tick())
    assert scheduler.status()["replay_remaining"] == 0
    assert scheduler.latest["reason"] == "oracle_replay"


@pytest.mark.parametrize("scale", [0, 1])
def test_kv_throughput_skips_unused_batch_projection(state, scale, monkeypatch):
    optimizer = PartitionOptimizer()
    calls = []

    def throughput(state, boundary, *, loads=None):
        calls.append(loads)
        return (100, 100, 0.01)

    state = replace(state, saturated=False, preemptions=0)
    monkeypatch.setattr(
        "vllm.distributed.pp_reconfigure.adaptive.optimizer.BucketLoad",
        lambda *a, **kw: pytest.fail("unused projection"),
    )
    optimizer.kv_throughput(
        state, SimpleNamespace(throughput=throughput), 16, 100 if scale else 1, 30
    )
    assert calls == ([None] if scale else [])


@pytest.mark.asyncio
async def test_api_stops_sampling_before_engine_shutdown(monkeypatch):
    """A utility RPC started after engine shutdown cannot get its reply."""
    import signal

    from fastapi import FastAPI

    from vllm.entrypoints.launchers import launcher

    events = []
    handlers: dict = {}
    app = FastAPI()
    app.state.engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(shutdown_timeout=40),
        shutdown=lambda timeout: events.append("engine"),
    )
    app.state.molink_adaptive = SimpleNamespace(
        stop=AsyncMock(side_effect=lambda: events.append("scheduler"))
    )

    async def serve(*args, **kwargs):
        handlers[signal.SIGTERM]()
        await asyncio.Future()

    monkeypatch.setattr(
        asyncio.get_running_loop(), "add_signal_handler", handlers.__setitem__
    )
    monkeypatch.setattr(launcher.NoSignalServer, "serve", serve)
    monkeypatch.setattr(launcher.NoSignalServer, "shutdown", AsyncMock())
    monkeypatch.setattr(launcher, "find_process_using_port", lambda port: None)
    shutdown = await asyncio.wait_for(launcher.serve_http(app, sock=None, port=0), 5)
    await shutdown
    assert events == ["scheduler", "engine"]


@pytest.mark.asyncio
async def test_stop_drains_a_tick_without_waiting_for_next_interval(tmp_path):
    scheduler = AdaptiveScheduler(None, None, tmp_path, interval=300)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def tick():
        started.set()
        await finish.wait()

    scheduler.tick = tick
    scheduler.start()
    await asyncio.wait_for(started.wait(), 2)
    stop = asyncio.create_task(scheduler.stop())
    await asyncio.sleep(0)
    assert not stop.done()
    finish.set()
    await asyncio.wait_for(stop, 2)
    await scheduler.stop()
    assert not scheduler.status()["running"]
