# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import math
import sys
import time
import uuid
from collections import defaultdict, deque
from contextlib import suppress
from dataclasses import asdict

import vllm.envs as envs
from vllm.distributed.pp_reconfigure.errors import ReconfigurationValidationError
from vllm.distributed.pp_reconfigure.monitor import write_event

from .model import (
    BucketLoad,
    NodeState,
    PerformanceModel,
    RuntimeState,
    workload_bucket,
)
from .optimizer import PartitionOptimizer

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout


class SchedulerWindow:
    """One-second workload buckets and a monotonic lifetime output counter."""

    def __init__(self, seconds):
        if not math.isfinite(seconds) or seconds < 1:
            raise ValueError("load window must be at least one second")
        self.seconds = seconds
        self.bins: deque[dict] = deque()
        self.total_outputs = self.sequence = 0
        self.epoch = 0
        self.reset()

    def reset(self):
        self.epoch += 1
        self.since = time.monotonic()
        self.bins.clear()
        self.last_completion = 0.0

    def _prune(self, now):
        while self.bins and self.bins[0]["second"] + 1 <= now - self.seconds:
            self.bins.popleft()

    def _bin(self, now):
        self._prune(now)
        second = int(now)
        if not self.bins or self.bins[-1]["second"] != second:
            self.bins.append({"second": second, "buckets": {}})
        return self.bins[-1]

    def record(self, workload, batch, outputs, preemptions, *, gated=False):
        prefill, decode, context, dispatched, used = workload
        self.total_outputs += outputs
        if dispatched < self.since or gated:
            return
        self.sequence += 1
        now = time.monotonic()
        row = self._bin(now)
        row["sequence"] = self.sequence
        key = workload_bucket(batch, context / batch, prefill, decode)
        row["peak_blocks"] = max(used, row.get("peak_blocks", 0))
        pipelined = dispatched < self.last_completion
        latency = (now - dispatched) * 1000
        cycle = (now - max(dispatched, self.last_completion)) * 1000
        values = row["buckets"].setdefault(key, [0] * 11)
        for index, value in enumerate(
            (
                1,
                prefill,
                decode,
                batch,
                context,
                outputs,
                0 if pipelined else latency,
                cycle,
                int(pipelined),
                cycle if pipelined else 0,
                preemptions,
            )
        ):
            values[index] += value
        self.last_completion = now

    def resources(self, used, capacity, running, waiting):
        self._bin(time.monotonic())["resources"] = (used, capacity, running, waiting)

    def snapshot(self, now):
        self._prune(now)
        return [
            {**row, "buckets": {k: v[:] for k, v in row["buckets"].items()}}
            for row in self.bins
        ]


class AdaptiveScheduler:
    """Head-side task. Worker sampling and all model/log I/O stay off inference."""

    def __init__(
        self,
        controller,
        profile_path,
        log_dir,
        config=None,
        interval=5,
        *,
        model=None,
        replay=(),
        monitor=True,
    ):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("decision interval must be positive")
        self.controller = controller
        self.model = model or (
            PerformanceModel.load(profile_path) if profile_path else PerformanceModel()
        )
        self.optimizer = PartitionOptimizer(config)
        self.model.max_age = self.optimizer.config.ewma_max_age
        if self.optimizer.config.security_mode != "off":
            raise ValueError("security mode requires a trusted execution provider")
        self.log_dir = log_dir
        self.interval = interval
        self.epoch = None
        self.last_window_sequence = -1
        self.version = None
        self.last_calibration = -1
        self.pending_target = None
        self.confirmations = 0
        self.monitor = monitor
        self.replay = deque(replay)
        self.started = time.monotonic()
        self.seen = {}
        self.latest = None
        self.task = None
        self.stopping = asyncio.Event()
        self.admission_state = "NORMAL"

    @staticmethod
    def bucket_load(bins):
        grouped: defaultdict[str, list] = defaultdict(lambda: [0] * 11)
        for row in bins:
            for key, values in row["buckets"].items():
                for i, value in enumerate(values):
                    grouped[key][i] += value
        return [
            BucketLoad(
                steps,
                batch / steps,
                context / batch,
                prefill / steps,
                decode / steps,
                outputs,
                serial / max(1, steps - pipelined),
                overlap_ms / max(1, pipelined),
                pipelined / steps,
            )
            for (
                steps,
                prefill,
                decode,
                batch,
                context,
                outputs,
                serial,
                _,
                pipelined,
                overlap_ms,
                _,
            ) in grouped.values()
        ]

    def ingest(self, reports, version, *, learn_compute=True):
        now = time.time()
        cfg = self.optimizer.config
        workers = sorted(
            (r["metrics"] for r in reports["workers"]), key=lambda w: w["stage"]
        )
        if len(workers) != 2 or any(
            "sample_error" in w or not 0 <= now - w["sample_time"] <= cfg.stale_seconds
            for w in workers
        ):
            raise ValueError(
                f"missing or stale node samples: {
                    [w['sample_error'] for w in workers if 'sample_error' in w]
                }"
            )
        epoch = reports["layout_epoch"]
        cutoff = reports["layout_since"]
        if reports["configuration_version"] != version or reports["migration_active"]:
            raise ValueError("resource report overlaps a migration")
        if any(w["sample_started"] < cutoff for w in workers):
            raise ValueError("waiting for post-layout node samples")
        if epoch != self.epoch:
            if self.version is not None and version != self.version:
                self.optimizer.last_migration = now
            self.last_calibration = -1
        if version != self.version or epoch != self.epoch:
            self.pending_target, self.confirmations = None, 0
            self.version, self.epoch = version, epoch
        conditions = self.model.conditions
        if "workers" in conditions and conditions["workers"] != [
            w["profile_environment"] for w in workers
        ]:
            raise ValueError("profile worker environment does not match")
        if (
            "scheduler" in conditions
            and conditions["scheduler"] != reports["profile_environment"]
        ):
            raise ValueError("profile scheduler environment does not match")
        nodes = []
        used = reports["scheduler_kv_used_blocks"]
        for w in workers:
            stage = w["stage"]
            layers = w["layer_range"][1] - w["layer_range"][0]
            if layers <= 0 or w["num_blocks"] < 2:
                raise ValueError("invalid worker cache layout")
            nodes.append(
                NodeState(
                    stage=stage,
                    layers=layers,
                    memory_budget=w["memory_budget_bytes"],
                    non_kv_bytes=max(
                        0, w["torch_allocated_bytes"] - w["kv_capacity_bytes"]
                    ),
                    weight_bytes_per_layer=w["weight_bytes_per_layer"],
                    kv_bytes_per_layer_block=w["kv_capacity_bytes"]
                    / layers
                    / w["num_blocks"],
                    num_blocks=w["num_blocks"],
                    used_blocks=used,
                    gpu_utilization=w.get("gpu_utilization_percent", 0),
                    block_cap=w.get("block_cap"),
                    kv_payload_bytes_per_layer_block=w[
                        "kv_payload_bytes_per_layer_block"
                    ],
                    kv_stack_size=w["stack_size"]
                    if w.get("allocated_slab_bytes")
                    else None,
                    kv_budget_bytes=w.get("kv_budget_bytes"),
                    sm_count=w.get("multiprocessors", 0),
                    sm_clock_mhz=w.get("sm_clock_mhz", 0),
                    sm_max_clock_mhz=w.get("max_sm_clock_mhz", 0),
                    memory_bandwidth=w.get("memory_bandwidth_bytes_per_second", 0),
                    memory_utilization=w.get("memory_bandwidth_utilization_percent", 0),
                    memory_clock_mhz=w.get("memory_clock_mhz", 0),
                    max_memory_clock_mhz=w.get("max_memory_clock_mhz", 0),
                )
            )
        total_layers = sum(n.layers for n in nodes)
        if (
            [w["stage"] for w in workers] != [0, 1]
            or reports["boundary"] != nodes[0].layers
            or workers[0]["layer_range"] != [0, nodes[0].layers]
            or workers[1]["layer_range"] != [nodes[0].layers, total_layers]
            or conditions.get("total_layers", total_layers) != total_layers
            or any(n.num_blocks != reports["scheduler_num_blocks"] for n in nodes)
        ):
            raise ValueError("inconsistent worker layer or KV snapshots")
        gated = reports["gate_active"]
        if cfg.ewma and not gated and learn_compute:
            for w, node in zip(workers, nodes):
                worker = (node.stage, w["pid"])
                for sample in w["workload_samples"]:
                    if sample["sequence"] <= self.seen.get(worker, -1):
                        continue
                    self.seen[worker] = sample["sequence"]
                    if (
                        sample["dispatched"] >= cutoff
                        and 0 <= now - sample["timestamp"] <= cfg.stale_seconds
                        and sample["layers"] == node.layers
                        and 0 < sample["gpu_ms"] < 60000
                    ):
                        self.model.observe_compute(
                            node.stage,
                            node.layers,
                            sample["bucket"],
                            sample["gpu_ms"],
                            sample["timestamp"],
                            sample.get("clocks"),
                        )
        closed = int(reports["snapshot_time"])
        start = max(
            math.ceil(cutoff),
            math.ceil(reports["snapshot_time"] - reports["window_seconds"]),
        )
        bins = [
            row for row in reports["workload_bins"] if start <= row["second"] < closed
        ]
        load = self.bucket_load(bins)
        steps = sum(x.steps for x in load)
        requests = sum(x.batch * x.steps for x in load)
        resource_rows = [
            (r["second"], r["resources"]) for r in bins if "resources" in r
        ]
        growth = 0
        if len(resource_rows) >= 2:
            first, last = resource_rows[0], resource_rows[-1]
            growth = max(0, (last[1][0] - first[1][0]) / (last[0] - first[0]))
        waiting = reports["waiting_requests"]
        bandwidth = self.model.predict("network/bytes_per_second", now) or (12 << 30)
        max_batch = reports["profile_environment"]["max_num_seqs"]
        seconds = max(0, closed - start)
        outputs = sum(x.outputs for x in load)
        saturated = self.saturated(bins, seconds, max_batch) and not gated
        state = RuntimeState(
            timestamp=now,
            version=version,
            boundary=nodes[0].layers,
            total_layers=total_layers,
            nodes=nodes,
            load=load,
            window_seconds=reports["window_seconds"],
            prefill_tokens=round(sum(x.prefill * x.steps for x in load)),
            decode_tokens=round(sum(x.decode * x.steps for x in load)),
            output_tokens=outputs,
            completed_output_tokens=reports.get("scheduler_output_tokens"),
            batch=requests / max(1, steps),
            context=sum(x.context * x.batch * x.steps for x in load) / max(1, requests),
            peak_used_blocks=max(
                used,
                max((r[1][0] for r in resource_rows), default=0),
                max((row.get("peak_blocks", 0) for row in bins), default=0),
            ),
            mean_used_blocks=(
                sum(r[1][0] for r in resource_rows) / len(resource_rows)
                if resource_rows
                else used
            ),
            growth_blocks_per_second=growth,
            preemptions=sum(v[-1] for row in bins for v in row["buckets"].values()),
            waiting=waiting,
            mean_waiting=(
                sum(r[1][3] for r in resource_rows) / len(resource_rows)
                if resource_rows
                else waiting
            ),
            running=reports["running_requests"],
            paused=reports["scheduler_paused"],
            activation_bytes_per_token=conditions.get(
                "pp_payload_bytes_per_token",
                2 * conditions.get("activation_bytes_per_token", 8192),
            ),
            block_size=workers[0]["block_size"],
            network_bandwidth=bandwidth,
            network_latency=self.model.predict("network/latency_seconds", now) or 50e-6,
            migration_bandwidth=self.model.predict(
                "migration_bandwidth/bytes_per_second", now
            )
            or bandwidth,
            observed_throughput=outputs / seconds if seconds else 0,
            saturated=saturated,
            observed_seconds=seconds,
            workload_sequence=max((r.get("sequence", 0) for r in bins), default=0),
            max_batch=max_batch,
            max_batch_tokens=reports["profile_environment"]["max_num_batched_tokens"],
            gate_active=gated,
        )
        if cfg.ewma and not gated and not state.paused:
            since = max(start, self.last_calibration)
            new_bins = [row for row in bins if since <= row["second"]]
            if new_bins:
                new_load = self.bucket_load(new_bins)
                self.model.calibrate_pipeline(
                    state,
                    new_load,
                    closed - since,
                    sum(x.outputs for x in new_load),
                    self.saturated(new_bins, closed - since, max_batch),
                    now,
                )
                self.last_calibration = closed
        return state

    @staticmethod
    def saturated(bins, seconds, max_batch):
        busy_ms = sum(v[7] for row in bins for v in row["buckets"].values())
        if seconds < 1 or busy_ms < 750 * seconds:
            return False
        resources = [row["resources"] for row in bins if "resources" in row]
        if resources and sum(
            r[3] > 0 or r[2] >= max_batch for r in resources
        ) * 2 >= len(resources):
            return True
        steps = sum(v[0] for row in bins for v in row["buckets"].values())
        batches = sum(v[3] for row in bins for v in row["buckets"].values())
        return busy_ms >= 950 * seconds and batches >= 2 * max(1, steps)

    def observe_migration(self, before, target, result):
        now = time.time()
        self.optimizer.last_migration = now
        if before is None or not self.optimizer.config.ewma:
            return
        metrics = result.get("metrics", {})
        history_bytes = metrics.get("history_bytes")
        if history_bytes is None:
            return
        key = self.optimizer.migration_key(before.boundary, target, history_bytes)
        cost = metrics["cost_ms"]
        for name, value in cost.items():
            self.model.update(key + "/" + name, value / 1000, now)
        for name in ("history", "patch"):
            if cost[name] > 0 and metrics[name + "_bytes"] > 0:
                self.model.update(
                    f"migration_bandwidth/{name}_bytes_per_second",
                    metrics[name + "_bytes"] * 1000 / cost[name],
                    now,
                )
        baseline = before.observed_throughput
        if not before.saturated or not baseline:
            return
        counters = result["output_counters"]
        start, paused, resumed, end = (
            counters.get(k) for k in ("start", "paused", "resumed", "end")
        )
        if all(c and c["tokens"] is not None for c in (start, paused, resumed, end)):
            duration = paused["time"] - start["time"] + end["time"] - resumed["time"]
            produced = (
                paused["tokens"] - start["tokens"] + end["tokens"] - resumed["tokens"]
            )
            if duration > 0:
                interference = 1 - produced / (duration * baseline)
                self.model.update(
                    key
                    + (
                        "/interference_gated"
                        if result.get("admission_seconds")
                        else "/interference"
                    ),
                    min(1, max(0, interference)),
                    now,
                )
        if gate := result.get("admission_seconds", 0):
            self.model.update(key + "/gate", gate, now)
            produced = result["admission_output_tokens"]
            self.model.update(
                key + "/gate_rate", min(1, produced / (gate * baseline)), now
            )

    async def transition(self, state, **details):
        self.admission_state = state
        await asyncio.to_thread(
            write_event, self.log_dir, "admission", state=state, **details
        )

    async def migrate_with_admission(self, state, decision):
        cfg = self.optimizer.config
        rpc = self.controller.engine.engine_core.call_utility_async
        owner = uuid.uuid4().hex
        opened = False
        gate_start = None
        gate_tokens = 0
        queue_seconds = gate_seconds = 0.0
        target = decision["target"]
        try:
            async with timeout(cfg.admission_timeout), self.controller.lock:
                await self.transition("PREPARING", target=target)
                while True:
                    if (
                        self.stopping.is_set()
                        or self.controller.version != state.version
                    ):
                        raise ReconfigurationValidationError(
                            "admission cancelled or configuration changed"
                        )
                    capacity = await rpc("molink_migration_capacity", target)
                    if capacity["feasible"]:
                        if gate_start is not None:
                            reports = await self.controller.resource_state(
                                allow_locked=True
                            )
                            refreshed = await asyncio.to_thread(
                                self.ingest, reports, state.version
                            )
                            gate_end = reports["output_counter"]
                            gate_seconds = gate_end["time"] - gate_start["time"]
                            gate_tokens = gate_end["tokens"] - gate_start["tokens"]
                            # Recheck ungated demand using reclaimed capacity.
                            refreshed.load = state.load
                            refreshed.output_tokens = state.output_tokens
                            refreshed.observed_throughput = state.observed_throughput
                            refreshed.saturated = state.saturated
                            refreshed.observed_seconds = state.observed_seconds
                            refreshed.prefill_tokens = state.prefill_tokens
                            refreshed.decode_tokens = state.decode_tokens
                            refreshed.peak_used_blocks = state.peak_used_blocks
                            refreshed.mean_used_blocks = state.mean_used_blocks
                            refreshed.growth_blocks_per_second = (
                                state.growth_blocks_per_second
                            )
                            refreshed.preemptions = state.preemptions
                            refreshed.batch, refreshed.context = (
                                state.batch,
                                state.context,
                            )
                            candidate = await asyncio.to_thread(
                                self.optimizer.decide,
                                refreshed,
                                self.model,
                                time.time(),
                                only=target,
                            )
                            if candidate["target"] != target:
                                raise ReconfigurationValidationError(
                                    "admission benefit no longer sufficient"
                                )
                        break
                    if cfg.mode != "full" or not cfg.admission_control:
                        raise ReconfigurationValidationError(capacity["reason"])
                    if capacity["reason"] != "referenced_kv_blocks":
                        raise ReconfigurationValidationError(capacity["reason"])
                    if not opened:
                        opened = True
                        gate_start = (
                            await rpc(
                                "molink_admission_gate",
                                "open",
                                owner,
                                cfg.admission_timeout,
                            )
                        )["output_counter"]
                        await self.transition("RECLAIMING", capacity=capacity)
                    await asyncio.sleep(cfg.admission_poll_interval)
                if opened:
                    # Executor deadlines are 180 + 180 + 60 seconds.
                    await rpc("molink_admission_gate", "renew", owner, 480)
                await self.transition(
                    "MIGRATING", capacity=capacity, gate_wait_seconds=gate_seconds
                )
            result = await self.controller.reconfigure(
                target,
                "async",
                expected_version=state.version,
                expected_boundary=state.boundary,
            )
            if opened:
                gate = await rpc("molink_admission_gate")
                queue_seconds = gate["queue_seconds"]
            result["admission_queue_seconds"] = queue_seconds
            result["admission_seconds"] = gate_seconds
            result["admission_output_tokens"] = gate_tokens
            return state, result
        finally:
            try:
                if opened:
                    await asyncio.shield(
                        asyncio.wait_for(
                            rpc("molink_admission_gate", "close", owner), timeout=2
                        )
                    )
            finally:
                await self.transition("NORMAL", queue_seconds=queue_seconds)

    async def _migrate(self, state, decision, *, replay=False):
        try:
            if replay:
                result = await self.controller.reconfigure(
                    decision["target"], "async", expected_version=decision["version"]
                )
            else:
                state, result = await self.migrate_with_admission(state, decision)
        except (ReconfigurationValidationError, asyncio.TimeoutError) as exc:
            status, outcome = "validation_rejected", {"error": str(exc)}
        except Exception as exc:
            self.optimizer.failed = True
            status, outcome = "failed", {"error": str(exc)}
        else:
            await asyncio.to_thread(
                self.observe_migration, state, decision["target"], result
            )
            status, outcome = "resumed", {"result": result}
        await asyncio.to_thread(
            write_event,
            self.log_dir,
            "outcome",
            status=status,
            prediction=decision,
            **outcome,
        )

    async def tick(self):
        if self.controller.lock.locked():
            return
        cfg = self.optimizer.config
        version = self.controller.version
        state = None
        due = self.replay and self.replay[0][0] <= time.monotonic() - self.started
        if self.monitor:
            try:
                reports = await self.controller.resource_state()
                state = await asyncio.to_thread(self.ingest, reports, version)
            except ValueError:
                if not due:
                    raise
        if version != self.controller.version:
            self.pending_target, self.confirmations = None, 0
            return
        if cfg.mode == "oracle-replay":
            if due and not self.optimizer.failed:
                at, target = self.replay[0]
                current = (
                    (await self.controller.state())["boundary"]
                    if state is None
                    else state.boundary
                )
                self.replay.popleft()
                self.latest = decision = {
                    "target": target,
                    "at_seconds": at,
                    "version": version,
                    "reason": "oracle_replay"
                    if cfg.migration_enabled
                    else "migration_disabled",
                }
                await asyncio.to_thread(
                    write_event, self.log_dir, "decision", **decision
                )
                if cfg.migration_enabled and target != current:
                    await self._migrate(state, decision, replay=True)
            return
        if state is None or state.workload_sequence == self.last_window_sequence:
            return
        self.last_window_sequence = state.workload_sequence
        if cfg.mode == "static" or not cfg.auto_schedule:
            self.latest = {
                "state": asdict(state),
                "target": state.boundary,
                "reason": "static"
                if cfg.mode == "static"
                else "auto_schedule_disabled",
            }
            await asyncio.to_thread(
                write_event, self.log_dir, "decision", **self.latest
            )
            return
        started = time.perf_counter() if envs.VLLM_PP_RECONFIGURE_DIAGNOSTICS else None
        decision = await asyncio.to_thread(
            self.optimizer.decide, state, self.model, time.time()
        )
        if started is not None:
            decision["decision_latency_ms"] = (time.perf_counter() - started) * 1000
        target = decision["target"]
        if target == state.boundary:
            self.pending_target, self.confirmations = None, 0
        elif target == self.pending_target:
            self.confirmations += 1
        else:
            self.pending_target, self.confirmations = target, 1
        decision["confirmations"] = self.confirmations
        decision["migration_enabled"] = cfg.migration_enabled
        if target != state.boundary and self.confirmations < cfg.confirm_windows:
            decision["reason"] = "awaiting_confirmation"
        decision["prediction_errors"] = {
            key: {"relative_error": e.relative_error, "samples": e.count}
            for key in (f"output_scale/{state.boundary}", "output_scale/global")
            if (e := self.model.estimates.get(key)) is not None
        }
        self.latest = decision
        await asyncio.to_thread(write_event, self.log_dir, "decision", **decision)
        if (
            cfg.migration_enabled
            and target != state.boundary
            and self.confirmations >= cfg.confirm_windows
        ):
            self.pending_target, self.confirmations = None, 0
            await self._migrate(state, decision)

    async def run(self):
        while not self.stopping.is_set():
            started = time.monotonic()
            try:
                await self.tick()
            except Exception as exc:
                self.pending_target, self.confirmations = None, 0
                await asyncio.to_thread(
                    write_event, self.log_dir, "sample_error", error=str(exc)
                )
            remaining = self.interval - (time.monotonic() - started)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.stopping.wait(), timeout=remaining)

    def start(self):
        self.task = asyncio.create_task(self.run())

    async def stop(self):
        self.stopping.set()
        if self.task:
            # Do not cancel an in-flight PipeLive transaction.
            await self.task

    def status(self):
        return {
            "running": self.task is not None and not self.task.done(),
            "failure_latched": self.optimizer.failed,
            "admission_state": self.admission_state,
            "latest": self.latest,
            "config": asdict(self.optimizer.config),
            "model_buckets": len(self.model.estimates),
            "offline_buckets": len(self.model.compute_baseline),
            "rejected_observations": self.model.rejected,
            "replay_remaining": len(self.replay),
        }
