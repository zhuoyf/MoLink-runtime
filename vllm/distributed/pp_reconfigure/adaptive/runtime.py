# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import math
import time
import uuid
from collections import defaultdict, deque
from contextlib import suppress
from dataclasses import asdict

from vllm.distributed.pp_reconfigure.errors import ReconfigurationValidationError
from vllm.distributed.pp_reconfigure.monitor import write_event

from .model import NodeState, PerformanceModel, PhaseLoad, RuntimeState
from .optimizer import PartitionOptimizer


def workload_phase(prefill, decode):
    if prefill:
        return "mixed" if decode else "prefill"
    return "decode"


class SchedulerWindow:
    """Accumulate completed steps once in one-second bins on EngineCore."""

    def __init__(self, seconds):
        if not math.isfinite(seconds) or seconds < 1:
            raise ValueError("load window must be at least one second")
        self.seconds = seconds
        self.bins = deque()
        self.last_completion = 0.0
        self.total_outputs = 0

    def _bin(self, now, sample_time):
        second = int(now)
        if not self.bins or self.bins[-1]["second"] != second:
            self.bins.append({"second": second, "time": sample_time, "phases": {}})
        while self.bins[0]["second"] < now - self.seconds:
            self.bins.popleft()
        return self.bins[-1]

    def record(self, workload, batch, outputs, preemptions):
        prefill, decode, context, dispatched, used = workload
        self.total_outputs += outputs
        now = time.monotonic()
        row = self._bin(now, time.time())
        phase = workload_phase(prefill, decode)
        row["peak_blocks"] = max(used, row.get("peak_blocks", 0))
        # Inter-completion time isolates the pipeline cadence from request gaps.
        pipelined = dispatched < self.last_completion
        latency = (now - dispatched) * 1000
        cycle = (now - max(dispatched, self.last_completion)) * 1000
        values = row["phases"].setdefault(phase, [0] * 11)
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
        row = self._bin(time.monotonic(), time.time())
        row["resources"] = (used, capacity, running, waiting)

    def snapshot(self):
        return [
            {
                **row,
                "phases": {phase: values[:] for phase, values in row["phases"].items()},
            }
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
        if self.optimizer.config.security_mode != "off":
            raise ValueError("security mode requires a trusted execution provider")
        self.log_dir = log_dir
        self.interval = interval
        self.not_before = 0.0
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
        self.stopping = False
        self.admission_state = "NORMAL"

    @staticmethod
    def phase_load(bins):
        grouped = defaultdict(lambda: [0] * 11)
        for row in bins:
            for phase, values in row["phases"].items():
                for i, value in enumerate(values):
                    grouped[phase][i] += value
        return [
            PhaseLoad(
                phase,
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
            for phase, (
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
            ) in sorted(grouped.items())
        ]

    def ingest(self, reports, version):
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
        timestamp = min(w["sample_time"] for w in workers)
        if version != self.version:
            if self.version is not None:
                self.not_before = max(self.not_before, timestamp)
                self.pending_target, self.confirmations = None, 0
            self.version = version
        if timestamp < self.not_before:
            raise ValueError("waiting for post-migration node samples")
        conditions = self.model.conditions
        expected = conditions.get("gpu_uuids")
        if expected and expected != [w["gpu_uuid"] for w in workers]:
            raise ValueError("profile GPU identities do not match this deployment")
        scope = conditions.get("compute_timing_scope")
        if scope and any(w["compute_timing_scope"] != scope for w in workers):
            raise ValueError("profile compute timing scope does not match")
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
                    kv_budget_bytes=w.get("kv_budget_bytes"),
                    sm_count=w.get("multiprocessors", 0),
                    sm_clock_mhz=w.get("sm_clock_mhz", 0),
                    sm_max_clock_mhz=w.get("max_sm_clock_mhz", 0),
                    memory_bandwidth=w.get("memory_bandwidth_bytes_per_second", 0),
                    memory_utilization=w.get("memory_bandwidth_utilization_percent", 0),
                )
            )
        total_layers = sum(n.layers for n in nodes)
        if (
            workers[0]["layer_range"] != [0, nodes[0].layers]
            or workers[1]["layer_range"] != [nodes[0].layers, total_layers]
            or conditions.get("total_layers", total_layers) != total_layers
            or any(n.num_blocks != reports["scheduler_num_blocks"] for n in nodes)
        ):
            raise ValueError("inconsistent worker layer or KV snapshots")
        if cfg.ewma:
            for w, node in zip(workers, nodes):
                for sample in w["workload_samples"]:
                    if sample["sequence"] <= self.seen.get(node.stage, -1):
                        continue
                    self.seen[node.stage] = sample["sequence"]
                    if (
                        sample["timestamp"] >= self.not_before
                        and sample["layers"] == node.layers
                        and 0 < sample["gpu_ms"] < 60000
                    ):
                        key = self.model.compute_key(
                            node.stage,
                            node.layers,
                            sample["phase"],
                            sample["batch"],
                            sample["context"],
                            sample["tokens"],
                            sample["prefill"],
                        )
                        self.model.update(key, sample["gpu_ms"], sample["timestamp"])
        bins = [
            row
            for row in reports["workload_bins"]
            if row["time"] >= max(self.not_before, now - reports["window_seconds"])
        ]
        load = self.phase_load(bins)
        steps = sum(x.steps for x in load)
        requests = sum(x.batch * x.steps for x in load)
        resource_rows = [(r["time"], r["resources"]) for r in bins if "resources" in r]
        growth = 0
        if len(resource_rows) >= 2:
            first, last = resource_rows[0], resource_rows[-1]
            growth = max(0, (last[1][0] - first[1][0]) / (last[0] - first[0]))
        waiting = reports["waiting_requests"]
        bandwidth = self.model.predict("network/bytes_per_second") or (12 << 30)
        state = RuntimeState(
            timestamp=timestamp,
            version=version,
            boundary=nodes[0].layers,
            total_layers=total_layers,
            nodes=nodes,
            load=load,
            window_seconds=reports["window_seconds"],
            prefill_tokens=round(sum(x.prefill * x.steps for x in load)),
            decode_tokens=round(sum(x.decode * x.steps for x in load)),
            output_tokens=sum(x.outputs for x in load),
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
            preemptions=sum(v[-1] for row in bins for v in row["phases"].values()),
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
            network_latency=self.model.predict("network/latency_seconds") or 50e-6,
            migration_bandwidth=self.model.predict(
                "migration_bandwidth/bytes_per_second"
            )
            or bandwidth,
        )
        if cfg.ewma:
            new_bins = [
                row
                for row in bins
                if self.last_calibration < row["second"] < int(time.monotonic())
                and row["time"] <= timestamp
            ]
            if new_bins:
                self.model.calibrate_pipeline(state, self.phase_load(new_bins))
                self.last_calibration = new_bins[-1]["second"]
        return state

    def observe_migration(self, before, target, result, completed_outputs=None):
        now = time.time()
        self.optimizer.last_migration = now
        self.not_before = now
        if before is None or not self.optimizer.config.ewma:
            return
        source = before.nodes[1 if target > before.boundary else 0]
        metrics = result.get("metrics", {})
        kv_bytes = (
            abs(target - before.boundary)
            * source.transfer_bytes_per_block
            * source.used_blocks
        )
        key = self.optimizer.migration_key(before.boundary, target, kv_bytes)
        for metric in ("total", "pause"):
            self.model.update(key + "/" + metric, result[metric + "_ms"] / 1000, now)
        if (
            metrics.get("communication_ms", 0) > 0
            and metrics.get("communication_bytes", 0) > 0
        ):
            self.model.update(
                "migration_bandwidth/bytes_per_second",
                metrics["communication_bytes"] / (metrics["communication_ms"] / 1000),
                now,
            )
        duration = (result["total_ms"] - result["pause_ms"]) / 1000
        baseline = self.model.throughput(before, before.boundary)
        if duration > 0 and baseline and baseline[0] > 0:
            produced = None
            if (
                completed_outputs is not None
                and before.completed_output_tokens is not None
            ):
                produced = completed_outputs - before.completed_output_tokens
            elif "inference_steps_during_migration" in metrics:
                produced = (
                    metrics["inference_steps_during_migration"]
                    * baseline[2]
                    * baseline[0]
                )
            if produced is not None:
                interference = 1 - produced / (duration * baseline[0])
                self.model.update(
                    key + "/interference", min(1, max(0, interference)), now
                )
        if gate_seconds := result.get("admission_seconds", 0):
            self.model.update(key + "/gate", gate_seconds, now)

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
        started = time.monotonic()
        queue_seconds = gate_seconds = 0.0
        target = decision["target"]
        try:
            async with asyncio.timeout(cfg.admission_timeout), self.controller.lock:
                await self.transition("PREPARING", target=target)
                while True:
                    if self.stopping or self.controller.version != state.version:
                        raise ReconfigurationValidationError(
                            "admission cancelled or configuration changed"
                        )
                    capacity = await rpc("molink_migration_capacity", target)
                    elapsed = time.monotonic() - started
                    if capacity["feasible"]:
                        if opened:
                            reports = await rpc("molink_resource_state")
                            gate = await rpc("molink_admission_gate")
                            state = await asyncio.to_thread(
                                self.ingest, reports, state.version
                            )
                            candidate = await asyncio.to_thread(
                                self.optimizer.decide,
                                state,
                                self.model,
                                time.time(),
                                gate_wait=elapsed,
                                queue_seconds=gate["queue_seconds"],
                                only=target,
                            )
                            if candidate["target"] != target:
                                raise ReconfigurationValidationError(
                                    "admission benefit no longer sufficient"
                                )
                            gate_seconds = elapsed
                        break
                    if cfg.mode != "full" or not cfg.admission_control:
                        raise ReconfigurationValidationError(capacity["reason"])
                    if capacity["reason"] != "referenced_kv_blocks":
                        raise ReconfigurationValidationError(capacity["reason"])
                    if not opened:
                        opened = True
                        await rpc(
                            "molink_admission_gate",
                            "open",
                            owner,
                            max(0.001, cfg.admission_timeout - elapsed),
                        )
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
        except (ReconfigurationValidationError, TimeoutError) as exc:
            status, outcome = "validation_rejected", {"error": str(exc)}
        except Exception as exc:
            self.optimizer.failed = True
            status, outcome = "failed", {"error": str(exc)}
        else:
            outputs = None
            if state is not None and self.optimizer.config.ewma:
                with suppress(ValueError, RuntimeError):
                    reports = (
                        await self.controller.engine.engine_core.call_utility_async(
                            "molink_resource_state"
                        )
                    )
                    outputs = reports["scheduler_output_tokens"]
            await asyncio.to_thread(
                self.observe_migration, state, decision["target"], result, outputs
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
            reports = await self.controller.engine.engine_core.call_utility_async(
                "molink_resource_state"
            )
            try:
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
                if state is None:
                    snapshot = await self.controller.state(True)
                    current = next(
                        w["layer_range"][1]
                        for w in snapshot["workers"]
                        if w["stage"] == 0
                    )
                else:
                    current = state.boundary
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
        if state is None:
            return
        if cfg.mode == "static" or not cfg.auto_schedule:
            self.latest = {
                "state": asdict(state),
                "target": state.boundary,
                "reason": "static"
                if cfg.mode == "static"
                else "auto_schedule_disabled",
            }
            return
        decision = await asyncio.to_thread(
            self.optimizer.decide, state, self.model, time.time()
        )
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
        while not self.stopping:
            started = time.monotonic()
            try:
                await self.tick()
            except Exception as exc:
                self.pending_target, self.confirmations = None, 0
                await asyncio.to_thread(
                    write_event, self.log_dir, "sample_error", error=str(exc)
                )
            await asyncio.sleep(max(0, self.interval - (time.monotonic() - started)))

    def start(self):
        self.task = asyncio.create_task(self.run())

    async def stop(self):
        self.stopping = True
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
            "replay_remaining": len(self.replay),
        }
