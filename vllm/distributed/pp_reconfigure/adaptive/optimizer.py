# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from dataclasses import asdict, dataclass

from .model import BucketLoad, bucket
from .security import PlacementPlan, SecurityCostModel, SecurityPolicy

MODES = ("static", "compute-only", "compute-kv", "cost-aware", "full", "oracle-replay")


def partition_boundaries(total_layers, stack_size):
    if stack_size < 1 or total_layers % stack_size:
        raise ValueError("layer count must align to the stack size")
    return range(stack_size, total_layers, stack_size)


@dataclass
class OptimizerConfig:
    stack_size: int = 2
    mode: str = "full"
    horizon: float = 60
    cooldown: float = 30
    min_gain: float = 0.05
    confirm_windows: int = 2
    stale_seconds: float = 10
    memory_reserve: int = 128 << 20
    security_mode: str = "off"
    auto_schedule: bool = True
    migration_enabled: bool = True
    ewma: bool = True
    admission_control: bool = True
    admission_timeout: float = 10
    admission_poll_interval: float = 0.25
    ewma_max_age: float = 60

    def __post_init__(self):
        if self.mode not in MODES or self.confirm_windows < 1:
            raise ValueError("invalid scheduling mode or confirmation count")
        if not all(
            math.isfinite(x) and 0 < x <= 600
            for x in (self.admission_timeout, self.admission_poll_interval)
        ):
            raise ValueError("invalid admission timeout or poll interval")
        if self.stack_size < 1 or self.memory_reserve < (128 << 20):
            raise ValueError("invalid stack size or memory reserve")
        if not all(
            math.isfinite(x) and x > 0
            for x in (self.horizon, self.stale_seconds, self.ewma_max_age)
        ):
            raise ValueError("invalid horizon or staleness limit")
        if (
            not math.isfinite(self.cooldown)
            or self.cooldown < 0
            or not 0 <= self.min_gain < 1
        ):
            raise ValueError("invalid cooldown or gain threshold")


class PartitionOptimizer:
    """Maximize the expected number of generated tokens over the horizon."""

    def __init__(self, config=None):
        self.config = config or OptimizerConfig()
        self.last_migration = -math.inf
        self.failed = False
        self.security = SecurityPolicy(self.config.security_mode)
        self.security_cost = SecurityCostModel()

    @staticmethod
    def migration_key(old, target, kv_bytes):
        direction = "1to0" if target > old else "0to1"
        return f"migration/{direction}/{abs(target - old)}/{bucket(max(1, kv_bytes))}"

    def kv_throughput(self, state, model, boundary, capacity, projected):
        loads = state.load
        peak_batch = max(load.batch for load in loads)
        wanted_batch = peak_batch
        if state.saturated:
            wanted_batch = min(
                state.max_batch, max(peak_batch, state.running) + state.mean_waiting
            )
            wanted_batch = max(peak_batch, wanted_batch)
        blocks_per_request = max(
            1,
            state.context / state.block_size,
            state.mean_used_blocks / max(1, state.running, peak_batch),
        )
        effective_batch = min(wanted_batch, max(0, capacity - 1) // blocks_per_request)
        scale = effective_batch / peak_batch
        if not scale:
            prediction = (0, 0, 0)
        elif scale == 1:
            prediction = model.throughput(state, boundary)
        else:
            adjusted = []
            for load in loads:
                # A candidate can admit wider batches when the current cache is the
                # bottleneck. Per-step token limits apply to both prefill and decode.
                ratio = min(
                    scale,
                    state.max_batch / load.batch,
                    state.max_batch_tokens / load.tokens,
                )
                adjusted.append(
                    BucketLoad(
                        load.steps,
                        max(1, load.batch * ratio),
                        load.context,
                        load.prefill * ratio,
                        load.decode * ratio,
                        load.outputs * ratio,
                        pipeline_fraction=load.pipeline_fraction,
                    )
                )
            prediction = model.throughput(state, boundary, loads=adjusted)
        attempted = sum(load.batch * load.steps for load in loads)
        observed_preemption = min(1.0, state.preemptions / max(1, attempted))
        current_capacity = min(node.num_blocks for node in state.nodes)
        deficit = max(0, 1 - (capacity - 1) / max(1, projected - 1))
        current_deficit = max(0, 1 - (current_capacity - 1) / max(1, projected - 1))
        preemption = min(
            1, max(0, observed_preemption + deficit**2 - current_deficit**2)
        )
        if capacity > current_capacity and observed_preemption:
            preemption *= min(1, current_capacity / capacity) ** 2

        if prediction and prediction[2] and preemption != observed_preemption:
            replay = BucketLoad(
                1, 1, state.context, min(state.context, state.max_batch_tokens), 0
            )
            stages = model.stage_times(state, boundary, replay)
            if all(stages):
                replay_seconds = (sum(stages) + state.communication_ms(replay)) / 1000
                extra = (
                    (preemption - observed_preemption) * replay_seconds * state.batch
                )
                penalty = max(0.5, 1 + extra / prediction[2])
                prediction = (
                    prediction[0] / penalty,
                    prediction[1] / penalty,
                    prediction[2] * penalty,
                )
        return prediction, effective_batch, preemption

    def migration_cost(self, state, model, boundary, used):
        source = state.nodes[1 if boundary > state.boundary else 0]
        layers = abs(boundary - state.boundary)
        block_bytes = layers * source.transfer_bytes_per_block
        history_bytes = block_bytes * used
        key = self.migration_key(state.boundary, boundary, history_bytes)
        costs = {
            name: model.migration(key, name, state.timestamp)
            for name in ("setup", "weight", "patch_tail", "commit", "cleanup")
        }
        history_bw = (
            model.predict(
                "migration_bandwidth/history_bytes_per_second", state.timestamp
            )
            or state.migration_bandwidth
        )
        patch_bw = (
            model.predict("migration_bandwidth/patch_bytes_per_second", state.timestamp)
            or history_bw
        )
        history = history_bytes / history_bw
        weight = costs["weight"] or 0
        foreground_seconds = max(1, state.observed_seconds or state.window_seconds)
        write_blocks_per_second = (
            (state.prefill_tokens + state.decode_tokens)
            / foreground_seconds
            / state.block_size
        )
        growth = block_bytes * max(
            write_blocks_per_second, state.growth_blocks_per_second
        )
        # Migration has to copy history and catch up with new writes. Remaining
        # weight preparation can overlap patches that follow the history copy.
        pending = growth * max(weight, history)
        converges = growth < patch_bw or pending == 0
        tail = (
            max(0, pending / max(1, patch_bw - growth) - max(0, weight - history))
            if converges
            else self.config.horizon
        )
        tail = max(costs["patch_tail"] or 0, tail)
        observed = costs["weight"] is not None and costs["commit"] is not None
        components = {
            "setup": costs["setup"] or 0,
            "weight": weight,
            "history": history,
            "patch": tail,
            "commit": costs["commit"] or 0,
            "cleanup": costs["cleanup"] or 0,
        }
        total = (
            components["setup"]
            + max(weight, history)
            + tail
            + components["commit"]
            + components["cleanup"]
        )
        return {
            "migration_key": key,
            "migration_components_seconds": components,
            "migration_total": total if observed else None,
            "migration_pause": components["commit"],
            "kv_transfer_bytes": history_bytes,
            "kv_patch_bytes": pending + growth * tail,
            "kv_growth_bytes_per_second": growth,
            "migration_converges": converges,
        }

    def evaluate(self, state, model, boundary, now):
        cfg = self.config
        plan = PlacementPlan(
            boundary,
            ("tee", "tee") if cfg.security_mode == "trusted" else ("ree", "ree"),
            cfg.security_mode,
        )
        self.security.validate(plan, state.capabilities, now)
        security_seconds = self.security_cost.cost_seconds(plan, state)
        moving = boundary != state.boundary
        layer_counts = (boundary, state.total_layers - boundary)
        capacities, intermediate_caps, peak_components = [], [], []
        used = max(n.used_blocks for n in state.nodes)
        required = used + 1
        weight_bytes = 0
        weight_feasible = True
        for node, layers in zip(state.nodes, layer_counts):
            delta = layers - node.layers
            incoming = max(0, delta) * node.weight_bytes_per_layer
            weight_bytes += incoming
            non_kv = node.non_kv_bytes + delta * node.weight_bytes_per_layer
            limit = node.memory_budget - cfg.memory_reserve
            weight_feasible &= node.non_kv_bytes + incoming <= limit
            union_layers = max(layers, node.layers)
            final_budget = limit - non_kv
            peak_budget = limit - node.non_kv_bytes - incoming
            if node.kv_budget_bytes is not None:
                final_budget = min(final_budget, node.kv_budget_bytes)
                peak_budget = min(peak_budget, node.kv_budget_bytes)
            capacity = node.kv_block_capacity(layers, final_budget)
            intermediate_capacity = node.kv_block_capacity(union_layers, peak_budget)
            if node.block_cap is not None:
                capacity = min(capacity, node.block_cap)
                intermediate_capacity = min(intermediate_capacity, node.block_cap)
            if not moving:
                capacity = node.num_blocks
            capacities.append(capacity)
            intermediate_caps.append(intermediate_capacity)
            peak_components.append((node.non_kv_bytes + incoming, union_layers))
        capacity = min(capacities)
        intermediate = min(intermediate_caps)
        current_capacity = min(node.num_blocks for node in state.nodes)
        migration_blocks = max(2, min(current_capacity, capacity, intermediate))
        peaks = [
            fixed
            + node.kv_bytes(layers, migration_blocks if moving else node.num_blocks)
            + (cfg.memory_reserve if moving else 0)
            for node, (fixed, layers) in zip(state.nodes, peak_components)
        ]
        projected = max(
            required,
            state.peak_used_blocks + 1,
            math.ceil(
                max(state.mean_used_blocks, used)
                + 1
                + state.growth_blocks_per_second
                * min(cfg.horizon, state.window_seconds)
            ),
        )
        fit_blocks = max(2, required)
        candidate = {
            "boundary": boundary,
            "valid": True,
            "capacity_blocks": capacity,
            "intermediate_capacity_blocks": intermediate,
            "migration_capacity_blocks": migration_blocks if moving else None,
            "projected_blocks": projected,
            "peak_bytes": peaks,
            "incoming_weight_bytes": weight_bytes,
            "security_seconds": security_seconds,
            "migration_total": 0.0,
            "migration_pause": 0.0,
            "interference": 0.0,
            "gate_seconds": 0.0,
            "kv_transfer_bytes": 0,
        }

        if moving and not weight_feasible:
            return {**candidate, "valid": False, "reason": "weight_memory"}
        if moving and capacity < fit_blocks:
            return {**candidate, "valid": False, "reason": "target_kv_capacity"}

        needs_gate = moving and intermediate < fit_blocks
        allows_gate = (
            cfg.mode == "full" and cfg.admission_control and not state.gate_active
        )
        if moving and (intermediate < 2 or (needs_gate and not allows_gate)):
            return {**candidate, "valid": False, "reason": "intermediate_memory"}

        if cfg.mode == "compute-only":
            prediction = model.throughput(state, boundary)
            effective_batch, preemption = state.batch, None
        else:
            prediction, effective_batch, preemption = self.kv_throughput(
                state, model, boundary, capacity, projected
            )
        if prediction is None:
            return {**candidate, "valid": False, "reason": "missing_compute_bucket"}
        rate, compute_rate, step_seconds = prediction
        candidate.update(
            predicted_capacity_throughput=rate,
            throughput=rate
            if state.saturated
            else (
                min(rate, state.observed_throughput)
                if moving
                else state.observed_throughput
            ),
            compute_throughput=compute_rate,
            step_seconds=step_seconds,
            effective_batch=effective_batch,
            preemption_probability=preemption,
        )
        if not moving:
            return candidate

        candidate.update(self.migration_cost(state, model, boundary, used))
        key = candidate["migration_key"]
        interference = model.migration(
            key,
            "interference_gated" if needs_gate or state.gate_active else "interference",
            state.timestamp,
        )
        if interference is None:
            interference = model.migration(key, "interference", state.timestamp)
        gate = model.migration(key, "gate", state.timestamp)
        gate_rate = model.migration(key, "gate_rate", state.timestamp)
        candidate.update(
            interference=1.0 if interference is None else min(1, interference),
            gate_seconds=(cfg.admission_timeout if gate is None else gate)
            if needs_gate
            else 0,
            gate_output_fraction=0.5 if gate_rate is None else min(1, gate_rate),
        )
        if cfg.mode in ("cost-aware", "full"):
            if candidate["migration_total"] is None:
                candidate.update(valid=False, reason="missing_migration_profile")
            elif not candidate["migration_converges"]:
                candidate.update(valid=False, reason="patch_cannot_catch_up")
        return candidate

    def decide(self, state, model, now, *, only=None):
        cfg = self.config
        result = {
            "state": asdict(state),
            "candidates": [],
            "target": state.boundary,
            "version": state.version,
            "reason": "hold",
        }
        if (
            self.failed
            or state.paused
            or not 0 <= now - state.timestamp <= cfg.stale_seconds
        ):
            result["reason"] = "failure_latched" if self.failed else "paused_or_stale"
            return result
        if (
            not state.load
            or not state.output_tokens
            or (not state.running and not state.waiting and only is None)
        ):
            result["reason"] = "idle"
            return result
        candidates = result["candidates"]
        boundaries = partition_boundaries(state.total_layers, cfg.stack_size)
        if state.boundary not in boundaries:
            result["reason"] = "invalid_current_boundary"
            return result
        for boundary in boundaries if only is None else (state.boundary, only):
            try:
                candidate = self.evaluate(
                    state,
                    model,
                    boundary,
                    now,
                )
            except ValueError as exc:
                candidate = {"boundary": boundary, "valid": False, "reason": str(exc)}
            candidates.append(candidate)
        current = next(c for c in candidates if c["boundary"] == state.boundary)
        if not current["valid"]:
            result["reason"] = "current_prediction_unavailable"
            return result

        baseline = current["throughput"] * cfg.horizon
        result["baseline_output_tokens"] = baseline
        result["current_throughput_error"] = (
            (current["predicted_capacity_throughput"] - state.observed_throughput)
            / state.observed_throughput
            if state.saturated and state.observed_throughput
            else None
        )
        cost_aware = cfg.mode in ("cost-aware", "full")
        for c in candidates:
            if "throughput" not in c:
                continue
            current_rate = current["throughput"]
            new_rate = c["throughput"]
            gate = c["gate_seconds"]
            total = c["migration_total"]
            if total is None and c is not current:
                c["net_output_tokens"] = None
            else:
                elapsed_gate = min(cfg.horizon, gate)
                transition = min(cfg.horizon - elapsed_gate, total or 0)
                pause = min(transition, c["migration_pause"])
                background = transition - pause
                gate_output = (
                    current_rate * elapsed_gate * c.get("gate_output_fraction", 1)
                )
                output_during = current_rate * background * (1 - c["interference"])
                gate_loss = current_rate * elapsed_gate - gate_output
                remaining = max(
                    0, cfg.horizon - elapsed_gate - transition - c["security_seconds"]
                )
                net = remaining * new_rate + gate_output + output_during - baseline
                lost = (
                    (total or 0) * current_rate
                    - output_during
                    + gate_loss
                    + c["security_seconds"] * current_rate
                )
                uplift = new_rate - current_rate
                c.update(
                    output_during_migration=output_during,
                    gate_output_tokens=gate_output,
                    gate_loss_tokens=gate_loss,
                    predicted_output_tokens=baseline + net,
                    net_output_tokens=net,
                    payback_seconds=(
                        (total or 0)
                        + gate
                        + c["security_seconds"]
                        + max(0, lost) / uplift
                        if uplift > 0
                        else None
                    ),
                )
            if cost_aware:
                score = c["net_output_tokens"]
                if (
                    c is not current
                    and c["valid"]
                    and (
                        c["payback_seconds"] is None
                        or c["payback_seconds"] > cfg.horizon
                    )
                ):
                    c.update(valid=False, reason="payback_exceeds_horizon")
            else:
                score = cfg.horizon * (
                    c["compute_throughput"] - current["compute_throughput"]
                )
            c["score_output_tokens"] = score
            threshold = (
                baseline if cost_aware else current["compute_throughput"] * cfg.horizon
            )
            if (
                c is not current
                and c["valid"]
                and (score <= 0 or score < threshold * cfg.min_gain)
            ):
                c.update(valid=False, reason="insufficient_gain")

        best = max(
            (c for c in candidates if c["valid"]),
            key=lambda c: c["score_output_tokens"],
        )
        if now - self.last_migration < cfg.cooldown:
            result["reason"] = "cooldown"
        elif best is not current:
            result.update(target=best["boundary"], reason="expected_output_gain")
        else:
            result["reason"] = "insufficient_gain"
        return result
