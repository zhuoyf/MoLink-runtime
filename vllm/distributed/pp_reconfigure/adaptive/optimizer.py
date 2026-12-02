# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from dataclasses import asdict, dataclass

from .model import bucket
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
            math.isfinite(x) and x > 0 for x in (self.horizon, self.stale_seconds)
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
        return f"migration/{direction}/{abs(target - old)}/{bucket(kv_bytes)}"

    def evaluate(self, state, model, boundary, now, *, gate_wait=0):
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
            final_block = layers * node.kv_bytes_per_layer_block
            union_block = max(layers, node.layers) * node.kv_bytes_per_layer_block
            capacity = max(0, math.floor((limit - non_kv) / final_block))
            if node.kv_budget_bytes is not None:
                capacity = min(capacity, node.kv_budget_bytes // final_block)
            if node.block_cap is not None:
                capacity = min(capacity, node.block_cap)
            if not moving:
                capacity = node.num_blocks
            capacities.append(int(capacity))
            intermediate_caps.append(
                max(0, math.floor((limit - node.non_kv_bytes - incoming) / union_block))
            )
            peak_components.append((node.non_kv_bytes + incoming, union_block))
        capacity = min(capacities)
        intermediate = min(intermediate_caps)
        current_capacity = min(node.num_blocks for node in state.nodes)
        migration_blocks = max(2, min(current_capacity, capacity, intermediate))
        peaks = [
            fixed
            + per_block * (migration_blocks if moving else node.num_blocks)
            + (cfg.memory_reserve if moving else 0)
            for node, (fixed, per_block) in zip(state.nodes, peak_components)
        ]
        projected = max(
            required,
            state.peak_used_blocks + 1,
            math.ceil(
                state.mean_used_blocks
                + 1
                + state.growth_blocks_per_second
                * min(cfg.horizon, state.window_seconds)
            ),
        )
        fit_blocks = max(2, required)
        if cfg.mode != "compute-only":
            fit_blocks = max(fit_blocks, min(projected, current_capacity))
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

        prediction = model.throughput(state, boundary)
        if prediction is None:
            return {**candidate, "valid": False, "reason": "missing_compute_bucket"}
        throughput, compute_throughput, step_seconds = prediction
        # KV pressure discounts expected productive steps at the current layout.
        pressure = min(1, max(0, projected - capacity) / projected)
        candidate.update(
            throughput=throughput
            if cfg.mode == "compute-only"
            else throughput * (1 - pressure),
            compute_throughput=compute_throughput
            if cfg.mode == "compute-only"
            else compute_throughput * (1 - pressure),
            step_seconds=step_seconds,
        )
        if not moving:
            return candidate

        source = state.nodes[1 if boundary > state.boundary else 0]
        moving_bytes = (
            abs(boundary - state.boundary) * source.transfer_bytes_per_block * used
        )
        key = self.migration_key(state.boundary, boundary, moving_bytes)
        pause = model.migration(key, "pause") or 0
        total = model.migration(key, "total")
        interference = model.migration(key, "interference")
        if total is not None:
            total = max(pause, total, moving_bytes / state.migration_bandwidth)
        needs_gate = intermediate < max(2, required)
        if (
            needs_gate
            and cfg.mode == "full"
            and cfg.admission_control
            and intermediate >= 2
        ):
            gate_wait = max(
                gate_wait, model.migration(key, "gate") or cfg.admission_timeout
            )
        candidate.update(
            migration_total=total,
            migration_pause=pause,
            interference=1.0 if interference is None else min(1, interference),
            gate_seconds=gate_wait,
            kv_transfer_bytes=moving_bytes,
        )
        if not weight_feasible:
            candidate.update(valid=False, reason="weight_memory")
        elif capacity < fit_blocks:
            candidate.update(valid=False, reason="target_kv_capacity")
        elif intermediate < 2 or (needs_gate and not gate_wait):
            candidate.update(valid=False, reason="intermediate_memory")
        elif total is None and cfg.mode in ("cost-aware", "full"):
            candidate.update(valid=False, reason="missing_migration_profile")
        return candidate

    def decide(self, state, model, now, *, gate_wait=0, queue_seconds=None, only=None):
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
                    gate_wait=gate_wait if boundary != state.boundary else 0,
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
                output_during = current_rate * (
                    elapsed_gate + background * (1 - c["interference"])
                )
                if gate:
                    queued = (elapsed_gate + background) * max(
                        state.waiting, state.mean_waiting
                    )
                    if queue_seconds is not None:
                        queued = queue_seconds + background * state.waiting
                    gate_loss = min(
                        output_during,
                        current_rate * queued / max(1, state.running + state.waiting),
                    )
                else:
                    gate_loss = 0
                remaining = max(
                    0, cfg.horizon - elapsed_gate - transition - c["security_seconds"]
                )
                net = remaining * new_rate + output_during - gate_loss - baseline
                lost = (
                    (total or 0) * current_rate
                    + elapsed_gate * current_rate
                    - output_during
                    + gate_loss
                    + c["security_seconds"] * current_rate
                )
                uplift = new_rate - current_rate
                c.update(
                    output_during_migration=output_during,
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
