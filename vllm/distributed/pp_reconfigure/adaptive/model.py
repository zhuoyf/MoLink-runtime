# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path


def bucket(value):
    return 1 << max(0, math.ceil(math.log2(max(1, value))))


@dataclass
class Estimate:
    value: float
    updated: float
    count: int = 1
    relative_error: float = 0.0


class PerformanceModel:
    """Conditioned EWMA; prediction error is measured before each update."""

    def __init__(self, alpha=0.2):
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.estimates: dict[str, Estimate] = {}
        self.conditions: dict = {}
        self.compute_baseline: dict[str, float] = {}
        self.rejected = 0

    def update(self, key, observed, timestamp):
        if not all(math.isfinite(v) and v >= 0 for v in (observed, timestamp)):
            self.rejected += 1
            return False
        old = self.estimates.get(key)
        if old and timestamp <= old.updated:
            self.rejected += 1
            return False
        if key.startswith("compute/"):
            if self.compute_baseline:
                stage, layers, phase, batch, context, tokens, *mix = key.split("/")[1:]
                shape = tuple(map(int, (batch, context, tokens)))
                fraction = int(mix[0]) / 16 if mix else 0
                baseline = self._compute_curve(
                    self._offline_curves,
                    int(stage),
                    int(layers),
                    phase,
                    *shape,
                    fraction,
                )
                if baseline:
                    self.update(
                        f"compute_scale/{stage}/{phase}", observed / baseline, timestamp
                    )
            self.__dict__.pop("_online_curves", None)
        if old:
            error = abs(old.value - observed) / max(observed, 1e-9)
            old.relative_error = (
                1 - self.alpha
            ) * old.relative_error + self.alpha * error
            old.value = (1 - self.alpha) * old.value + self.alpha * observed
            old.updated = timestamp
            old.count += 1
        else:
            self.estimates[key] = Estimate(observed, timestamp)
        return True

    def predict(self, key):
        estimate = self.estimates.get(key)
        return estimate.value if estimate else None

    @staticmethod
    def compute_key(stage, layers, phase, batch, context, tokens, prefill=0):
        key = (
            f"compute/{stage}/{layers}/{phase}/"
            f"{bucket(batch)}/{bucket(context)}/{bucket(tokens)}"
        )
        if phase == "mixed":
            key += f"/{max(1, round(16 * prefill / tokens))}"
        return key

    def freeze_compute_baseline(self):
        self.compute_baseline = {
            k: e.value for k, e in self.estimates.items() if k.startswith("compute/")
        }
        self.__dict__.pop("_offline_curves", None)

    @staticmethod
    def _group_curves(values):
        curves = defaultdict(lambda: defaultdict(list))
        for key, value in values.items():
            stage, layers, phase, batch, context, tokens, *mix = key.split("/")[1:]
            shape = (
                *map(math.log2, map(int, (batch, context, tokens))),
                int(mix[0]) / 4 if mix else 0,
            )
            curves[int(stage), phase][shape].append((int(layers), value))
        return {
            key: {shape: sorted(points) for shape, points in shapes.items()}
            for key, shapes in curves.items()
        }

    @cached_property
    def _offline_curves(self):
        return self._group_curves(self.compute_baseline)

    @cached_property
    def _online_curves(self):
        return self._group_curves(
            {k: e.value for k, e in self.estimates.items() if k.startswith("compute/")}
        )

    @staticmethod
    def _layer_time(points, layers):
        if len(points) == 1:
            anchor, measured = points[0]
            return measured * layers / anchor
        for left, right in zip(points, points[1:]):
            if layers <= right[0]:
                break
        slope = max(0, (right[1] - left[1]) / (right[0] - left[0]))
        return max(left[1] * 0.1, left[1] + (layers - left[0]) * slope)

    def _compute_curve(
        self, curves, stage, layers, phase, batch, context, tokens, fraction
    ):
        shapes = curves.get((stage, phase))
        if not shapes:
            return None
        shape = (
            math.log2(max(1, batch)),
            math.log2(max(1, context)),
            math.log2(max(1, tokens)),
            4 * fraction,
        )
        nearest = sorted((math.dist(shape, point), point) for point in shapes)[:4]
        distance, point = nearest[0]
        if distance < 1e-9:
            return self._layer_time(shapes[point], layers)
        return sum(
            self._layer_time(shapes[point], layers) / distance**2
            for distance, point in nearest
        ) / sum(1 / distance**2 for distance, _ in nearest)

    def compute(self, node, layers, load, peer):
        phase = load.phase
        fraction = load.prefill / load.tokens
        shape = (
            load.batch,
            load.context,
            load.tokens,
            fraction if phase == "mixed" else 0,
        )
        for stage in (node.stage, peer.stage):
            measured = self._compute_curve(
                self._offline_curves, stage, layers, phase, *shape
            )
            if measured is not None:
                measured *= self.predict(f"compute_scale/{stage}/{phase}") or 1.0
            else:
                measured = self._compute_curve(
                    self._online_curves, stage, layers, phase, *shape
                )
            if measured is not None:
                if stage == node.stage:
                    return measured
                return (
                    measured * peer.capacity_factor(phase) / node.capacity_factor(phase)
                )
        if phase == "mixed":
            components = [
                self.compute(
                    node,
                    layers,
                    PhaseLoad(
                        phase=kind,
                        steps=1,
                        batch=load.batch,
                        context=load.context,
                        prefill=load.prefill if kind == "prefill" else 0,
                        decode=load.decode if kind == "decode" else 0,
                    ),
                    peer,
                )
                for kind in ("prefill", "decode")
            ]
            if all(value is not None for value in components):
                return sum(components)
        return None

    def stage_times(self, state, boundary, load):
        left, right = state.nodes
        return (
            self.compute(left, boundary, load, right),
            self.compute(right, state.total_layers - boundary, load, left),
        )

    def calibrate_pipeline(self, state, loads):
        for load in loads:
            stages = self.stage_times(state, state.boundary, load)
            if not all(stages):
                continue
            link = state.communication_ms(load)
            serial = sum(stages) + link
            prefix = f"pipeline/{load.phase}/"
            if load.serial_ms > 0:
                self.update(
                    prefix + "overhead_ms",
                    max(0, load.serial_ms - serial),
                    state.timestamp,
                )
            if load.pipeline_ms > 0:
                overhead = self.predict(prefix + "overhead_ms") or 0
                removable = serial - max(*stages, link)
                overlap = (serial + overhead - load.pipeline_ms) / removable
                self.update(
                    prefix + "overlap", min(1, max(0, overlap)), state.timestamp
                )

    def throughput(self, state, boundary):
        total_ms = compute_ms = 0.0
        for load in state.load:
            stages = self.stage_times(state, boundary, load)
            if not all(stages):
                return None
            link = state.communication_ms(load)
            prefix = f"pipeline/{load.phase}/"
            overhead = self.predict(prefix + "overhead_ms") or 0
            overlap = self.predict(prefix + "overlap")
            if overlap is None:
                overlap = 0.5
            # Fill/drain pays each stage plus the link. In steady state the
            # observed fraction of hideable work overlaps across microbatches.
            serial = sum(stages) + link
            hideable = serial - max(*stages, link)
            step = serial + overhead - load.pipeline_fraction * overlap * hideable
            total_ms += load.steps * step
            compute_ms += load.steps * max(stages)
        if not total_ms:
            return None
        outputs = sum(load.outputs for load in state.load)
        steps = sum(load.steps for load in state.load)
        return (
            outputs * 1000 / total_ms,
            outputs * 1000 / compute_ms,
            total_ms / steps / 1000,
        )

    def migration(self, key, metric):
        exact = self.predict(key + "/" + metric)
        if exact is not None:
            return exact
        _, direction, layers, size = key.split("/")
        candidates = []
        size, layers = int(size), int(layers)
        bandwidth = (
            self.predict("migration_bandwidth/bytes_per_second")
            or self.predict("network/bytes_per_second")
            or (12 << 30)
        )
        for name, estimate in self.estimates.items():
            parts = name.split("/")
            if len(parts) != 5 or parts[0] != "migration" or parts[4] != metric:
                continue
            anchor_layers, anchor_size = int(parts[2]), int(parts[3])
            distance = (
                parts[1] != direction,
                abs(math.log2(size / anchor_size)) + abs(layers - anchor_layers),
            )
            value = estimate.value
            if metric == "total":
                fixed = max(0, value - anchor_size / bandwidth)
                value = fixed * max(0.5, layers / anchor_layers) + size / bandwidth
            candidates.append((distance, value))
        return min(candidates)[1] if candidates else None

    def save(self, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "alpha": self.alpha,
                    "conditions": self.conditions,
                    "compute_baseline": self.compute_baseline,
                    "estimates": {k: asdict(v) for k, v in self.estimates.items()},
                },
                indent=2,
                allow_nan=False,
            )
        )
        temporary.replace(target)

    @classmethod
    def load(cls, path, conditions=None):
        data = json.loads(Path(path).read_text())
        if data["schema"] != 1 or (
            conditions is not None and data["conditions"] != conditions
        ):
            raise ValueError("profile schema or test conditions do not match")
        model = cls(data["alpha"])
        model.conditions = data["conditions"]
        for key, values in data["estimates"].items():
            estimate = Estimate(**values)
            if not all(
                math.isfinite(x) and x >= 0
                for x in (estimate.value, estimate.updated, estimate.relative_error)
            ):
                raise ValueError("invalid saved estimate")
            model.estimates[key] = estimate
        model.compute_baseline = data.get("compute_baseline", {})
        return model


@dataclass
class NodeState:
    stage: int
    layers: int
    memory_budget: int
    non_kv_bytes: int
    weight_bytes_per_layer: int
    kv_bytes_per_layer_block: float
    num_blocks: int
    used_blocks: int
    gpu_utilization: float = 0
    block_cap: int | None = None
    kv_payload_bytes_per_layer_block: float | None = None

    kv_budget_bytes: int | None = None
    sm_count: int = 0
    sm_clock_mhz: float = 0
    sm_max_clock_mhz: float = 0
    memory_bandwidth: float = 0
    memory_utilization: float = 0

    def capacity_factor(self, phase):
        if phase == "decode" and self.memory_bandwidth:
            return self.memory_bandwidth
        return max(1, self.sm_count * (self.sm_max_clock_mhz or self.sm_clock_mhz))

    @property
    def transfer_bytes_per_block(self):
        return (
            self.kv_payload_bytes_per_layer_block
            if self.kv_payload_bytes_per_layer_block is not None
            else self.kv_bytes_per_layer_block
        )

    def __post_init__(self):
        values = (
            self.memory_budget,
            self.non_kv_bytes,
            self.weight_bytes_per_layer,
            self.kv_bytes_per_layer_block,
            self.num_blocks,
            self.used_blocks,
            self.gpu_utilization,
        )
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("invalid node measurement")
        if (
            self.stage not in (0, 1)
            or self.layers <= 0
            or self.num_blocks < 2
            or self.kv_bytes_per_layer_block <= 0
        ):
            raise ValueError("invalid node layout")


@dataclass
class PhaseLoad:
    phase: str
    steps: int
    batch: float
    context: float
    prefill: float
    decode: float
    outputs: int = 0
    serial_ms: float = 0
    pipeline_ms: float = 0
    pipeline_fraction: float = 0

    @property
    def tokens(self):
        return self.prefill + self.decode


@dataclass
class RuntimeState:
    timestamp: float
    version: int
    boundary: int
    total_layers: int
    nodes: list[NodeState]
    load: list[PhaseLoad]
    window_seconds: float
    prefill_tokens: int
    decode_tokens: int
    output_tokens: int
    completed_output_tokens: int | None
    batch: float
    context: float
    peak_used_blocks: int
    mean_used_blocks: float
    growth_blocks_per_second: float
    preemptions: int
    waiting: int
    mean_waiting: float
    running: int
    paused: bool
    activation_bytes_per_token: int
    block_size: int
    network_bandwidth: float
    network_latency: float
    migration_bandwidth: float
    capabilities: list = field(default_factory=list)

    def communication_ms(self, load):
        # Llama forwards hidden states and the residual in separate sends.
        return 1000 * (
            2 * self.network_latency
            + load.tokens * self.activation_bytes_per_token / self.network_bandwidth
        )
