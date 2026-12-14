# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from functools import cached_property, lru_cache, partial
from pathlib import Path

from vllm.distributed.pp_reconfigure.cache import KVSlabLayout

PROFILE_SCHEMA = 2


def model_fingerprint(path):
    model = Path(path).resolve()
    weights = sorted({*model.glob("*.safetensors"), *model.glob("*.bin")})
    return {
        "config_sha256": hashlib.sha256(
            (model / "config.json").read_bytes()
        ).hexdigest(),
        "weights": {f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in weights},
    }


def bucket(value):
    return 0 if value <= 0 else 1 << math.ceil(math.log2(max(1, value)))


def workload_bucket(batch, context, prefill, decode):
    return "/".join(str(bucket(v)) for v in (batch, context, prefill, decode))


def workload_phase(prefill, decode):
    return ("mixed" if decode else "prefill") if prefill else "decode"


@dataclass
class Estimate:
    value: float
    updated: float
    count: int = 1
    relative_error: float = 0.0


class PerformanceModel:
    """Offline shape curves with expiring online residuals."""

    def __init__(self, alpha=0.2, max_age=60):
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.max_age = max_age
        self.estimates: dict[str, Estimate] = {}
        self.conditions: dict = {}
        self.compute_baseline: dict[str, float] = {}
        self.offline: dict[str, Estimate] = {}
        self.rejected = 0
        self._state = None
        self._stage_cache = {}
        self._throughput_cache = {}

    def update(self, key, observed, timestamp):
        if not all(math.isfinite(v) and v >= 0 for v in (observed, timestamp)):
            self.rejected += 1
            return False
        old = self.estimates.get(key)
        if old and timestamp <= old.updated:
            self.rejected += 1
            return False
        if old and timestamp - old.updated <= self.max_age:
            error = abs(old.value - observed) / max(observed, 1e-9)
            old.relative_error += self.alpha * (error - old.relative_error)
            old.value += self.alpha * (observed - old.value)
            old.updated = timestamp
            old.count += 1
        else:
            self.estimates[key] = Estimate(observed, timestamp)
        self._state = None
        if old is None and key.startswith("migration/"):
            self.__dict__.pop("_migration_curves", None)
        return True

    def predict(self, key, now=None):
        estimate = self.estimates.get(key)
        if estimate and (now is None or 0 <= now - estimate.updated <= self.max_age):
            return estimate.value
        estimate = self.offline.get(key)
        return estimate.value if estimate else None

    @staticmethod
    def compute_key(stage, layers, shape):
        return f"compute/{stage}/{layers}/{shape}"

    def observe_compute(self, stage, layers, shape, observed, timestamp, clocks=None):
        key = self.compute_key(stage, layers, shape)
        if not self.update(key, observed, timestamp) or not self.compute_baseline:
            return
        phase = self._phase(shape)
        measured = self._offline_compute(stage, layers, phase, shape)
        if measured:
            expected = measured * self.clock_scale(stage, phase, clocks)
            prefix = f"compute_scale/{stage}/"
            self.update(prefix + f"{layers}/{shape}", observed / expected, timestamp)
            self.update(prefix + shape, observed / expected, timestamp)
            self.update(prefix + phase, observed / expected, timestamp)

    def freeze_compute_baseline(self):
        self.compute_baseline = {
            k: e.value for k, e in self.estimates.items() if k.startswith("compute/")
        }
        self.__dict__.pop("_offline_curves", None)
        self.__dict__.pop("_offline_compute", None)

    @staticmethod
    def _phase(shape):
        _, _, prefill, decode = map(int, shape.split("/"))
        return workload_phase(prefill, decode)

    @staticmethod
    def _group_curves(values):
        curves: dict[tuple[int, str], dict[str, list[tuple[int, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for key, value in values.items():
            _, stage, layers, shape = key.split("/", 3)
            curves[int(stage), PerformanceModel._phase(shape)][shape].append(
                (int(layers), value)
            )
        return {
            key: {shape: sorted(points) for shape, points in shapes.items()}
            for key, shapes in curves.items()
        }

    @cached_property
    def _offline_curves(self):
        return self._group_curves(self.compute_baseline)

    @staticmethod
    def _layer_time(points, layers):
        if len(points) == 1:
            anchor, measured = points[0]
            return measured * layers / anchor
        for left, right in zip(points, points[1:]):
            if layers <= right[0]:
                break
        slope = (right[1] - left[1]) / (right[0] - left[0])
        if layers > right[0]:
            return right[1] + (layers - right[0]) * max(0, slope)
        if layers < left[0]:
            return max(left[1] * 0.1, left[1] + (layers - left[0]) * max(0, slope))
        return left[1] + (layers - left[0]) * slope

    @classmethod
    def _compute_curve(cls, curves, stage, layers, phase, shape):
        shapes = curves.get((stage, phase), {})
        if shape in shapes:
            return cls._layer_time(shapes[shape], layers)
        if not shapes:
            return None

        def coordinates(key):
            return tuple(math.log2(max(1, int(v))) for v in key.split("/"))

        point = coordinates(shape)
        nearest = sorted((math.dist(point, coordinates(k)), k) for k in shapes)[:4]
        # Within a phase, a single prefill/decode token has a distinct shape
        # from zero tokens, so all distances here are positive.
        return sum(
            cls._layer_time(shapes[k], layers) / distance**2 for distance, k in nearest
        ) / sum(1 / distance**2 for distance, _ in nearest)

    @cached_property
    def _offline_compute(self):
        return lru_cache(maxsize=4096)(
            partial(self._compute_curve, self._offline_curves)
        )

    def clock_scale(self, stage, phase, clocks):
        reference = self.conditions.get("profile_clocks")
        if not reference or not clocks:
            return 1.0
        index = int(phase == "decode")
        actual, anchor = clocks[index], reference[stage][index]
        return min(2.0, max(0.5, anchor / actual)) if actual and anchor else 1.0

    def _prepare(self, state):
        if self._state is state:
            return
        self._state = state
        self._stage_cache.clear()
        self._throughput_cache.clear()
        self._online_curves = self._group_curves(
            {
                key: e.value
                for key, e in self.estimates.items()
                if key.startswith("compute/")
                and 0 <= state.timestamp - e.updated <= self.max_age
            }
        )

    def compute(self, node, layers, load, peer, now):
        phase, shape = load.phase, load.key
        for candidate in (node, peer):
            stage = candidate.stage
            measured = self._offline_compute(stage, layers, phase, shape)
            if measured is not None:
                scale = next(
                    (
                        v
                        for suffix in (f"{layers}/{shape}", shape, phase)
                        if (v := self.predict(f"compute_scale/{stage}/{suffix}", now))
                        is not None
                    ),
                    1.0,
                )
                measured *= scale * self.clock_scale(stage, phase, candidate.clocks)
            else:
                measured = self._compute_curve(
                    self._online_curves, stage, layers, phase, shape
                )
            if measured is not None:
                if candidate is node:
                    return measured
                return (
                    measured * peer.capacity_factor(phase) / node.capacity_factor(phase)
                )
        if phase == "mixed":
            components = [
                self.compute(node, layers, component, peer, now)
                for component in (
                    BucketLoad(1, load.batch, load.context, load.prefill, 0),
                    BucketLoad(1, load.batch, load.context, 0, load.decode),
                )
            ]
            if all(value is not None for value in components):
                return sum(components)
        return None

    def stage_times(self, state, boundary, load):
        self._prepare(state)
        key = (boundary, load.key)
        if key not in self._stage_cache:
            left, right = state.nodes
            self._stage_cache[key] = (
                self.compute(left, boundary, load, right, state.timestamp),
                self.compute(
                    right, state.total_layers - boundary, load, left, state.timestamp
                ),
            )
        return self._stage_cache[key]

    @staticmethod
    def _pipeline_keys(boundary, load):
        return f"{boundary}/{load.key}", load.key, load.phase

    def _pipeline_metric(self, state, boundary, load, metric, default):
        for suffix in self._pipeline_keys(boundary, load):
            value = self.predict(f"pipeline/{suffix}/{metric}", state.timestamp)
            if value is not None:
                return value
        return default

    def calibrate_pipeline(self, state, loads, seconds, outputs, saturated, updated):
        measures: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

        def record(load, metric, value, weight):
            for suffix in self._pipeline_keys(state.boundary, load):
                sample = measures[f"pipeline/{suffix}/{metric}"]
                sample[0] += weight * value
                sample[1] += weight

        for load in loads:
            stages = self.stage_times(state, state.boundary, load)
            if not all(stages):
                continue
            link = state.communication_ms(load)
            serial = sum(stages) + link
            overhead = self._pipeline_metric(
                state, state.boundary, load, "overhead_ms", 0
            )
            if load.serial_ms > 0:
                overhead = max(0, load.serial_ms - serial)
                weight = load.steps * (1 - load.pipeline_fraction)
                record(load, "overhead_ms", overhead, weight)
            if load.pipeline_ms > 0:
                hideable = serial - max(*stages, link)
                overlap = min(
                    1, max(0, (serial + overhead - load.pipeline_ms) / hideable)
                )
                weight = load.steps * load.pipeline_fraction
                record(load, "overlap", overlap, weight)
        for key, (value, count) in measures.items():
            if count:
                self.update(key, value / count, updated)
        prediction = self.throughput(
            state, state.boundary, loads=loads, calibrated=False
        )
        if prediction and prediction[0] and seconds > 0 and saturated:
            observed = outputs / seconds
            ratio = min(2.0, max(0.25, observed / prediction[0]))
            self.update(f"output_scale/{state.boundary}", ratio, updated)
            self.update("output_scale/global", ratio, updated)

    def throughput(self, state, boundary, *, loads=None, calibrated=True):
        self._prepare(state)
        if loads is None:
            key = boundary, calibrated
            if key not in self._throughput_cache:
                self._throughput_cache[key] = self.throughput(
                    state, boundary, loads=state.load, calibrated=calibrated
                )
            return self._throughput_cache[key]

        total_ms = compute_ms = 0.0
        for load in loads:
            stages = self.stage_times(state, boundary, load)
            if not all(stages):
                return None
            link = state.communication_ms(load)
            overhead = self._pipeline_metric(state, boundary, load, "overhead_ms", 0)
            overlap = self._pipeline_metric(state, boundary, load, "overlap", 0.5)
            serial = sum(stages) + link
            hideable = serial - max(*stages, link)
            step = serial + overhead - load.pipeline_fraction * overlap * hideable
            total_ms += load.steps * step
            compute_ms += load.steps * max(stages)
        if not total_ms:
            return None
        outputs = sum(load.outputs for load in loads)
        steps = sum(load.steps for load in loads)
        rate = outputs * 1000 / total_ms
        if calibrated:
            scale = self.predict(f"output_scale/{boundary}", state.timestamp)
            if scale is None:
                scale = self.predict("output_scale/global", state.timestamp)
            rate *= 1.0 if scale is None else scale
        return rate, outputs * 1000 / compute_ms, total_ms / steps / 1000

    @cached_property
    def _migration_curves(self):
        curves = defaultdict(list)
        for key in self.offline.keys() | self.estimates.keys():
            if key.startswith("migration/"):
                _, direction, layers, size, metric = key.split("/")
                curves[metric].append((key, direction, int(layers), int(size)))
        return curves

    def migration(self, key, metric, now=None):
        exact = self.predict(key + "/" + metric, now)
        if exact is not None:
            return exact
        _, direction, layers, size = key.split("/")
        candidates = []
        size, layers = int(size), int(layers)
        for (
            name,
            anchor_direction,
            anchor_layers,
            anchor_size,
        ) in self._migration_curves[metric]:
            distance = (
                anchor_direction != direction,
                abs(math.log2(size / anchor_size)) + abs(layers - anchor_layers),
            )
            value = self.predict(name, now)
            if value is None:
                continue
            if metric == "weight":
                value *= layers / anchor_layers
            candidates.append((distance, value))
        return min(candidates)[1] if candidates else None

    def save(self, path, *, coverage=()):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "schema": PROFILE_SCHEMA,
                    "alpha": self.alpha,
                    "conditions": self.conditions,
                    "coverage": coverage,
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
        if data.get("schema") != PROFILE_SCHEMA or (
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
            if not key.startswith(("compute/", "compute_scale/")):
                model.offline[key] = estimate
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
    memory_clock_mhz: float = 0
    max_memory_clock_mhz: float = 0
    kv_stack_size: int | None = None

    @cached_property
    def kv_slab_layout(self):
        if self.kv_stack_size is not None:
            return KVSlabLayout(self.kv_stack_size * int(self.transfer_bytes_per_block))
        return None

    def kv_bytes(self, layers, blocks):
        if layout := self.kv_slab_layout:
            return layout.physical_bytes(blocks, layers // self.kv_stack_size)
        return layers * blocks * self.kv_bytes_per_layer_block

    def kv_block_capacity(self, layers, budget):
        if layout := self.kv_slab_layout:
            return layout.block_capacity(budget, layers // self.kv_stack_size)
        return max(0, math.floor(budget / (layers * self.kv_bytes_per_layer_block)))

    def capacity_factor(self, phase):
        if phase == "decode" and self.memory_bandwidth:
            clock_ratio = (
                self.memory_clock_mhz / self.max_memory_clock_mhz
                if self.memory_clock_mhz and self.max_memory_clock_mhz
                else 1
            )
            return self.memory_bandwidth * clock_ratio
        return max(1, self.sm_count * (self.sm_clock_mhz or self.sm_max_clock_mhz))

    @property
    def clocks(self):
        return self.sm_clock_mhz, self.memory_clock_mhz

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
class BucketLoad:
    steps: int
    batch: float
    context: float
    prefill: float
    decode: float
    outputs: float = 0
    serial_ms: float = 0
    pipeline_ms: float = 0
    pipeline_fraction: float = 0

    @property
    def phase(self):
        return workload_phase(self.prefill, self.decode)

    @cached_property
    def key(self):
        return workload_bucket(self.batch, self.context, self.prefill, self.decode)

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
    load: list[BucketLoad]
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
    observed_throughput: float = 0
    saturated: bool = False
    observed_seconds: float = 0
    workload_sequence: int = 0
    max_batch: int = 1
    max_batch_tokens: int = 2048
    gate_active: bool = False

    def communication_ms(self, load):
        # Llama forwards hidden states and the residual in separate sends.
        return 1000 * (
            2 * self.network_latency
            + load.tokens * self.activation_bytes_per_token / self.network_bandwidth
        )
