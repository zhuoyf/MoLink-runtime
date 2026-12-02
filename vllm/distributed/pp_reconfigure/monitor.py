# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
import os
import socket
import threading
import time
from collections import deque
from functools import cached_property
from pathlib import Path

import torch

import vllm.envs as envs


def write_event(directory: str, phase: str, **fields) -> None:
    """One JSONL log per phase, usable on workers and the head process."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"{phase}.log").open("a") as stream:
        stream.write(json.dumps({"time": time.time(), "phase": phase, **fields}) + "\n")


def memory_metrics(allocated, reserved, kv_capacity, kv_used, total):
    # Allocated includes unused KV pages; reserved includes allocator slack too.
    active = max(0, allocated - kv_capacity) + kv_used
    return {
        "torch_allocated_bytes": allocated,
        "torch_reserved_bytes": reserved,
        "kv_capacity_bytes": kv_capacity,
        "kv_used_bytes": kv_used,
        "active_memory_estimate_bytes": active,
        "active_memory_estimate_fraction": active / total if total else None,
    }


class StageMonitor:
    """Sample forwards with reusable CUDA events and consume them off-thread."""

    def __init__(self, sample_stride=8):
        if sample_stride < 1:
            raise ValueError("timing stride must be positive")
        self.sample_stride = sample_stride
        self.pending: deque[tuple] = deque()
        self.available: list[tuple] = []
        self.samples: deque[dict] = deque(maxlen=256)
        self.lock = threading.Lock()
        self.steps = 0
        self.last_phase = None
        self.dropped = 0

    def begin(self, output, v2):
        prefill, decode, context, *_ = output.molink_workload
        phase = "mixed" if prefill and decode else "prefill" if prefill else "decode"
        self.steps += 1
        if phase == self.last_phase and self.steps % self.sample_stride:
            return None
        self.last_phase = phase
        with self.lock:
            if len(self.pending) >= 64:
                self.dropped += 1
                return None
            events = (
                self.available.pop()
                if self.available
                else tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
            )
        if not v2:
            events[0].record()
        return events

    def end(self, events, output, layers):
        events[1].record()
        prefill, decode, context, *_ = output.molink_workload
        batch = len(output.num_scheduled_tokens)
        with self.lock:
            self.pending.append(
                (
                    events,
                    {
                        "tokens": prefill + decode,
                        "prefill": prefill,
                        "decode": decode,
                        "batch": batch,
                        "context": context / batch,
                        "phase": self.last_phase,
                        "layers": layers,
                        "sequence": self.steps,
                        "timestamp": time.time(),
                    },
                )
            )

    def snapshot(self, worker):
        with self.lock:
            while self.pending and self.pending[0][0][1].query():
                events, sample = self.pending.popleft()
                sample["gpu_ms"] = events[0].elapsed_time(events[1])
                self.samples.append(sample)
                self.available.append(events)
            samples = list(self.samples)
        from vllm.distributed.parallel_state import get_pp_group

        runner = worker.model_runner
        config = runner.kv_cache_config
        capacity = sum(t.size for t in config.kv_cache_tensors)
        if runner.kv_caches and hasattr(runner.kv_caches[0], "_pp_reconfigure"):
            pools = {cache._pp_reconfigure[0] for cache in runner.kv_caches}
            capacity = sum(pool.allocated_bytes for pool in pools)
        decoder = getattr(runner.get_model(), "model", None)
        properties = torch.cuda.get_device_properties(worker.device)
        total = properties.total_memory
        device_free, _ = torch.accelerator.get_memory_info(worker.device)
        allocated = torch.accelerator.memory_allocated(worker.device)
        reserved = torch.accelerator.memory_reserved(worker.device)
        workload_samples = {}
        for sample in samples:
            key = (
                sample["phase"],
                math.ceil(math.log2(max(1, sample["batch"]))),
                math.ceil(math.log2(max(1, sample["context"]))),
                math.ceil(math.log2(max(1, sample["tokens"]))),
                sample["layers"],
            )
            workload_samples[key] = sample
        result = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "gpu_uuid": str(properties.uuid),
            "gpu_name": properties.name,
            "device_index": worker.device.index,
            "stage": get_pp_group().rank_in_group,
            "sample_time": time.time(),
            "steps": self.steps,
            "timing_samples": len(samples),
            "timing_dropped": self.dropped,
            "stage_gpu_ms_mean": (
                sum(s["gpu_ms"] for s in samples) / len(samples) if samples else None
            ),
            "stage_last": samples[-1] if samples else None,
            "batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "dtype": str(worker.model_config.dtype).removeprefix("torch."),
            "compute_timing_scope": "forward_after_pp_receive"
            if worker.use_v2_model_runner
            else "runner",
            "workload_samples": sorted(
                workload_samples.values(), key=lambda s: s["sequence"]
            )[-48:],
            "memory_budget_bytes": min(
                int(total * worker.vllm_config.cache_config.gpu_memory_utilization),
                device_free + reserved,
            ),
            "weight_bytes_per_layer": (
                sum(
                    t.numel() * t.element_size()
                    for t in decoder.layers[decoder.start_layer].parameters()
                )
                if decoder is not None
                else 0
            ),
            "num_blocks": config.num_blocks,
            "block_size": config.kv_cache_groups[0].kv_cache_spec.block_size,
            "block_cap": worker.vllm_config.cache_config.num_gpu_blocks_override,
            "stack_size": envs.VLLM_PP_RECONFIGURE_STACK_SIZE,
            "kv_budget_bytes": worker.vllm_config.cache_config.kv_cache_memory_bytes,
            "kv_payload_bytes_per_layer_block": config.kv_cache_groups[
                0
            ].kv_cache_spec.page_size_bytes,
            "layer_range": [
                getattr(decoder, "start_layer", None),
                getattr(decoder, "end_layer", None),
            ],
            "multiprocessors": properties.multi_processor_count,
            "total_memory_bytes": total,
            **memory_metrics(allocated, reserved, capacity, 0, total),
        }
        try:
            nvml, handle = self.nvml
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            result.update(
                gpu_utilization_percent=util.gpu,
                memory_bandwidth_utilization_percent=util.memory,
                sm_clock_mhz=nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM),
                max_sm_clock_mhz=nvml.nvmlDeviceGetMaxClockInfo(
                    handle, nvml.NVML_CLOCK_SM
                ),
                memory_bandwidth_bytes_per_second=(
                    2
                    * nvml.nvmlDeviceGetMaxClockInfo(handle, nvml.NVML_CLOCK_MEM)
                    * 1e6
                    * nvml.nvmlDeviceGetMemoryBusWidth(handle)
                    / 8
                ),
            )
        except Exception as exc:
            result["nvml_error"] = str(exc)
        return result

    @cached_property
    def nvml(self):
        from vllm.utils.import_utils import import_pynvml

        nvml = import_pynvml()
        nvml.nvmlInit()
        properties = torch.cuda.get_device_properties()
        return nvml, nvml.nvmlDeviceGetHandleByUUID(f"GPU-{properties.uuid}")
