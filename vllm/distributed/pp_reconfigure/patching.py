# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online migration: dirty-slot draining and immutable bounded KV patches."""

import functools
import threading

import numpy as np
import torch

from vllm.distributed.pp_reconfigure.communication import (
    count_migration,
    record_pending,
    synchronize_pending,
)
from vllm.triton_utils import tl, triton


def live_step(operation):
    @functools.wraps(operation)
    def call(worker, scheduler_output):
        live = getattr(worker, "_pp_reconfigure", None)
        if live is None or not live.active:
            return operation(worker, scheduler_output)
        with live.cache_lock:
            live.before_step(scheduler_output)
            if live.gathered is not None:
                torch.cuda.current_stream(worker.device).wait_event(live.gathered)
            result = operation(worker, scheduler_output)
            live.after_step(scheduler_output)
            return result

    return call


def live_sampling(operation):
    @functools.wraps(operation)
    def call(worker, *args, **kwargs):
        live = getattr(worker, "_pp_reconfigure", None)
        if live is None or live.channel.group.pp_reconfigure_mutex is None:
            return operation(worker, *args, **kwargs)
        with live.channel.mutex:
            group = live.channel.group
            count_migration(group, "migration_mutex_acquisitions")
            synchronize_pending(group)
            result = operation(worker, *args, **kwargs)
            if handler := worker.model_runner.pp_handler:
                record_pending(group, handler.broadcast_stream)
            return result

    return call


class DirtyBitmap:
    def __init__(self, num_slots):
        self.bits = np.zeros(num_slots, dtype=np.bool_)
        self.lock = threading.Lock()
        self.scheduled = 0

    def mark_ranges(self, ranges, advance=True):
        with self.lock:
            for first, end in ranges:
                if not 0 <= first < end <= len(self.bits):
                    raise ValueError("dirty slot outside the KV allocation")
                self.bits[first:end] = True
                if advance:
                    self.scheduled += end - first

    def drain(self):
        with self.lock:
            slots = np.flatnonzero(self.bits).tolist()
            self.bits.fill(False)
            return slots, self.scheduled


class PatchLifecycle:
    """Monotone allocation generations and FIFO patch versions per transaction."""

    def __init__(self, generations, generation_epoch):
        self.generations = list(generations)
        self.generation_epoch = generation_epoch
        self.generation_version = 0
        self.version = 0
        self.lock = threading.RLock()

    def observe(self, epoch, version, generations):
        if epoch != self.generation_epoch or version != self.generation_version + 1:
            raise ValueError("out-of-order KV allocation generation delta")
        if any(not 0 <= block < len(self.generations) for block in generations):
            raise ValueError("generation delta references an unallocated block")
        with self.lock:
            changed = []
            for block, generation in generations.items():
                if generation > self.generations[block]:
                    self.generations[block] = generation
                    changed.append(block)
            self.generation_version = version
            return changed

    def accept(self, version, generations):
        if version != self.version + 1:
            raise ValueError("out-of-order or replayed KV patch")
        valid = set()
        for block, generation in generations:
            if not 0 <= block < len(self.generations):
                raise ValueError("patch block outside KV allocation")
            if generation >= self.generations[block]:
                valid.add(block)
                self.generations[block] = generation
        self.version = version
        return valid


@triton.jit
def _copy_slots(
    addresses,
    slots,
    payload,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    SCATTER: tl.constexpr,
):
    index = tl.program_id(0)
    slot = tl.load(slots + index)
    address = tl.load(addresses + slot // BLOCK)
    base = address.to(tl.pointer_type(payload.dtype.element_ty))
    offsets = tl.arange(0, TILE)
    cache_offsets = offsets // DIM * BLOCK * DIM + slot % BLOCK * DIM + offsets % DIM
    if SCATTER:
        data = tl.load(
            payload + index * HEADS * DIM + offsets, offsets < HEADS * DIM, 0
        )
        tl.store(base + cache_offsets, data, offsets < HEADS * DIM)
    else:
        data = tl.load(base + cache_offsets, offsets < HEADS * DIM, 0)
        tl.store(payload + index * HEADS * DIM + offsets, data, offsets < HEADS * DIM)


def copy_slots(handle, slots, payload=None):
    pool, _ = handle._pp_reconfigure
    spec = pool.spec
    indices = torch.tensor(slots, dtype=torch.int64, device=pool.device)
    scatter = payload is not None
    if payload is None:
        payload = torch.empty(
            len(slots),
            spec.num_kv_heads,
            2 * spec.head_size,
            device=pool.device,
            dtype=spec.dtype,
        )
    if slots:
        _copy_slots[(len(slots),)](
            handle,
            indices,
            payload,
            spec.num_kv_heads,
            2 * spec.head_size,
            spec.block_size,
            triton.next_power_of_2(spec.num_kv_heads * 2 * spec.head_size),
            scatter,
        )
    return payload
