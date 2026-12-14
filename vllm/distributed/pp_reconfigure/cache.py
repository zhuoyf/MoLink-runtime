# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Address-based KV storage in independently reclaimable layer-group slabs."""

import math
from dataclasses import dataclass

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import FullAttentionSpec

logger = init_logger(__name__)


@dataclass(frozen=True)
class KVSlabLayout:
    stack_bytes: int

    @property
    def slab_bytes(self):
        # Requests below 10 MiB share split 20 MiB CUDA allocator segments.
        return max(10 << 20, cdiv(self.stack_bytes, 2 << 20) * (2 << 20))

    @property
    def slots_per_slab(self):
        return self.slab_bytes // self.stack_bytes

    def physical_bytes(self, blocks, groups):
        return cdiv(blocks, self.slots_per_slab) * groups * self.slab_bytes

    def block_capacity(self, budget, groups):
        return max(0, budget // (groups * self.slab_bytes)) * self.slots_per_slab


def allocator_reusable_bytes(stats):
    return max(
        0,
        stats["reserved_bytes.all.current"]
        - stats["active_bytes.all.current"]
        - stats["inactive_split_bytes.all.current"],
    )


class StackedKVCache:
    """Each slab packs multiple blocks for one layer group."""

    def __init__(self, names, spec, num_blocks, device, stack_factor=2):
        if type(spec) is not FullAttentionSpec or spec.kv_quant_mode != 0:
            raise ValueError(
                "Online migration requires uniform, unquantized full attention"
            )
        indices = [int(name.split(".")[2]) for name in names]
        if (
            stack_factor < 1
            or len(names) % stack_factor
            or indices != list(range(indices[0], indices[0] + len(indices)))
            or indices[0] % stack_factor
        ):
            raise ValueError(
                "Online migration layer ranges must align to the stacking factor"
            )
        self.names = names
        self.locations = {name: index for index, name in enumerate(names)}
        self.spec = spec
        self.device = torch.device(device)
        self.stack_factor = stack_factor
        self.shape = (spec.num_kv_heads, spec.block_size, 2 * spec.head_size)
        self.page_bytes = math.prod(self.shape) * spec.dtype.itemsize
        self.layout = KVSlabLayout(stack_factor * spec.page_size_bytes)
        self.slabs: dict[int, list[torch.Tensor]] = {
            group: [] for group in range(len(names) // stack_factor)
        }
        self.block_slots: dict[int, int] = {}
        self._blocks: list[int] = []
        self.handles = {}
        self.key_value_views: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name in names:
            handle = torch.zeros(num_blocks, dtype=torch.int64, device=device)
            handle._pp_reconfigure = (self, name)
            self.handles[name] = handle
        self.add_blocks(range(num_blocks))

    def add_blocks(self, block_ids):
        block_ids = list(block_ids)
        if len(set(block_ids)) != len(block_ids) or any(
            block_id in self.block_slots for block_id in block_ids
        ):
            raise ValueError("KV block already allocated")
        slots_per_slab = self.layout.slots_per_slab
        start = len(self._blocks)
        end = start + len(block_ids)
        needed = cdiv(end, slots_per_slab) - cdiv(start, slots_per_slab)
        new_slabs = {
            group: [
                torch.zeros(
                    self.layout.slab_bytes, dtype=torch.uint8, device=self.device
                )
                for _ in range(needed)
            ]
            for group in self.slabs
        }
        slab, offset = divmod(start, slots_per_slab)
        for group, slabs in self.slabs.items():
            if offset and block_ids:
                first = offset * self.layout.stack_bytes
                last = min(slots_per_slab, offset + len(block_ids))
                slabs[slab][first : last * self.layout.stack_bytes].zero_()
            slabs.extend(new_slabs[group])
        self._blocks.extend(block_ids)
        self.block_slots.update(zip(block_ids, range(start, end)))
        self._refresh_addresses()

    def remove_blocks(self, block_ids):
        block_ids = set(block_ids)
        if 0 in block_ids or not block_ids <= self.block_slots.keys():
            raise ValueError("cannot release null or absent KV blocks")
        # Fill holes from the tail while the caller holds all KV readers quiescent.
        keep = len(self._blocks) - len(block_ids)
        tail = (block for block in self._blocks[keep:] if block not in block_ids)
        copied = False
        for block_id in block_ids:
            slot = self.block_slots.pop(block_id)
            if slot < keep:
                moved = next(tail)
                for slabs in self.slabs.values():
                    self._stack(slabs, slot).copy_(
                        self._stack(slabs, self.block_slots[moved])
                    )
                self.block_slots[moved] = slot
                self._blocks[slot] = moved
                if moved == 0:
                    self.key_value_views.clear()
                copied = True
        # Slabs may have been allocated on a different stream during migration.
        if copied and self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        del self._blocks[keep:]
        for slabs in self.slabs.values():
            del slabs[cdiv(keep, self.layout.slots_per_slab) :]
        self._refresh_addresses()

    def _stack(self, slabs, slot):
        slab, offset = divmod(slot, self.layout.slots_per_slab)
        start = offset * self.layout.stack_bytes
        return slabs[slab][start : start + self.layout.stack_bytes]

    def zero_blocks(self, block_ids):
        for block_id in block_ids:
            slot = self.block_slots[block_id]
            for slabs in self.slabs.values():
                self._stack(slabs, slot).zero_()

    def block(self, name, block_id):
        group, layer = divmod(self.locations[name], self.stack_factor)
        stack = self._stack(self.slabs[group], self.block_slots[block_id])
        start = layer * self.spec.page_size_bytes
        return (
            stack[start : start + self.page_bytes]
            .view(self.spec.dtype)
            .view(self.shape)
        )

    def _refresh_addresses(self):
        capacity = max(self.block_slots, default=0) + 1
        slots = [
            divmod(slot, self.layout.slots_per_slab)
            for slot in range(len(self._blocks))
        ]
        for name in self.names:
            handle = self.handles[name]
            if handle.numel() < capacity:
                handle.resize_(capacity)
            addresses = [0] * handle.numel()
            group, layer = divmod(self.locations[name], self.stack_factor)
            offset = layer * self.spec.page_size_bytes
            bases = [slab.data_ptr() + offset for slab in self.slabs[group]]
            for block_id, (slab, slot) in zip(self._blocks, slots):
                addresses[block_id] = bases[slab] + slot * self.layout.stack_bytes
            handle.copy_(torch.tensor(addresses, dtype=torch.int64, device=self.device))

    def key_value(self, name):
        # Only strides/shape and the base pointers are used in address mode.
        if name not in self.key_value_views:
            view = self.block(name, 0).unsqueeze(0).transpose(1, 2)
            self.key_value_views[name] = view.split(self.spec.head_size, dim=-1)
        return self.key_value_views[name]

    @property
    def allocated_bytes(self):
        return self.layout.physical_bytes(len(self.block_slots), len(self.slabs))

    @property
    def logical_bytes(self):
        return (
            len(self.block_slots)
            * len(self.slabs)
            * self.stack_factor
            * self.page_bytes
        )

    def retire_layers(self, names):
        names = set(names) & self.handles.keys()
        groups = {self.locations[name] // self.stack_factor for name in names}
        if any(
            name not in names and self.locations[name] // self.stack_factor in groups
            for name in self.names
        ):
            raise ValueError("cannot release part of a layer stack")
        for group in groups:
            del self.slabs[group]
        self.names = [name for name in self.names if name not in names]
        for name in names:
            del self.handles[name]
            self.key_value_views.pop(name, None)


def allocate_stacked_cache(config, device, kernel_block_sizes):
    if len(config.kv_cache_groups) != 1:
        raise ValueError("Online migration requires a single full-attention KV group")
    group = config.kv_cache_groups[0]
    if kernel_block_sizes != [group.kv_cache_spec.block_size]:
        raise ValueError(
            "Online migration requires matching kernel and scheduler block sizes"
        )
    pool = StackedKVCache(
        group.layer_names,
        group.kv_cache_spec,
        config.num_blocks,
        device,
        envs.VLLM_PP_RECONFIGURE_STACK_SIZE,
    )
    logger.info(
        "MoLink KV slabs: blocks=%d, logical_bytes=%d, physical_bytes=%d",
        config.num_blocks,
        pool.logical_bytes,
        pool.allocated_bytes,
    )
    return pool.handles
