# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Untrusted SCX attention using MoLink's paged Triton kernel and KV slabs."""

from itertools import accumulate
from typing import cast

import torch

from vllm.distributed.pp_reconfigure.cache import KVSlabLayout, StackedKVCache
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.triton_attn import (
    MIN_LAUNCH_GRID_SIZE_2D,
    NUM_PAR_SOFTMAX_SEGMENTS,
    TritonAttentionImpl,
    TritonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec

from .protocol import Layout, Step


class CloudAttention:
    """One engine's encoded KV, indexed by global layer and logical block."""

    def __init__(self, layout: Layout, max_kv_bytes: int, device: torch.device):
        self.layout = layout
        self.device = device
        spec = FullAttentionSpec(
            block_size=layout.block_size,
            num_kv_heads=layout.kv_heads,
            head_size=layout.head_dim,
            dtype=layout.torch_dtype,
        )
        stack = 2 if layout.layers % 2 == 0 else 1
        self.capacity = KVSlabLayout(stack * spec.page_size_bytes).block_capacity(
            max_kv_bytes, layout.layers // stack
        )
        if layout.blocks > self.capacity:
            raise ValueError("SCX cloud KV budget is too small for this edge")
        self.names = [f"model.layers.{i}.self_attn.attn" for i in range(layout.layers)]
        self.pool = StackedKVCache(self.names, spec, layout.blocks, device, stack)
        self.kernel = TritonAttentionImpl(
            layout.q_heads,
            layout.head_dim,
            layout.head_dim**-0.5,
            layout.kv_heads,
            None,
            None,
            "auto",
        )
        scale = torch.ones((), dtype=torch.float32, device=device)
        self.scales = torch.nn.Module()
        self.scales.register_buffer("_k_scale", scale)
        self.scales.register_buffer("_v_scale", scale)
        self.threshold = MIN_LAUNCH_GRID_SIZE_2D // layout.kv_heads
        shape = (self.threshold, layout.q_heads, NUM_PAR_SOFTMAX_SEGMENTS)
        self.partial = torch.empty(
            (*shape, layout.head_dim), device=device, dtype=torch.float32
        )
        self.maxima = torch.empty(shape, device=device, dtype=torch.float32)
        self.sums = torch.empty_like(self.maxima)

    def metadata(self, step: Step) -> TritonAttentionMetadata:
        step.validate(self.layout)
        needed = max(map(max, step.blocks)) + 1
        if needed > self.capacity:
            raise ValueError("SCX cloud KV budget exceeded")
        # Edge shrink can leave holes. Preserve logical addresses while the
        # scheduler recycles pages or grows its high-water mark.
        if needed > len(self.pool.block_slots):
            self.pool.add_blocks(range(len(self.pool.block_slots), needed))

        block_size = self.layout.block_size
        width = max(map(len, step.blocks))
        table = [row + [0] * (width - len(row)) for row in step.blocks]
        slots = [
            row[i // block_size] * block_size + i % block_size
            for row, q, length in zip(step.blocks, step.queries, step.lengths)
            for i in range(length - q, length)
        ]
        starts = list(accumulate(step.queries, initial=0))
        return TritonAttentionMetadata(
            num_actual_tokens=starts[-1],
            max_query_len=max(step.queries),
            query_start_loc=torch.tensor(starts, device=self.device, dtype=torch.int32),
            max_seq_len=max(step.lengths),
            seq_lens=torch.tensor(step.lengths, device=self.device, dtype=torch.int32),
            block_table=torch.tensor(table, device=self.device, dtype=torch.int32),
            slot_mapping=torch.tensor(slots, device=self.device, dtype=torch.int64),
            seq_threshold_3D=self.threshold,
            num_par_softmax_segments=NUM_PAR_SOFTMAX_SEGMENTS,
            softmax_segm_output=self.partial,
            softmax_segm_max=self.maxima,
            softmax_segm_expsum=self.sums,
            causal=True,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )

    def forward(self, index: int, qkv: torch.Tensor, metadata: TritonAttentionMetadata):
        kv = self.layout.kv_heads
        q, k, v = qkv.split((self.layout.q_heads, kv, kv), dim=1)
        cache = self.pool.handles[self.names[index]]
        # The unquantized Triton update reads only _k_scale and _v_scale.
        self.kernel.do_kv_cache_update(
            cast(AttentionLayer, self.scales), k, v, cache, metadata.slot_mapping
        )
        return self.kernel.forward(
            self.scales, q, k, v, cache, metadata, torch.empty_like(q)
        )

    def close(self):
        # The handles point back to the pool. Release a disconnected client's
        # cache immediately instead of waiting for cyclic garbage collection.
        self.pool.handles.clear()
