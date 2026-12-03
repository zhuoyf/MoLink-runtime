# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare contiguous and address-based Triton KV reads and writes."""

import argparse
import itertools
import json
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.distributed.pp_reconfigure.cache import StackedKVCache
from vllm.v1.attention.backends.triton_attn import (
    MIN_LAUNCH_GRID_SIZE_2D,
    NUM_PAR_SOFTMAX_SEGMENTS,
    TritonAttentionImpl,
    TritonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec

BLOCK = 16
HEAD = 128
QUERY_HEADS = 32


def time_calls(function, repeats):
    function()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    host_us = (time.perf_counter() - started) * 1e6 / repeats
    end.record()
    end.synchronize()
    return {"device_us": begin.elapsed_time(end) * 1000 / repeats, "host_us": host_us}


@torch.inference_mode()
def run_case(kv_heads, batch, context, repeats):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=kv_heads, head_size=HEAD, dtype=dtype
    )
    blocks_per_request = context // BLOCK
    blocks = batch * blocks_per_request + 1
    table = (torch.randperm(blocks - 1, dtype=torch.int32, device=device) + 1).view(
        batch, blocks_per_request
    )
    native = torch.zeros(
        (blocks, kv_heads, BLOCK, 2 * HEAD), device=device, dtype=dtype
    )
    names = [f"model.layers.{i}.self_attn.attn" for i in range(2)]
    pool = StackedKVCache(names, spec, blocks, device)
    handle = pool.handles[names[0]]
    attention = TritonAttentionImpl(
        QUERY_HEADS, HEAD, HEAD**-0.5, kv_heads, None, None, "auto"
    )
    scale = torch.ones((), device=device)
    layer = SimpleNamespace(_k_scale=scale, _v_scale=scale)
    threshold = MIN_LAUNCH_GRID_SIZE_2D // kv_heads
    segments = NUM_PAR_SOFTMAX_SEGMENTS
    partial_shape = (threshold, QUERY_HEADS, segments)
    partial_output = torch.empty((*partial_shape, HEAD), device=device)
    partial_max = torch.empty(partial_shape, device=device)
    partial_expsum = torch.empty_like(partial_max)
    seq_lens = torch.full((batch,), context, dtype=torch.int32, device=device)

    for phase in ("decode", "prefill", "mixed"):
        if phase == "mixed" and batch == 1:
            continue
        lengths = [
            1 if phase == "decode" or (phase == "mixed" and i % 2 == 0) else 128
            for i in range(batch)
        ]
        starts = list(itertools.accumulate(lengths, initial=0))
        positions = [
            torch.arange(context - length, context, device=device) for length in lengths
        ]
        slots = torch.cat(
            [
                table[i, pos // BLOCK] * BLOCK + pos % BLOCK
                for i, pos in enumerate(positions)
            ]
        )
        count = starts[-1]
        query = torch.randn((count, QUERY_HEADS, HEAD), device=device, dtype=dtype)
        key = torch.randn((count, kv_heads, HEAD), device=device, dtype=dtype)
        value = torch.randn_like(key)
        metadata = TritonAttentionMetadata(
            num_actual_tokens=count,
            max_query_len=max(lengths),
            query_start_loc=torch.tensor(starts, dtype=torch.int32, device=device),
            max_seq_len=context,
            seq_lens=seq_lens,
            block_table=table,
            slot_mapping=slots,
            seq_threshold_3D=threshold,
            num_par_softmax_segments=segments,
            softmax_segm_output=partial_output,
            softmax_segm_max=partial_max,
            softmax_segm_expsum=partial_expsum,
            causal=True,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )
        row = dict(kv_heads=kv_heads, batch=batch, context=context, phase=phase)
        outputs = []
        for name, cache in (("contiguous", native), ("addressed", handle)):
            output = torch.empty_like(query)
            write = time_calls(
                partial(attention.do_kv_cache_update, layer, key, value, cache, slots),
                repeats,
            )
            read = time_calls(
                partial(
                    attention.forward, layer, query, key, value, cache, metadata, output
                ),
                repeats,
            )
            outputs.append(output)
            row[name] = dict(write=write, read=read)
        torch.testing.assert_close(outputs[0], outputs[1])
        yield row
    pool.handles.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.manual_seed(1234)
    shapes = itertools.product((32, 8), (1, 8, 16, 32, 64), (128, 1024, 2048, 4096))
    with args.out.open("w") as stream:
        for heads, batch, context in shapes:
            for row in run_case(heads, batch, context, args.repeats):
                print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    main()
