# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Simulate steady DRAM contention on device 0 with a duty-cycled copy stream."""

import argparse
import json
import time
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def copy_chunks(src, dst, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offsets, tl.load(src + offsets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duty", type=float, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.duty < 1:
        parser.error("Duty cycle must be in (0, 1)")
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    source = torch.rand(64 << 20, device="cuda")
    target = torch.empty_like(source)
    copy = copy_chunks[(source.numel() // 4096,)]
    copy(source, target, 4096)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            copy(source, target, 4096)
    graph.replay()
    torch.cuda.synchronize()
    with args.ready.open("x") as ready:
        json.dump({"uuid": str(prop.uuid), "sm": prop.multi_processor_count}, ready)
    while True:
        started = time.monotonic()
        graph.replay()
        torch.cuda.synchronize()
        work = time.monotonic() - started
        time.sleep(work * (1 / args.duty - 1))


if __name__ == "__main__":
    main()
