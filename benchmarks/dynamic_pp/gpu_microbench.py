# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure BF16 GEMM and effective device DRAM bandwidth on one CUDA device."""

import argparse
import datetime
import json
import os
import statistics
import subprocess
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

MS = (1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
KN = ((4096, 4096), (4096, 14336), (14336, 4096))
MIB = 1024**2


@triton.jit
def read_chunks(src, sink, BLOCK: tl.constexpr):
    index = tl.program_id(0)
    values = tl.load(src + index * BLOCK + tl.arange(0, BLOCK))
    tl.store(sink + index, tl.sum(values, 0))


def samples(operation, args):
    iterations = args.iterations
    for _ in range(iterations):
        operation()
    # Graph replay avoids device idle gaps from Python launch overhead.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            operation()
    graph.replay()
    results = []
    for _ in range(args.rounds):
        if args.rendezvous:
            key = args.barrier_round
            args.barrier_round += 1
            (args.rendezvous / f"{key}-{args.rank}").touch()
            peer = args.rendezvous / f"{key}-{1 - args.rank}"
            deadline = time.monotonic() + 90
            while not peer.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Concurrent calibration peer missed round {key}"
                    )
                time.sleep(0.005)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        results.append(start.elapsed_time(end) / iterations)
    return results


def measure(operation, args, units):
    elapsed = samples(operation, args)
    p50, p95 = np.percentile(elapsed, (50, 95))
    return {
        "samples_ms": elapsed,
        "p50_ms": p50,
        "p95_ms": p95,
        "mean_ms": statistics.fmean(elapsed),
        "stddev_ms": statistics.stdev(elapsed),
        **{unit: amount / p50 for unit, amount in units.items()},
    }


def resource_sample(uuid):
    fields = "clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.total,memory.free"
    line = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uuid,
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    return dict(zip(fields.split(","), line.split(", ")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--rendezvous", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0)
    parser.add_argument("--commit")
    parser.add_argument("--bandwidth-only", action="store_true")
    args = parser.parse_args()
    args.barrier_round = 0
    if args.rounds < 3 or args.iterations < 1 or args.output.exists():
        parser.error("use at least three rounds and a new output path")

    torch.manual_seed(args.seed)
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    prop = torch.cuda.get_device_properties(device)
    uuid = f"GPU-{prop.uuid}"
    kwargs = dict(device=device, dtype=torch.bfloat16)
    result = {
        "commit": args.commit
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "environment": args.environment,
        "config": vars(args),
        "uuid": uuid,
        "visible_sm_count": prop.multi_processor_count,
        "mps_percentage": os.getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
        "gemm": [],
        "bandwidth": [],
    }
    with torch.inference_mode():
        for k, n in () if args.bandwidth_only else KN:
            b = torch.randn(k, n, **kwargs)
            for m in MS:
                a = torch.randn(m, k, **kwargs)
                out = torch.empty(m, n, **kwargs)
                row = measure(
                    partial(torch.mm, a, b, out=out),
                    args,
                    {"tflops": 2 * m * k * n / 1e9},
                )
                row.update(m=m, k=k, n=n, gpu=resource_sample(uuid))
                result["gemm"].append(row)
        for size in (256, 512, 1024):
            count = size * MIB // 4
            src = torch.rand(count, device=device, dtype=torch.float32)
            dst = torch.empty_like(src)
            sink = torch.empty(count // 4096, device=device, dtype=src.dtype)
            for kind, operation, traffic in (
                ("read", partial(read_chunks[(sink.numel(),)], src, sink, 4096), 1),
                ("write", dst.zero_, 1),
                ("copy", partial(dst.copy_, src), 2),
            ):
                row = measure(operation, args, {"gb_s": size * MIB * traffic / 1e6})
                row.update(operation=kind, size_mib=size, gpu=resource_sample(uuid))
                result["bandwidth"].append(row)
            assert torch.equal(src[:4096], dst[:4096])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, default=str, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
