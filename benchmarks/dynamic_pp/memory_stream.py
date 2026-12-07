# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Simulate steady DRAM contention on device 0 with a duty-cycled copy stream."""

import argparse
import json
import signal
import time
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def copy_chunks(src, dst, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offsets, tl.load(src + offsets))


def stream(source, target, duty, ready):
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    copy = copy_chunks[(source.numel() // 4096,)]
    copy(source, target, 4096)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            copy(source, target, 4096)
    graph.replay()
    torch.cuda.synchronize()
    ready({"uuid": str(prop.uuid), "sm": prop.multi_processor_count})
    while True:
        if not duty:
            time.sleep(60)
            continue
        started = time.monotonic()
        graph.replay()
        torch.cuda.synchronize()
        work = time.monotonic() - started
        if duty < 1:
            time.sleep(work * (1 / duty - 1))


def stream_slice(source, target, duty, queue):
    stream(source, target, duty, queue.put)


def release_ready(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data) + "\n")
    temp.replace(path)


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duty", type=float, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--clients", type=int, choices=(1, 2, 4, 8), default=1)
    args = parser.parse_args()
    if not 0 <= args.duty <= 1:
        parser.error("Duty cycle must be in [0, 1]")
    torch.cuda.set_device(0)
    source = torch.rand(64 << 20, device="cuda")
    target = torch.empty_like(source)
    if args.clients == 1:
        stream(
            source,
            target,
            args.duty,
            lambda info: release_ready(args.ready, info),
        )
        return

    # Each MPS client streams a separate slice of the same two GPU allocations.
    torch.cuda.synchronize()
    context = torch.multiprocessing.get_context("spawn")
    queue = context.Queue()
    clients = [
        context.Process(target=stream_slice, args=(src, dst, args.duty, queue))
        for src, dst in zip(source.chunk(args.clients), target.chunk(args.clients))
    ]
    signal.signal(signal.SIGTERM, interrupt)
    try:
        for client in clients:
            client.start()
        samples = [queue.get(timeout=45) for _ in clients]
        release_ready(args.ready, {"clients": samples})
        while all(client.is_alive() for client in clients):
            time.sleep(0.5)
        raise RuntimeError("A background memory client exited")
    except KeyboardInterrupt:
        pass
    finally:
        for client in clients:
            if client.is_alive():
                client.terminate()
        for client in clients:
            if client.pid is not None:
                client.join()


if __name__ == "__main__":
    main()
