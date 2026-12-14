# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-duration, closed-loop MoLink serving benchmark."""

import argparse
import asyncio
import contextlib
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp
import numpy as np
from prometheus_client.parser import text_string_to_metric_families

SERVER_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
)


async def scrape(session, url):
    async with session.get(f"{url}/metrics") as response:
        response.raise_for_status()
        body = await response.text()
    values = {}
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            if sample.name in SERVER_METRICS:
                values[sample.name] = values.get(sample.name, 0) + sample.value
    return values


async def gpu_sample(command_prefix=(), device=None):
    command = await asyncio.create_subprocess_exec(
        *command_prefix,
        "nvidia-smi",
        *(["-i", device] if device else []),
        "--query-gpu=index,utilization.gpu,clocks.sm,temperature.gpu,memory.used,"
        "clocks.mem,power.draw,utilization.memory",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        out, _ = await command.communicate()
    except asyncio.CancelledError:
        if command.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                command.kill()
        await command.communicate()
        raise
    if command.returncode:
        raise RuntimeError("nvidia-smi failed")
    columns = (
        "index",
        "utilization_pct",
        "clock_mhz",
        "temperature_c",
        "used_mib",
        "memory_clock_mhz",
        "power_w",
        "memory_utilization_pct",
    )
    return [
        dict(
            zip(
                columns,
                (float(v) if v.strip() != b"N/A" else None for v in line.split(b",")),
            )
        )
        for line in out.splitlines()
    ]


async def stream_request(session, url, body, on_tokens, *, on_ids=None):
    first = last = None
    tokens = 0
    async with session.post(f"{url}/v1/completions", json=body) as response:
        if not response.ok:
            raise RuntimeError(await response.text())
        async for line in response.content:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                if tokens == body["max_tokens"] and first is not None:
                    return first, last
                break
            message = json.loads(line[6:])
            if "error" in message:
                raise RuntimeError(message["error"])
            count = sum(len(c.get("token_ids") or ()) for c in message["choices"])
            if count:
                last = time.perf_counter()
                first = last if first is None else first
                tokens += count
                on_tokens(last, count)
                if on_ids is not None:
                    for choice in message["choices"]:
                        on_ids(choice.get("token_ids") or ())
    raise RuntimeError(f"incomplete response with {tokens} tokens")


def latency_percentiles(requests):
    return {
        key: dict(zip(("p50", "p95", "p99"), np.percentile(values, (50, 95, 99))))
        if (values := [r[key] for r in requests if key in r])
        else None
        for key in ("ttft_ms", "tpot_ms")
    }


async def measure(args, *, sample_gpu=gpu_sample):
    async def diagnostics():
        async with (
            aiohttp.ClientSession() as session,
            session.get(f"{args.url}/molink/diagnostics") as response,
        ):
            response.raise_for_status()
            return await response.json()

    diagnostics_before = await diagnostics() if args.diagnostics else None
    clock = time.perf_counter
    start = clock() + args.warmup
    end = start + args.seconds
    requests = []
    samples = []
    output_tokens = 0
    completed = 0
    good = 0
    outstanding_at_cutoff = 0
    failed = 0

    def on_tokens(now, count):
        nonlocal output_tokens
        if start <= now < end:
            output_tokens += count

    async def request_loop(session, client):
        nonlocal completed, good, outstanding_at_cutoff, failed
        rng = random.Random(args.seed + client)
        while clock() < end:
            body = {
                "model": args.model,
                "prompt": rng.choices(range(1024, 8192), k=args.input_len),
                "max_tokens": args.output_len,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "ignore_eos": True,
                "stream": True,
                "return_token_ids": True,
            }
            submitted = clock()
            if submitted >= end:
                break
            try:
                first, last = await stream_request(session, args.url, body, on_tokens)
            except (RuntimeError, aiohttp.ClientError, TimeoutError) as error:
                done = clock()
                if submitted >= start:
                    failed += 1
                    requests.append({"error": str(error), "completed_in_window": False})
                outstanding_at_cutoff += done >= end
                await asyncio.sleep(0.1)
                continue
            done = clock()
            ttft = 1000 * (first - submitted)
            tpot = 1000 * (last - first) / max(args.output_len - 1, 1)
            completed += start <= done < end
            good += start <= done < end and (
                ttft <= args.slo_ttft_ms and tpot <= args.slo_tpot_ms
            )
            outstanding_at_cutoff += done >= end
            if submitted >= start:
                requests.append(
                    {
                        "ttft_ms": ttft,
                        "tpot_ms": tpot,
                        "completed_in_window": done < end,
                    }
                )

    async def telemetry(session):
        await asyncio.sleep(max(0, start - clock()))
        before = await scrape(session, args.url)
        while clock() < end:
            now = clock()
            server, gpus = await asyncio.gather(scrape(session, args.url), sample_gpu())
            samples.append({"seconds": now - start, "server": server, "gpus": gpus})
            await asyncio.sleep(max(0, min(2, end - clock())))
        after = await scrape(session, args.url)
        return before, after

    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        asyncio.TaskGroup() as group,
    ):
        telemetry_task = group.create_task(telemetry(session))
        for client in range(args.concurrency):
            group.create_task(request_loop(session, client))

    before, after = telemetry_task.result()
    prompt_tokens = (
        after["vllm:prompt_tokens_total"] - before["vllm:prompt_tokens_total"]
    )
    return {
        "config": {k: v for k, v in vars(args).items() if k != "output"},
        "completed": completed,
        "submitted_in_window": len(requests),
        "unfinished_at_cutoff": outstanding_at_cutoff,
        "failed_requests": failed,
        "output_tokens": output_tokens,
        "prompt_tokens": prompt_tokens,
        "generation_tokens": (
            after["vllm:generation_tokens_total"]
            - before["vllm:generation_tokens_total"]
            if "vllm:generation_tokens_total" in before
            and "vllm:generation_tokens_total" in after
            else None
        ),
        "output_tokens_per_s": output_tokens / args.seconds,
        "total_tokens_per_s": (output_tokens + prompt_tokens) / args.seconds,
        "requests_per_s": completed / args.seconds,
        "slo_goodput_per_s": good / args.seconds,
        "preemptions": (
            after["vllm:num_preemptions_total"] - before["vllm:num_preemptions_total"]
        ),
        **latency_percentiles(requests),
        "mean_running": statistics.fmean(
            s["server"]["vllm:num_requests_running"] for s in samples
        ),
        "mean_waiting": statistics.fmean(
            s["server"]["vllm:num_requests_waiting"] for s in samples
        ),
        "diagnostics_before": diagnostics_before,
        "diagnostics_after": await diagnostics() if args.diagnostics else None,
        "telemetry": samples,
        "requests": requests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--warmup", type=float, default=30)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--slo-ttft-ms", type=float, required=True)
    parser.add_argument("--slo-tpot-ms", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.warmup < 0
        or min(args.seconds, args.input_len, args.output_len, args.concurrency) <= 0
    ):
        parser.error("lengths, measurement time and concurrency must be positive")
    result = asyncio.run(measure(args))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{result['output_tokens_per_s']:.1f} output tok/s, {result['completed']} done"
    )


if __name__ == "__main__":
    main()
