# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record or compare greedy MoLink completions from identical, public inputs."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from pathlib import Path

import aiohttp

PROMPTS = [
    "The capital of France is",
    "The first five prime numbers are",
    "请用中文简要解释什么是机器学习。",
    "def fibonacci(n):\n    ",
    [1],
    [42] * 33,
    random.Random(7).choices(range(1024, 8192), k=129),
    random.Random(8).choices(range(1024, 8192), k=257),
]


async def evaluate(args):
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600)
    ) as client:
        async with client.get(args.url + "/molink/security") as response:
            response.raise_for_status()
            security = await response.json()
        expected_mode = "plain" if args.record else "scx"
        if security["mode"] != expected_mode:
            raise ValueError(f"Expected {expected_mode} server, got {security['mode']}")

        async def complete(prompt):
            body = dict(
                model=args.model,
                prompt=prompt,
                temperature=0,
                max_tokens=args.output_len,
                ignore_eos=True,
                return_token_ids=True,
                logprobs=1,
            )
            async with client.post(args.url + "/v1/completions", json=body) as response:
                response.raise_for_status()
                choice = (await response.json())["choices"][0]
            tokens = choice["token_ids"]
            scores = choice["logprobs"]["token_logprobs"]
            if (
                len(tokens) != args.output_len
                or len(scores) != len(tokens)
                or not all(map(math.isfinite, scores))
            ):
                raise RuntimeError("Incomplete or non-finite generation")
            return {"tokens": tokens, "logprobs": scores}

        await complete(PROMPTS[0])  # warm up
        start = time.monotonic()
        outputs = await asyncio.gather(*(complete(p) for p in PROMPTS))
        elapsed = time.monotonic() - start

    spec = dict(
        model=args.model,
        tokens=args.output_len,
        prompts_sha256=hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest(),
    )
    result = dict(
        security=security,
        requests=len(outputs),
        tokens=len(outputs) * args.output_len,
        seconds=round(elapsed, 3),
    )
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("x") as stream:
            json.dump(dict(spec=spec, outputs=outputs), stream)
    else:
        reference = json.loads(args.compare.read_text())
        if reference["spec"] != spec:
            raise ValueError("Baseline model, prompts or token count differs")
        pairs = list(zip(outputs, reference["outputs"], strict=True))
        mismatches = [
            (i, j)
            for i, (actual, expected) in enumerate(pairs)
            for j, (a, b) in enumerate(
                zip(actual["tokens"], expected["tokens"], strict=True)
            )
            if a != b
        ]
        if mismatches:
            raise RuntimeError(
                f"{len(mismatches)} different token IDs. First (prompt, offset) "
                f"{mismatches[0]}"
            )
        result["matching_tokens"] = result["tokens"]
        result["max_logprob_delta"] = max(
            abs(a - b)
            for actual, expected in pairs
            for a, b in zip(actual["logprobs"], expected["logprobs"], strict=True)
        )
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-len", type=int, default=32)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--record", type=Path)
    target.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.output_len <= 0:
        parser.error("--output-len must be positive")
    if args.record and args.record.exists():
        parser.error("Baseline already exists. Choose a new --record path.")
    asyncio.run(evaluate(args))
