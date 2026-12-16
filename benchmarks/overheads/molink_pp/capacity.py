# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record the fixed KV capacity available for every legal PP boundary."""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp

from .trial import idle
from .workload import rpc

CUTS = tuple(range(2, 32, 2))


async def check(url, output):
    capacity = {}
    async with aiohttp.ClientSession() as client:
        initial = await idle(client, url)
        blocks = initial["scheduler_num_blocks"]
        if initial["boundary"] != 16 or blocks != 2048:
            raise ValueError("expect idle 16/16 with 2048 KV blocks")
        for cut in CUTS:
            if cut == 16:
                data = dict(capacity=blocks, feasible=True, reason="active")
            else:
                data = await rpc(
                    client, url, f"/molink/migration_capacity?boundary={cut}"
                )
            data["eligible"] = data["feasible"] and data["capacity"] >= blocks
            capacity[cut] = data
            print(cut, data["eligible"], data["capacity"], data["reason"])
    with output.open("x") as stream:
        json.dump(capacity, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:27410")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(check(args.url, args.output))
