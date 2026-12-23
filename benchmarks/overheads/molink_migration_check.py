# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check live PP migration, greedy output and KV digests on a serving instance."""

import argparse
import asyncio
import hashlib
import json
import random

import aiohttp


async def main(args):
    specs = [
        random.Random(i).choices(range(1024, 8192), k=args.input_len)
        for i in range(args.concurrency)
    ]

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=240)
    ) as client:

        async def rpc(path, body=None, expected_status=200):
            async with client.request(
                "POST" if body else "GET", args.url + path, json=body
            ) as response:
                report = await response.json()
                assert response.status == expected_status, (
                    path,
                    response.status,
                    report,
                )
                return report

        async def text(prompt, started):
            body = dict(
                model=args.model,
                prompt=prompt,
                max_tokens=args.output_len,
                temperature=0,
                ignore_eos=True,
                stream=True,
                return_token_ids=True,
            )
            tokens = []
            done = False
            async with client.post(args.url + "/v1/completions", json=body) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b"data: "):
                        continue
                    if line.strip() == b"data: [DONE]":
                        done = True
                        break
                    for choice in json.loads(line[6:])["choices"]:
                        tokens.extend(choice.get("token_ids") or ())
                    if tokens:
                        started.set()
            assert done and len(tokens) == args.output_len
            return tokens

        async def move(boundary):
            report = await rpc(
                "/molink/reconfigure",
                dict(boundary=boundary, mode=args.mode, verify_kv=True),
            )
            assert report["status"] == "resumed" and report["boundary"] == boundary
            assert len({w["kv_digest"] for w in report["kv_verification"]}) == 1
            sender = next(
                w for w in report["load_and_transfer"] if w["stage"] == w["source"]
            )
            timings = sender["communication_host_ms"]
            transport = sender["kv_transport"]
            if args.expect_kv_transport is not None:
                assert transport == args.expect_kv_transport, timings
                assert ("mtls_send" in timings) == (transport == "mtls")
                assert ("nccl_enqueue_and_wait" in timings) == (transport == "pp")
            print(
                json.dumps(
                    {
                        "boundary": boundary,
                        "kv_transport": transport,
                        "verified_slots": report["kv_verification"][0][
                            "verified_slots"
                        ],
                        "total_ms": report["total_ms"],
                        "pause_ms": report["pause_ms"],
                        "peak_allocated_bytes": [
                            w.get("peak_allocated_bytes")
                            for w in report["load_and_transfer"]
                        ],
                        **report["metrics"],
                    }
                ),
                flush=True,
            )
            return report

        async def idle_counters():
            report = await rpc("/molink/diagnostics")
            scheduler = report["scheduler"]
            counters = {
                "generation_full_scans": scheduler["generation_full_scans"],
                "generation_payload_bytes": scheduler["generation_payload_bytes"],
            }
            for worker in report["workers"]:
                assert worker["communication_state"] == "IDLE"
                for key in (
                    "migration_mutex_acquisitions",
                    "migration_event_synchronizations",
                    "migration_handle_waits",
                    "migration_events_created",
                ):
                    counters[f"stage{worker['stage']}_{key}"] = worker[key]
            return counters

        before = await rpc("/molink/monitor")
        actual = before["num_blocks"]
        if args.resize:
            shrunk = await rpc("/molink/resize_kv", dict(num_blocks=actual * 2 // 3))
            restored = await rpc("/molink/resize_kv", dict(num_blocks=actual))
            print(
                json.dumps({"resize": [shrunk["workers"], restored["workers"]]}),
                flush=True,
            )
        await rpc("/molink/reconfigure", dict(boundary=0, mode=args.mode), 409)
        initial_idle = await idle_counters() if args.diagnostics else None
        reference = await asyncio.gather(
            *(text(prompt, asyncio.Event()) for prompt in specs)
        )
        if args.diagnostics:
            assert await idle_counters() == initial_idle
        for boundary in args.empty_boundaries:
            await move(boundary)
        for boundary in args.loaded_boundaries:
            started = [asyncio.Event() for _ in specs]
            requests = [
                asyncio.create_task(text(prompt, event))
                for prompt, event in zip(specs, started)
            ]
            await asyncio.wait_for(
                asyncio.gather(*(event.wait() for event in started)), 120
            )
            if args.gate:
                lease = await rpc(
                    "/molink/admission",
                    dict(action="open", owner="smoke", timeout=120),
                )
                assert lease["enabled"]
            try:
                report = await move(boundary)
                if args.gate:
                    assert report["snapshot"]["migration_admission_gate"]["enabled"]
            finally:
                if args.gate:
                    lease = await rpc(
                        "/molink/admission", dict(action="close", owner="smoke")
                    )
                    assert not lease["enabled"]
            assert report["metrics"]["communication_bytes"] > 0, report["metrics"]
            if args.mode != "sync":
                assert report["metrics"]["history_bytes"] > 0, report["metrics"]
            assert await asyncio.gather(*requests) == reference, boundary
        result = await rpc("/molink/monitor")
        expected = (args.empty_boundaries + args.loaded_boundaries)[-1]
        assert result["boundary"] == expected and not result["paused"]
        completed = len(specs) * (1 + len(args.loaded_boundaries))
        if args.diagnostics:
            migrated_idle = await idle_counters()
            final = await asyncio.gather(
                *(text(prompt, asyncio.Event()) for prompt in specs)
            )
            assert final == reference
            assert await idle_counters() == migrated_idle
            print(
                json.dumps({"idle_before": initial_idle, "idle_after": migrated_idle})
            )
            completed += len(specs)
        print(
            json.dumps(
                {
                    "completed": completed,
                    "boundary": expected,
                    "num_blocks": result["num_blocks"],
                    "token_digest": hashlib.sha256(
                        json.dumps(reference).encode()
                    ).hexdigest(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--mode", choices=["sync", "async", "async_no_patching"], default="async"
    )
    parser.add_argument("--expect-kv-transport", choices=["pp", "mtls"])
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--empty-boundaries", type=int, nargs="*", default=[12, 16])
    parser.add_argument("--loaded-boundaries", type=int, nargs="*", default=[20, 16])
    parser.add_argument("--resize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    if not (args.empty_boundaries or args.loaded_boundaries):
        parser.error("at least one migration boundary is required")
    asyncio.run(main(args))
