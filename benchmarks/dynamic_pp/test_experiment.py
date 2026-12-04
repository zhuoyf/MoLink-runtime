# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for candidate completeness, resumption and the trace measurement."""

import argparse
import asyncio
import tempfile
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from benchmarks.dynamic_pp.oracle_analysis import analysis, rows_from
from benchmarks.dynamic_pp.partition_search import has_result, start_attempt, write_json
from benchmarks.dynamic_pp.pipeline_probe import compute_bubbles
from benchmarks.dynamic_pp.workload_trace import Phase, make_open_trace, measure_trace


def test_oracle_uses_a_single_complete_static_boundary():
    def cell(boundary, workload, rate, status="ok"):
        return {
            "config": {
                "boundary": boundary,
                "input_len": workload,
                "repeat": 0,
                "mode": "molink-static",
                "concurrency": 16,
            },
            "status": status,
            "metrics": {"output_tokens_per_s": rate},
        }

    rows = [
        cell(12, 128, 100),
        cell(12, 2048, 50),
        cell(20, 128, 60),
        cell(20, 2048, 100),
        cell(24, 128, 200),
        cell(24, 2048, 0, "failed"),
    ]
    result = analysis(rows, (128, 2048), {128: 0.5, 2048: 0.5}, 16, 1)
    assert result["oracle_static_boundary"] == 20
    assert result["feasible_boundaries"] == [12, 20]
    assert result["oracle_static"] == 80
    assert result["oracle_dynamic"] == 100
    assert result["oracle_gain"] == 0.25


def test_resume_preserves_failed_attempt_and_uses_success():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        cell = root / "cell"
        config = {"key": "repeat"}
        for status in ("failed", "ok", "interrupted"):
            write_json(
                start_attempt(cell) / "result.json",
                {"config": config, "status": status},
            )
        assert has_result(cell, config, retry_failed=True)
        assert len(list(cell.glob("*/result.json"))) == 3
        assert next(rows_from(root))["status"] == "ok"


def test_pipeline_timeline_unions_overlapping_cuda_kernels():
    result = compute_bubbles(
        [
            [(0, 50, "compute"), (40, 60, "compute"), (60, 100, "nccl")],
            [(0, 20, "nccl"), (40, 100, "compute")],
        ]
    )
    assert (
        result["kernel_idle_fraction"] == [0, 0.2]
        or abs(result["kernel_idle_fraction"][1] - 0.2) < 1e-12
    )
    assert result["pipeline_compute_bubble_fraction"] == 0.4


def test_trace_keeps_arrival_and_completion_phase_distinct():
    async def run():
        app = web.Application()

        async def metrics(_request):
            return web.Response(
                text=(
                    "vllm:num_requests_running 1\n"
                    "vllm:num_requests_waiting 0\n"
                    "vllm:prompt_tokens_total 10\n"
                    "vllm:num_preemptions_total 0\n"
                )
            )

        async def completion(request):
            assert len((await request.json())["prompt"]) == 128
            await asyncio.sleep(0.2)
            return web.Response(
                text='data: {"choices":[{"token_ids":[1]}]}\n\ndata: [DONE]\n\n'
            )

        async def gpu():
            return []

        app.router.add_get("/metrics", metrics)
        app.router.add_post("/v1/completions", completion)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = runner.addresses[0][1]
            args = argparse.Namespace(
                url=f"http://127.0.0.1:{port}",
                seed=10,
                model="fake",
                warmup=0.02,
                output_len=1,
                request_timeout=2,
                slo_ttft_ms=1500,
                slo_tpot_ms=100,
            )
            phases = [Phase(0.12, 1), Phase(0.5, 0)]
            arrivals = [{"at": 0.02, "input_len": 128, "seed": 1}]
            assert list(make_open_trace(phases, 1, 10, 0)) == list(
                make_open_trace(phases, 1, 10, 0)
            )
            with patch("benchmarks.dynamic_pp.workload_trace.gpu_sample", gpu):
                result = await measure_trace(args, phases, arrivals)
            assert result["phases"][0]["offered_requests"] == 1
            assert result["phases"][0]["unfinished_at_cutoff"] == 1
            assert result["phases"][0]["output_tokens"] == 0
            assert result["phases"][1]["output_tokens"] == 1
            assert result["summary"]["failed_requests"] == 0
        finally:
            await runner.cleanup()

    asyncio.run(run())


if __name__ == "__main__":
    test_oracle_uses_a_single_complete_static_boundary()
    test_resume_preserves_failed_attempt_and_uses_success()
    test_pipeline_timeline_unions_overlapping_cuda_kernels()
    test_trace_keeps_arrival_and_completion_phase_distinct()
    print("4 experiment checks passed")
