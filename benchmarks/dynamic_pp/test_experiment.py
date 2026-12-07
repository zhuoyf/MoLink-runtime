# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for candidate completeness, resumption and the trace measurement."""

import argparse
import asyncio
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from benchmarks.dynamic_pp.cross_host_bandwidth import (
    choose_settings,
    clock_settings,
    run_cell_grid,
)
from benchmarks.dynamic_pp.cross_host_profile import matches_shape
from benchmarks.dynamic_pp.cross_host_report import (
    exact_transformer_report,
    serving_report,
)
from benchmarks.dynamic_pp.oracle_analysis import analysis, rows_from
from benchmarks.dynamic_pp.partition_search import has_result, start_attempt, write_json
from benchmarks.dynamic_pp.pipeline_probe import compute_bubbles
from benchmarks.dynamic_pp.workload_trace import Phase, make_open_trace, measure_trace


def test_exact_decode_calibration_requires_the_actual_batch_and_context():
    work = {"phase": "decode", "batch": 64, "context": 3072, "output": 32}
    sample = {"phase": "decode", "batch": 32, "decode": 32, "context": 3072}
    assert matches_shape(sample, work)
    assert not matches_shape(sample, work, exact=True)
    full = {**sample, "batch": 64, "decode": 64}
    assert matches_shape(full, work, exact=True)
    assert not matches_shape({**full, "context": 3073}, work, exact=True)


def test_exact_transformer_report_keeps_source_and_missing_shape(tmp_path):
    base = tmp_path / "calibration" / "H2" / "transformer.json"
    exact = tmp_path / "calibration-exact" / "H2" / "decode" / "transformer.json"
    prefill = {
        "workload": {"phase": "prefill", "context": 128, "batch": 1},
        "status": "ok",
        "ratio": 1.05,
        "ranks": [{"mean_ms": 1.05}, {"mean_ms": 1.0}],
    }
    decode = {
        "workload": {"phase": "decode", "context": 3072, "batch": 64},
        "status": "missing_shape",
    }
    for path, rows in ((base, [prefill, decode]), (exact, [decode])):
        path.parent.mkdir(parents=True)
        write_json(path, rows)
    exact_transformer_report(tmp_path, {"H2": {}, "H3": {"equivalent_to": "H2"}})
    with (tmp_path / "transformer_exact.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["environment"], r["phase"], r["status"]) for r in rows] == [
        ("H2", "prefill", "ok"),
        ("H2", "decode", "missing_shape"),
        ("H3", "prefill", "ok"),
        ("H3", "decode", "missing_shape"),
    ]
    assert all(r["source_environment"] == "H2" for r in rows)
    assert all((tmp_path / r["source_json"]) == exact for r in rows[1::2])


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


def test_resume_recovers_a_missing_trace_without_repeating_throughput(tmp_path):
    args = argparse.Namespace(
        resource_setting={}, resources=(), revision="test", retry_failed=True
    )
    cell = tmp_path / "b16-W1-r0"
    first = start_attempt(cell)
    write_json(first / "result.json", {"status": "ok"})
    with (
        patch(
            "benchmarks.dynamic_pp.cross_host_bandwidth.has_result", return_value=True
        ),
        patch("benchmarks.dynamic_pp.cross_host_bandwidth.run_cell") as run,
    ):
        run_cell_grid(args, ("W1",), (16,), tmp_path, 60, 1)
        run.assert_called_once()
        assert not run.call_args.kwargs["measure_needed"]
        write_json(
            start_attempt(cell) / "diagnostics.json",
            {"stage_timings": [{"mean_ms": 1}], "timeline": {"kernels": 5}},
        )
        run.reset_mock()
        run_cell_grid(args, ("W1",), (16,), tmp_path, 60, 1)
        run.assert_not_called()


def test_cross_host_oracle_distinguishes_loads_with_the_same_prompt_length():
    rows = []
    for boundary, rates in ((10, (120, 70)), (12, (60, 130))):
        for name, concurrency, rate in zip(("W1", "W2"), (8, 32), rates):
            rows.append(
                {
                    "config": {
                        "name": name,
                        "input_len": 128,
                        "repeat": 0,
                        "mode": "molink-static",
                        "boundary": boundary,
                        "concurrency": concurrency,
                    },
                    "status": "ok",
                    "metrics": {"output_tokens_per_s": rate},
                }
            )
    result = analysis(
        rows,
        ("W1", "W2"),
        {"W1": 0.50, "W2": 0.50},
        None,
        1,
        workload_key="name",
        expected_boundaries=(8, 10, 12),
    )
    assert result["best_per_workload"] == {"W1": 10, "W2": 12}
    assert result["missing"] == [(8, "W1"), (8, "W2")]
    assert result["oracle_static"] == 95
    assert result["oracle_dynamic"] == 125


def test_serving_matrix_leaves_missing_repetitions_blank(tmp_path):
    source = tmp_path / "serving"
    for boundary, repeat, rate in ((8, 0, 200), (10, 0, 90), (10, 1, 110)):
        trial = start_attempt(source / f"b{boundary}-W1-r{repeat}")
        write_json(
            trial / "result.json",
            {
                "config": {
                    "boundary": boundary,
                    "concurrency": 8,
                    "fixed_blocks": 4096,
                    "input_len": 128,
                    "mode": "molink-static",
                    "name": "W1",
                    "output_len": 256,
                    "repeat": repeat,
                },
                "metrics": {"output_tokens_per_s": rate},
                "status": "ok",
            },
        )
    diagnostic = start_attempt(source / "b10-W1-r1") / "diagnostics.json"
    write_json(
        diagnostic,
        {
            "stage_timings": [{"mean_ms": 0.5}, {"mean_ms": 1}],
            "actual_step_shapes": [
                {
                    "sequence": 7,
                    "phase": "mixed",
                    "prefill": 128,
                    "decode": 8,
                    "batch": 9,
                    "context": 120,
                    "used_blocks": 12,
                    "gpu_ms": 0.5,
                    "clocks": [2700, 10501],
                }
            ],
        },
    )
    out = tmp_path / "report"
    with patch("benchmarks.dynamic_pp.cross_host_report.plot") as plot:
        serving_report(source, {"primary": ("W1",)}, 2, (8, 10, 12), output_dir=out)
        assert plot.call_args.args[-1] == [8, 10, 12]
    with (out / "throughput_matrix.csv").open() as stream:
        assert list(csv.DictReader(stream)) == [
            {"partition": "8/24", "W1": ""},
            {"partition": "10/22", "W1": "100.0"},
            {"partition": "12/20", "W1": ""},
        ]
    with (out / "step_shapes.csv").open() as stream:
        (step,) = csv.DictReader(stream)
    assert (out / step["diagnostics_json"]).resolve() == diagnostic
    assert (step["partition"], step["repeat"]) == ("10/22", "1")
    assert (step["prefill_tokens"], step["decode_tokens"]) == ("128", "8")


def test_targets_use_measured_copy_rates_and_keep_the_same_reservation():
    rates = {0: 1000, 0.25: 810, 0.5: 715, 0.75: 548, 1.0: 409}
    settings = choose_settings(rates, clients=4)
    assert [row["duty"] for row in settings.values()] == [0, 0.5, 0.75, 1.0]
    assert {row["clients"] for row in settings.values()} == {4}
    assert settings["H3"]["pilot_ratio"] == 0.409


def test_clock_targets_reuse_actual_clock_bins_without_weakening_gemm(tmp_path):
    for request, loaded, copy, gemm in (
        (0, 10501, 940, 100),
        (7350, 10251, 910, 90),
        (5001, 5001, 455, 85),
        (3150, 5001, 455, 86),
        (810, 810, 61, 18),
    ):
        write_json(
            tmp_path / f"mhz-{request}.json",
            {
                "bandwidth": [
                    {"operation": "copy", "gb_s": copy, "gpu": {"clocks.mem": loaded}}
                ],
                "gemm": [{"m": 512, "k": 4096, "n": 4096, "tflops": gemm}],
            },
        )
    choices = clock_settings(tmp_path)
    assert choices["H2"]["memory_clock_mhz"] == 5001
    assert choices["H3"]["equivalent_to"] == "H2"
    assert choices["H3"]["pilot_ratio"] == 455 / 940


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
