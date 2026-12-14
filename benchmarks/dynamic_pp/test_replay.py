# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import json
import sys
from contextlib import nullcontext
from contextvars import ContextVar
from types import SimpleNamespace

import pytest

from benchmarks.dynamic_pp import replay, workload_trace
from benchmarks.dynamic_pp.preemptible_vram import timed_release


@pytest.mark.parametrize("name,coverage", [("H12", 1.0), ("F12", 0.9)])
def test_physical_lease_and_fixed_triggers(tmp_path, monkeypatch, name, coverage):
    directory = tmp_path / "inputs"
    monkeypatch.setattr(sys, "argv", ["replay", str(directory), "--seed", "51001"])
    replay.main()
    files = (directory / f"{name}.json", directory / "requests.jsonl", 75)
    plan, trace, hashes = replay.inputs(*files)
    assert replay.inputs(*files) == (plan, trace, hashes)
    assert trace[0]["at"] < 0 < trace[-1]["at"] < 600
    schedule = list(replay.steps(plan))
    assert [e["at_s"] for e in schedule if e["rank"] != -1] == [100, 200, 300, 400]
    assert len(schedule) == (9 if name == "H12" else 6)
    rows = []
    calls = []
    now = 0.0

    def clock():
        return now

    for e in plan["events"]:
        origin = 1000.0
        now = origin + e["at_s"] + 10
        allocated = now
        calls.clear()

        def wait(seconds):
            nonlocal now
            now += seconds

        accelerator = SimpleNamespace(
            device_index=lambda i: nullcontext(),
            empty_cache=lambda: calls.append(clock()),
        )
        sizes = [0, 0]
        sizes[e["rank"]] = 12 << 30
        command = replay.lease_command(e, origin, 600)
        report = timed_release(
            SimpleNamespace(accelerator=accelerator),
            [None, None],
            sizes,
            command,
            allocated,
            wait=wait,
            clock=clock,
        )
        assert sizes == [0, 0] and calls == [now]
        row = replay.account(
            plan, e, allocated - origin, report["release_monotonic"] - origin
        )
        assert row["held_s"] == (80 if name == "H12" else 90)
        rows.append(
            dict(
                **row,
                rank=e["rank"],
                holder=dict(reserved_bytes=[12]),
                requested_bytes=[12],
            )
        )
    result = replay.totals(plan, rows)
    assert result["coverage"] == coverage and result["valid"]
    assert result["physical_gib_s"] == (3840 if name == "H12" else 4320)
    assert replay.account(plan, plan["events"][0], 116, 195)["late_s"] == 1
    rows[0]["release_error_s"] = 1
    assert not replay.totals(plan, rows)["valid"]
    plan["events"][1]["at_s"] = 190
    with pytest.raises(ValueError):
        replay.validate(plan)


def test_bad_inputs():
    row = dict(
        request_id=0, arrival_s=0, input_tokens=2048, output_tokens=512, prompt_seed=9
    )
    for change in (
        dict(arrival_s=600),
        dict(arrival_s=-2),
        dict(output_tokens=0),
        dict(input_tokens=4096),
        dict(arrival_s=float("nan")),
        dict(),
    ):
        with pytest.raises(ValueError):
            replay.parse_trace(
                json.dumps(row) + "\n" + json.dumps({**row, **change}), 1, 600
            )


def test_window_lengths_and_drain(tmp_path, monkeypatch):
    # Synthetic reception timestamps around an exact measurement boundary.
    clock = ContextVar("time", default=1000.0)
    monkeypatch.setattr(
        workload_trace,
        "time",
        SimpleNamespace(perf_counter=clock.get, time=lambda: 0),
    )

    async def fake_sleep(delay):
        clock.set(clock.get() + delay)
        await asyncio.sleep(0)

    monkeypatch.setattr(
        workload_trace,
        "asyncio",
        SimpleNamespace(
            sleep=fake_sleep,
            TaskGroup=asyncio.TaskGroup,
            gather=asyncio.gather,
            timeout=asyncio.timeout,
        ),
    )

    async def scrape(*a):
        return dict.fromkeys(
            (
                "vllm:prompt_tokens_total",
                "vllm:num_preemptions_total",
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
            ),
            0,
        )

    async def gpu():
        return []

    async def stream(session, url, body, on_tokens, *, on_ids):
        size = body["max_tokens"]
        assert len(body["prompt"]) == size
        for t in [1001, 1600, 1601][:size]:
            on_tokens(t, 1)
            on_ids([5])
        return 1001, 1601

    for key, fn in dict(scrape=scrape, gpu_sample=gpu, stream_request=stream).items():
        monkeypatch.setattr(workload_trace, key, fn)
    args = SimpleNamespace(
        warmup=1,
        request_timeout=2,
        url="unused",
        model="test",
        slo_ttft_ms=1500,
        slo_tpot_ms=100,
        output_len=99,
        throughput_bin_seconds=1,
        monitor_interval_seconds=600,
        replay_log=tmp_path / "requests.jsonl",
    )
    items = [
        dict(at=at, input_len=n, output_len=n, seed=n, request_id=n)
        for at, n in [(-1, 1), (0, 2), (599, 3)]
    ]

    result = asyncio.run(
        workload_trace.measure_trace(args, [workload_trace.Phase(600, 1)], items)
    )
    assert result["summary"]["offered_requests"] == 2
    assert result["summary"]["output_tokens"] == 4
    assert sum(b["output_tokens"] for b in result["throughput_bins"]) == 4
    assert len(args.replay_log.read_text().splitlines()) == 3


def test_short_screen_uses_real_h12_budget(tmp_path, monkeypatch):
    directory = tmp_path / "screen"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            str(directory),
            "--seed",
            "31002",
            "--screen-h12",
            "--warmup",
            "5",
            "--rate",
            "0.30",
        ],
    )
    replay.main()
    plan, items, _ = replay.inputs(
        directory / "H12.json", directory / "requests.jsonl", 5
    )
    assert plan["duration_s"] == 64
    assert [(e["rank"], e["mib"], e["hold_s"]) for e in plan["events"]] == [
        (1, 12288, 8),
        (0, 12288, 8),
    ]
    assert any(i["at"] < 8 for i in items)
    assert max(i["at"] for i in items) < 64


def test_replay_shared_deadline_and_real_errors(tmp_path, monkeypatch):
    async def scrape(session, url):
        assert session.timeout.total == 0.01
        return dict.fromkeys(
            (
                "vllm:prompt_tokens_total",
                "vllm:num_preemptions_total",
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
            ),
            0,
        )

    async def gpu():
        return []

    calls = []

    async def fake_stream(session, url, body, on_tokens, *, on_ids):
        assert session.connector.force_close
        assert session.timeout.total is None and session.timeout.sock_connect == 30
        n = len(body["prompt"])
        calls.append(n)
        if n == 7:
            raise workload_trace.aiohttp.ServerDisconnectedError()
        if n == 1:
            raise TimeoutError()
        if n == 2:
            raise RuntimeError("HTTP 503")
        first = workload_trace.time.perf_counter()
        on_tokens(first, 1)
        on_ids([42])
        if n in (3, 4):
            await asyncio.Event().wait()
        await asyncio.sleep(0.35)
        if n == 6:
            raise RuntimeError("incomplete response")
        last = workload_trace.time.perf_counter()
        on_tokens(last, 1)
        on_ids([43])
        return first, last

    monkeypatch.setattr(workload_trace, "scrape", scrape)
    monkeypatch.setattr(workload_trace, "gpu_sample", gpu)
    monkeypatch.setattr(workload_trace, "stream_request", fake_stream)
    args = SimpleNamespace(
        warmup=0,
        request_timeout=0.01,
        drain_seconds=0.4,
        url="unused",
        model="test",
        slo_ttft_ms=1500,
        slo_tpot_ms=100,
        output_len=2,
        throughput_bin_seconds=0.1,
        replay_log=tmp_path / "requests.jsonl",
    )
    items = [
        dict(at=0.1 if i == 4 else 0, input_len=i, output_len=2, seed=i, request_id=i)
        for i in (1, 2, 3, 5, 6, 7, 4)
    ]
    result = asyncio.run(
        workload_trace.measure_trace(args, [workload_trace.Phase(0.25, 1)], items)
    )
    rows = {r["request_id"]: r for r in result["requests"]}
    assert rows[1]["error_type"] == "TimeoutError" and rows[1]["error"]
    assert rows[2]["error"] == "HTTP 503"
    assert rows[6]["error_phase"] == "drain"
    assert sorted(calls) == list(range(1, 8))
    assert (
        rows[7]["error_type"] == "ServerDisconnectedError"
        and rows[7]["received_tokens"] == 0
    )
    assert rows[5]["received_tokens"] == 2 and rows[5]["window_tokens"] == 1
    assert result["summary"]["output_tokens"] == 4
    assert result["summary"]["failed_requests"] == 4
    assert result["summary"]["unfinished_at_cutoff"] == 4
    for i in (3, 4):
        assert rows[i]["censored_at_drain"] and "error" not in rows[i]
        assert rows[i]["received_tokens"] == 1
    assert abs(rows[3]["done_seconds"] - rows[4]["done_seconds"]) < 0.08
    assert result["drain"]["completed_after_cutoff"] == 1
    assert result["drain"]["censored_at_drain"] == 2
    assert result["drain"]["errors_by_phase"] == dict(warmup=0, measurement=3, drain=1)


@pytest.mark.parametrize("seed", [31011, 31012, 31013, 31014])
def test_cost_sweep_is_disjoint_and_covers_same_directed_moves(
    tmp_path, monkeypatch, seed
):
    from benchmarks.dynamic_pp import h12
    from benchmarks.dynamic_pp.workload_trace import Phase, make_open_trace

    path = tmp_path / "sweep"
    monkeypatch.setattr(
        sys, "argv", ["replay", str(path), "--seed", str(seed), "--move-sweep"]
    )
    replay.main()
    rate, warmup, _ = h12.PROBES[seed]
    plan, rows, _ = replay.inputs(path / "H12.json", path / "requests.jsonl", warmup)
    assert plan == h12.cost_probe(seed)[0]
    assert [r["at"] for r in rows] == [
        t["at"] for t in make_open_trace([Phase(300, 1)], seed, rate, warmup)
    ]
    assert len(set(h12.expected_edges(seed))) == 16
    assert set(h12.expected_edges(seed)) == set(h12.expected_edges(31011))
    assert not set(h12.PROBES).intersection(h12.TEST_SEEDS)


def test_h12_dry_matrix_pairs_three_fixed_cuts_and_both_dynamic_policies():
    from benchmarks.dynamic_pp import h12

    matrix = h12.evaluation_matrix()
    assert matrix["candidates"] == tuple(range(2, 32, 2))
    assert matrix["s_cal"] == 16
    assert set(matrix["order"]) == set(range(51001, 51009))
    for order in matrix["order"].values():
        assert len(order) == 5
        assert set(order) == {
            ("static", 14),
            ("static", 16),
            ("static", 18),
            ("dynamic", 16),
            ("full", 16),
        }


def test_repeated_moves_require_distinct_pressure_and_keep_worst_sample():
    from benchmarks.dynamic_pp import h12
    from benchmarks.dynamic_pp.reclaim_calibration import coverage, repeated_costs

    samples = {
        edge: {
            seed: dict(
                cost_s=i + 2,
                tail_s=1,
                migration_ms=750,
                pause_ms=75,
                used_blocks=int(h12.PROBES[seed][0] * 4000),
            )
            for i, seed in enumerate(h12.PROBES)
        }
        for edge in h12.expected_edges(31011)
    }
    moves = repeated_costs(samples)
    assert all(m["cost_s"] == 5 for m in moves.values())
    assert (
        coverage({"1:12288": {"14": 100, "16": 150, "18": 200}}, moves)[
            "missing_improving_edges"
        ]
        == []
    )
    for group in samples.values():
        for sample in group.values():
            sample["used_blocks"] = 500
    with pytest.raises(ValueError, match="pressure"):
        repeated_costs(samples)
    del samples["1:12288:14:18"][31014]
    with pytest.raises(ValueError, match="incomplete"):
        repeated_costs(samples)


def test_build_uses_both_seeds_and_all_cost_repeats(tmp_path, monkeypatch):
    from benchmarks.dynamic_pp import h12
    from benchmarks.dynamic_pp import reclaim_calibration as cal

    monkeypatch.setattr(cal, "conditions", lambda _: {})
    monkeypatch.setattr(
        cal,
        "rates_by_state",
        lambda rows, telemetry: {
            "-1:0": 200,
            "1:12288": rows[0]["to"],
            "0:12288": 32 - rows[0]["to"],
        },
    )
    paths = []

    def append(seed, cut, rows, **extra):
        folder = tmp_path / f"{seed}-{cut}"
        folder.mkdir()
        paths.append(folder)
        cfg = dict(
            commit="abc",
            seed=seed,
            initial_boundary=cut,
            trace_sha256=str(seed),
            events_sha256="h",
            **extra,
        )
        data = dict(status="ok", metrics=dict(telemetry=[], leases=dict(valid=True)))
        for name, obj in (("manifest", cfg), ("result", data), ("timeline", rows)):
            (folder / f"{name}.json").write_text(json.dumps(obj))

    for seed in cal.SEEDS:
        for cut in (14, 16, 18):
            append(seed, cut, [{"to": cut}], strategy="fixed", seconds=600)
    for seed, (rate, _, _) in h12.PROBES.items():
        plan, targets = h12.cost_probe(seed)
        rows = [{"from": 16, "to": 16}]
        for key in h12.expected_edges(seed):
            rank, mib, a, b = map(int, key.split(":"))
            rows.append(
                {
                    "rank": rank,
                    "requested_bytes": [mib << 20],
                    "from": a,
                    "to": b,
                    "effective_ms": 3000,
                    "migration_ms": 1200,
                    "migration_pause_ms": 80,
                    "used_before_move": int(rate * 4000),
                    "waiting_at_decision": 1,
                }
            )
        assert [r["to"] for r in rows] == targets
        append(seed, 16, rows, strategy="migration-calibration", plan=plan)
    result = cal.build(paths)
    assert len(result["moves"]) == 16
    assert result["rates"]["1:12288"]["14"] == 14
    assert result["coverage"]["missing_improving_edges"] == []
    with pytest.raises(ValueError, match="incomplete"):
        cal.build(paths[:-1])
