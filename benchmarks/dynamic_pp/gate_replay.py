# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build and verify a short PP2 correctness replay. No GPU operations here."""

import argparse
import json
from pathlib import Path


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    for mode in "FH":
        events = [
            dict(
                at_s=t,
                rank=r,
                mib=12288,
                **(dict(release_s=t + 32) if mode == "F" else dict(hold_s=14)),
            )
            for t, r in [(18, 1), (50, 0)]
        ]
        (root / f"{mode}.json").write_text(
            json.dumps(
                dict(
                    protocol=mode, duration_s=105, handoff_deadline_s=15, events=events
                )
            )
        )
    with (root / "requests.jsonl").open("x") as f:
        for i in range(54):
            n, m, seed = (128, 16, 127) if i % 5 == 0 else (2048, 320, i + 100)
            print(
                json.dumps(
                    dict(
                        request_id=i,
                        arrival_s=-4 + 2 * i,
                        input_tokens=n,
                        output_tokens=m,
                        prompt_seed=seed,
                    )
                ),
                file=f,
            )


def load(path):
    return json.loads(path.read_text())


def check(trial):
    (directory,) = trial.glob("*/b*/attempt-000")
    data = load(directory / "result.json")
    manifest = load(directory / "manifest.json")
    assert data["status"] == "ok", data.get("reason")
    assert load(trial / "control/exit.json")["clock_commands"] == []
    assert load(trial / "control/exit.json")["child_status"] == 0
    metrics = data["metrics"]
    timeline = load(directory / "timeline.json")
    assert metrics["leases"]["valid"] and not metrics["handoff_misses"]
    assert all(
        not r["admission_blocked"] and r["used_after"] <= r["pool_after"]
        for r in timeline
    )
    assert timeline[-1]["pool_after"] == timeline[0]["pool_after"] == 4096
    assert [r["rank"] for r in timeline if r["rank"] >= 0] == [1, 0]
    if manifest["strategy"] == "fixed":
        assert min(e["pool_after"] for e in timeline) < 4096
    else:
        assert any(e["to"] > 16 for e in timeline) and any(
            e["to"] < 16 for e in timeline
        )
        assert timeline[-1]["to"] == 16
    for e in timeline:
        if e["rank"] >= 0:
            assert e["holder"]["reserved_bytes"][e["rank"]] == 12 << 30
    requests = metrics["requests"]
    digests = {r["request_id"]: r["tokens_sha256"] for r in requests}
    assert len(digests) == len(requests) == 54 and set(digests) == set(range(54))
    assert all(r["received_tokens"] == r["output_len"] for r in requests)
    assert (
        len(
            {
                r["tokens_sha256"]
                for r in requests
                if (r["seed"], r["input_len"], r["output_len"]) == (127, 128, 16)
            }
        )
        == 1
    )
    assert sum(r["window_tokens"] for r in requests if r["cohort_seconds"] < 0) == 0
    assert sum(b["output_tokens"] for b in metrics["throughput_bins"]) == sum(
        r["window_tokens"] for r in requests
    )
    spanning = [
        sum(
            r["submitted_seconds"] < e["scheduled_seconds"]
            and r["done_seconds"] > e["allocated_s"]
            for r in requests
        )
        for e in timeline
        if e["rank"] >= 0
    ]
    assert all(spanning), "no in-flight request crossed a handoff"
    print("requests spanning handoffs", spanning)
    print(
        trial.name,
        manifest["commit"],
        manifest["trace_sha256"],
        manifest["events_sha256"],
    )
    print("leases", metrics["leases"])
    print(
        "state",
        [
            (
                r["rank"],
                r["to"],
                r["pool_after"],
                r["used_after"],
                r.get("held_s"),
                r.get("delivery_s"),
            )
            for r in timeline
        ],
    )
    print("requests", len(requests), "canary", digests[0])
    return manifest, digests


def compare(paths):
    first, reference = check(paths[0])
    for path in paths[1:]:
        manifest, outputs = check(path)
        assert {first["strategy"], manifest["strategy"]} == {"fixed", "D-Capacity"}
        for k in ("commit", "trace_sha256", "events_sha256"):
            assert first[k] == manifest[k], k
        mismatch = [k for k in reference if reference[k] != outputs[k]]
        print("token mismatch IDs", mismatch)
        assert not mismatch


def main():
    if not __debug__:
        raise RuntimeError("gate checks require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path)
    group.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        compare(args.compare)


if __name__ == "__main__":
    main()
