# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sample real Llama stage execution using the Runtime's profile collector."""

import itertools
import os
import statistics

import aiohttp

from benchmarks.dynamic_pp.partition_search import write_json

PROFILE_ENV = {
    "HETVLLM_RESOURCE_TIMING_STRIDE": "1",
    "HETVLLM_RESOURCE_MONITOR_INTERVAL": "0.5",
}
BATCHES = (1, 8, 16, 32, 64)
CONTEXTS = (128, 512, 1024, 2048, 4096)
PREFILL = (128, 256, 512, 1024, 2048)


def shapes():
    for length in PREFILL:
        yield {"phase": "prefill", "batch": 1, "context": length}
    for batch, length in itertools.product(BATCHES, CONTEXTS):
        # Leave room for decode while allowing requests to reach context length 4096.
        yield {
            "phase": "decode",
            "batch": batch,
            "context": min(4048, length),
            "output": 48,
            "requested_context": length,
        }
    for prefill, decode in itertools.product((128, 512, 1024, 2048), BATCHES[1:]):
        if decode < 64 and prefill + decode <= 2048:
            yield {
                "phase": "mixed",
                "batch": decode,
                "context": 512,
                "output": 48,
                "prefill_batch": 1,
                "prefill_context": prefill,
            }


async def layer_probe(url, model, path):
    from vllm.distributed.pp_reconfigure import profile
    from vllm.distributed.pp_reconfigure.adaptive.model import PerformanceModel
    from vllm.distributed.pp_reconfigure.adaptive.optimizer import OptimizerConfig
    from vllm.distributed.pp_reconfigure.adaptive.runtime import AdaptiveScheduler

    plan = {"max_rounds": 8, "min_samples": 3}
    rows = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180)
    ) as client:
        control = profile.HTTPController(client, url)
        control.model_name = model
        reports = await profile.ready(control, 16)
        for work in shapes():
            estimator = PerformanceModel()
            estimator.conditions = {"total_layers": 32, "sample_interval": 0.5}
            scheduler = AdaptiveScheduler(
                None, None, None, OptimizerConfig(), model=estimator
            )
            row = {"workload": work}
            try:
                samples = [[], []]
                coverage = await profile.collect_workload(
                    control, scheduler, plan, 16, work, samples_out=samples
                )
                indexed = [
                    {
                        (
                            x["dispatched"],
                            x["prefill"],
                            x["decode"],
                            x["batch"],
                            x["context"],
                        ): x
                        for x in stage
                    }
                    for stage in samples
                ]
                matches = [
                    {
                        "dispatched": key[0],
                        "prefill": key[1],
                        "decode": key[2],
                        "batch": key[3],
                        "mean_context": key[4],
                        "stage_ms": [
                            indexed[0][key]["gpu_ms"],
                            indexed[1][key]["gpu_ms"],
                        ],
                        "clocks": [
                            indexed[0][key]["clocks"],
                            indexed[1][key]["clocks"],
                        ],
                        "gpu0_speed_over_gpu1": indexed[1][key]["gpu_ms"]
                        / indexed[0][key]["gpu_ms"],
                    }
                    for key in sorted(indexed[0].keys() & indexed[1].keys())
                ]
                row.update(
                    status="ok" if matches else "no_paired_steps",
                    coverage=coverage,
                    matched_steps=matches,
                )
            except Exception as error:
                row.update(status="failed", error=repr(error))
            rows.append(row)
            write_json(path.with_name("progress.json"), rows)
    ratios = {}
    for phase in ("prefill", "decode", "mixed"):
        ratios[phase] = [
            statistics.median(
                v["gpu0_speed_over_gpu1"]
                if phase != "decode"
                else 1 / v["gpu0_speed_over_gpu1"]
                for v in row["matched_steps"]
            )
            for row in rows
            if row["status"] == "ok" and row["workload"]["phase"] == phase
        ]
    return {
        "status": "ok",
        "workloads": rows,
        "observations": reports,
        "r_prefill": statistics.median(ratios["prefill"])
        if ratios["prefill"]
        else None,
        "r_decode": statistics.median(ratios["decode"]) if ratios["decode"] else None,
        "ratio_samples": ratios,
    }


def plan_for(boundaries):
    # Include high-concurrency decode shapes to cover capacity changes under migration.
    return {
        "boundaries": sorted({12, 16, 20, *boundaries}),
        "min_samples": 5,
        "max_rounds": 12,
        "workloads": [
            {"phase": "prefill", "batch": 1, "context": x}
            for x in (128, 512, 1024, 2048)
        ]
        + [
            {"phase": "decode", "batch": batch, "context": length, "output": 48}
            for batch, length in ((8, 128), (16, 512), (32, 1024), (32, 2048))
        ]
        + [
            {
                "phase": "mixed",
                "batch": batch,
                "context": length,
                "output": 48,
                "prefill_batch": 1,
                "prefill_context": prefill,
            }
            for batch, length, prefill in (
                (8, 128, 128),
                (16, 1024, 512),
                (32, 2048, 1024),
            )
        ],
    }


def network_rank():
    import json
    import runpy
    from pathlib import Path

    settings = json.loads(Path(os.environ["MOLINK_EXPERIMENT_STATE"]).read_text())
    limit = settings["limits"][int(os.environ["LOCAL_RANK"])]
    os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(limit)
    runpy.run_module(
        "vllm.distributed.pp_reconfigure.network_profile", run_name="__main__"
    )


if __name__ == "__main__":
    network_rank()
