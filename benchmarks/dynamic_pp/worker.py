# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment worker that selects and records the MPS limit per PP rank."""

import json
import os
from pathlib import Path

import torch

from benchmarks.dynamic_pp.gpu_control import resources
from vllm.v1.worker.gpu_worker import Worker


class ExperimentWorker(Worker):
    def __init__(self, *args, local_rank, **kwargs):
        self.settings = json.loads(
            Path(os.environ["MOLINK_EXPERIMENT_STATE"]).read_text()
        )
        self.limit = self.settings["limits"][local_rank]
        if torch.cuda.is_initialized():
            raise RuntimeError("MPS provisioning requires a fresh CUDA context")
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(self.limit)
        super().__init__(*args, local_rank=local_rank, **kwargs)

    def init_device(self):
        super().init_device()
        rank = self.local_rank
        device = self.device
        props = torch.cuda.get_device_properties(device)
        uuid = f"GPU-{props.uuid}"
        gpu = next(gpu for gpu in resources() if gpu["uuid"] == uuid)
        sample = {
            "pp_rank": rank,
            "gpu_uuid": uuid,
            "mps_percentage": self.limit,
            "visible_sm_count": props.multi_processor_count,
            "sm_clock": gpu["clocks.sm"],
            "mem_clock": gpu["clocks.mem"],
            "memory_total": gpu["memory.total"],
            "memory_available": gpu["memory.free"],
        }
        print("Experiment GPU " + json.dumps(sample), flush=True)

    def molink_migrate(self, action, boundary=None, log_dir=None):
        result = super().molink_migrate(action, boundary, log_dir)
        if (
            action == "progress_live"
            and self.local_rank == 0
            and os.environ.pop("MOLINK_EXPERIMENT_FAIL_PROGRESS_ONCE", None) == "1"
        ):
            return {**result, "ok": False, "error": "experiment rollback probe"}
        return result
