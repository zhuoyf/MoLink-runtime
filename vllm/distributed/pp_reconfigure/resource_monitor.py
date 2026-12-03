# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-frequency worker-local resource sampling for the PP executor."""

import json
import threading
import time
from pathlib import Path

from vllm.distributed.pp_reconfigure.monitor import with_active_kv, write_event


class ResourceMonitor:
    def __init__(self, stage, sample, interval, log_dir, directory):
        self.stage = stage
        self.sample = sample
        self.interval = interval
        self.log_dir = log_dir
        self.path = Path(directory, f"{stage}.json")
        self.samples = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name=f"MoLinkResourceMonitor-{stage}", daemon=True
        )

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                report = self.sample()
                self.samples += 1
            except Exception as exc:
                report = {
                    "stage": self.stage,
                    "sample_time": time.time(),
                    "sample_error": str(exc),
                }
            report["sample_started"] = started
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(report))
            temporary.replace(self.path)
            if self.log_dir:
                write_event(self.log_dir, f"stage-{self.stage}-monitor", **report)
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)


def read_resource_reports(directory, used):
    workers = []
    for stage in (0, 1):
        try:
            report = json.loads(Path(directory, f"{stage}.json").read_text())
        except FileNotFoundError:
            continue
        workers.append(
            {
                "stage": stage,
                "metrics": with_active_kv(report, used),
                "via": "local_snapshot",
            }
        )
    return workers
