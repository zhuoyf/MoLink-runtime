# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-frequency worker-local resource sampling for the PP executor."""

import threading
import time

from vllm.distributed.pp_reconfigure.monitor import write_event


class ResourceMonitor:
    def __init__(self, stage, sample, interval, log_dir):
        self.stage = stage
        self.sample = sample
        self.interval = interval
        self.log_dir = log_dir
        self.latest = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name=f"MoLinkResourceMonitor-{stage}", daemon=True
        )

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            try:
                report = self.sample()
            except Exception as exc:
                report = {
                    "stage": self.stage,
                    "sample_time": time.time(),
                    "sample_error": str(exc),
                }
            self.latest = report
            if self.log_dir:
                write_event(self.log_dir, f"stage-{self.stage}-monitor", **report)
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)
