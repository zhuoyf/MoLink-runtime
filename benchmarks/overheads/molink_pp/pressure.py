# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply background CUDA work independently of inference completions."""

from time import monotonic

import pynvml as nv

SLOTS = 20  # 50 ms per slot


class Competitor:
    def __init__(self, devices):
        import torch

        self.devices = devices
        self.tensors = []
        torch.manual_seed(5167)
        for gpu in range(2):
            torch.accelerator.set_device_index(gpu)
            a = torch.randn((1536, 1536), device=f"cuda:{gpu}", dtype=torch.bfloat16)
            src = torch.empty(128 << 20, device=a.device, dtype=torch.uint8).random_()
            self.tensors.append(
                (
                    a,
                    torch.randn_like(a),
                    torch.empty_like(a),
                    src,
                    torch.empty_like(src),
                )
            )
            self.extra(gpu)
            torch.accelerator.synchronize(gpu)

    def extra(self, gpu):
        import torch

        torch.accelerator.set_device_index(gpu)
        a, b, out, src, dst = self.tensors[gpu]
        for _ in range(4):
            torch.mm(a, b, out=out)
            dst.copy_(src)
            src.copy_(dst)
            torch.cuda._sleep(2_700_000)

    def run(self, start, trial, stop):
        import torch

        held = False
        samples = []
        for second in range(trial.duration):
            if stop.wait(max(0, start + second - monotonic())):
                break
            gpu = trial.trace[second // trial.period]
            temps = [
                nv.nvmlDeviceGetTemperature(d, nv.NVML_TEMPERATURE_GPU)
                for d in self.devices
            ]
            if max(temps) >= 89:
                raise RuntimeError(
                    f"GPU temperature limit reached at {second}s: {temps}"
                )
            if max(temps) >= 87:
                held = True
            elif max(temps) <= 85:
                held = False
            sample = dict(
                gpu=gpu,
                temperature=temps,
                slots=0,
                paused=0,
                late=0,
                utilization=[
                    nv.nvmlDeviceGetUtilizationRates(d).gpu for d in self.devices
                ],
                sm_mhz=[
                    nv.nvmlDeviceGetClockInfo(d, nv.NVML_CLOCK_SM) for d in self.devices
                ],
            )
            for slot in range(SLOTS):
                target = start + second + slot / SLOTS
                if stop.wait(max(0, target - monotonic())):
                    return
                if monotonic() >= target + 1 / SLOTS:
                    sample["late"] += 1
                    continue  # Never replay missed work in a burst.
                for i in range(2):
                    torch.accelerator.set_device_index(i)
                    for _ in range(11):
                        torch.cuda._sleep(3_600_000)
                if gpu is not None:
                    if held:
                        sample["paused"] += 1
                    else:
                        self.extra(gpu)
                        sample["slots"] += 1
                for i in range(2):
                    torch.accelerator.synchronize(i)
            samples.append(sample)
        return samples
