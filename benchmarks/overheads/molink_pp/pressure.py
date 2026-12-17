# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offer fixed GPU work per time slot, independent of inference completions."""

import statistics
import threading
import time

import pynvml as nv

CLOCK = time.monotonic
SLOTS_PER_SECOND = 20
BASE_CYCLES = 3_600_000
BASE_REPEATS = 11
DEFAULT_UNITS = 4
SUSTAINED_UNITS = 7


def pressure_settings(units: int, study: str = "main"):
    if study == "sustained" and units != SUSTAINED_UNITS:
        raise ValueError("sustained requires the original calibration dose")
    if study in ("sustained_v2", "alternating") and units != DEFAULT_UNITS:
        raise ValueError(f"{study} requires the revised calibration dose")
    return dict(
        slots_per_second=SLOTS_PER_SECOND,
        base_repeats=4 if study == "sustained" else BASE_REPEATS,
        base_cycles=BASE_CYCLES,
        extra_units=units,
    )


def devices():
    nv.nvmlInit()
    return [nv.nvmlDeviceGetHandleByIndex(i) for i in (0, 1)]


def readings(handles):
    values = []
    for device in handles:
        busy = nv.nvmlDeviceGetUtilizationRates(device)
        reasons = nv.nvmlDeviceGetCurrentClocksEventReasons(device)
        values.append(
            dict(
                utilization=busy.gpu,
                memory_busy=busy.memory,
                temperature=nv.nvmlDeviceGetTemperature(
                    device, nv.NVML_TEMPERATURE_GPU
                ),
                sm_mhz=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
                mem_mhz=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_MEM),
                watts=nv.nvmlDeviceGetPowerUsage(device) / 1000,
                used_mib=nv.nvmlDeviceGetMemoryInfo(device).used / (1 << 20),
                fan=nv.nvmlDeviceGetFanSpeed(device),
                clock_reasons=reasons,
                sw_thermal=bool(reasons & nv.nvmlClocksEventReasonSwThermalSlowdown),
                hw_thermal=bool(reasons & nv.nvmlClocksEventReasonHwThermalSlowdown),
            )
        )
    return values


class Competitor:
    """Run in the client process. Reserve the same storage in every arm."""

    def __init__(self, base_repeats: int = BASE_REPEATS):
        import torch

        self.base_repeats = base_repeats
        self.handles = devices()
        self.stop = threading.Event()
        self.tensors = []
        torch.manual_seed(5167)
        for i in (0, 1):
            device = torch.device("cuda", i)
            torch.accelerator.set_device_index(i)
            left = torch.randn((1536, 1536), device=device, dtype=torch.bfloat16)
            right = torch.randn_like(left)
            output = torch.empty_like(left)
            src = torch.empty(128 << 20, device=device, dtype=torch.uint8).random_()
            dst = torch.empty_like(src)
            self.tensors.append((left, right, output, src, dst))
            self.work(i, 2)

    def work(self, gpu, units):
        import torch

        left, right, output, src, dst = self.tensors[gpu]
        for _ in range(units):
            torch.mm(left, right, out=output)
            dst.copy_(src)
            src.copy_(dst)
            torch.cuda._sleep(2_700_000)  # Fixed resident cycles per work unit.
        torch.accelerator.synchronize(gpu)

    def base(self):
        """Reserve a fixed low-power slice on both cards in every condition."""
        import torch

        for gpu in (0, 1):
            torch.accelerator.set_device_index(gpu)
            for _ in range(self.base_repeats):
                torch.cuda._sleep(BASE_CYCLES)

    def calibrate(self):
        import torch

        for gpu in (0, 1):
            torch.accelerator.set_device_index(gpu)
            self.work(gpu, 20)
            times = []
            for _ in range(60):
                start = CLOCK()
                self.work(gpu, 32)
                times.append((CLOCK() - start) / 32)
            print(gpu, statistics.median(times), readings(self.handles)[gpu])

    def run(self, start, period, trace, units, record):
        """Execute a monotonic trace. Do not replay missed slots as a burst."""
        import torch

        held = False
        if start - CLOCK() > 3:
            for i in (0, 1):
                torch.accelerator.set_device_index(i)
                self.work(i, 2)
        for phase, gpu in enumerate(trace):
            begin = start + phase * period
            if self.stop.wait(max(0, begin - CLOCK())):
                return
            if gpu is not None:
                torch.accelerator.set_device_index(gpu)
            record("switch", phase=phase, gpu=gpu, scheduled=begin - start)
            for second in range(period):
                measurements = readings(self.handles)
                peak = max(x["temperature"] for x in measurements)
                if peak >= 89:
                    record("thermal_stop", measurements=measurements)
                    raise RuntimeError("GPU temperature reached the study stop limit")
                if peak >= 87:
                    held = True
                elif peak <= 85:
                    held = False
                done = late = paused = baseline = 0
                busy = 0.0
                for k in range(SLOTS_PER_SECOND):
                    target = begin + second + k / SLOTS_PER_SECOND
                    if self.stop.wait(max(0, target - CLOCK())):
                        return
                    if CLOCK() >= target + 1 / SLOTS_PER_SECOND:
                        late += 1
                        continue
                    self.base()
                    baseline += 1
                    if gpu is not None and units and held:
                        paused += 1
                    elif gpu is not None and units:
                        before = CLOCK()
                        torch.accelerator.set_device_index(gpu)
                        self.work(gpu, units)
                        busy += CLOCK() - before
                        done += 1
                    for i in (0, 1):
                        torch.accelerator.synchronize(i)
                record(
                    "gpu",
                    phase=phase,
                    gpu=gpu,
                    second=second,
                    metrics=measurements,
                    base_slots=baseline,
                    slots=done,
                    late=late,
                    paused=paused,
                    units=done * units,
                    busy_s=busy,
                )
        self.stop.wait(max(0, start + len(trace) * period - CLOCK()))


if __name__ == "__main__":
    Competitor().calibrate()
