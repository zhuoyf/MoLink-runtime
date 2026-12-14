# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online PP2 placement for a currently observed VRAM demand."""

import math
from dataclasses import dataclass

from benchmarks.dynamic_pp.preemptible_policy import Decision


@dataclass(frozen=True)
class ReclaimDecision(Decision):
    required: bool = False
    cost_s: float | None = None
    tail_s: float | None = None
    slack_s: float | None = None


class ReclaimPolicy:
    """Predict dwell from past notifications, never lease timers or trace rows."""

    def __init__(self, profile):
        from vllm.distributed.pp_reconfigure.adaptive.model import PerformanceModel

        self.dwell = PerformanceModel(max_age=600)
        self.previous = None
        self.rates = profile["rates"]
        self.moves = profile["moves"]
        for table in self.rates.values():
            for rate in table.values():
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("invalid calibrated rate")
        for sample in self.moves.values():
            cost, tail = sample["cost_s"], sample["tail_s"]
            if not math.isfinite(cost) or not 0 < tail <= cost:
                raise ValueError("invalid measured move")

    def choose(
        self,
        *,
        observed,
        now,
        deadline,
        current,
        rank,
        mib,
        projected,
        ordered,
        minimum,
        saturated,
    ):
        # Pool opposite ranks only for the duration of equal-sized demands.
        # Service rates and switch costs remain rank and direction specific.
        if self.previous is not None:
            key, since = self.previous
            self.dwell.update(key, observed - since, observed)
        self.previous = str(mib), observed
        dwell = self.dwell.predict(str(mib), now)
        horizon = None if dwell is None else max(0.0, dwell - (now - observed))
        state = f"{rank}:{mib}"
        slack = None if deadline is None else deadline - now
        rates = self.rates.get(state, {})
        base = rates.get(str(current))
        required = projected[current] < minimum

        def result(reason, cut=current, gain=None, sample=None):
            return ReclaimDecision(
                target=cut,
                state=state,
                reason=reason,
                remaining_s=horizon,
                gain_tokens=gain,
                required=required,
                slack_s=slack,
                cost_s=sample["cost_s"] if sample else None,
                tail_s=sample["tail_s"] if sample else None,
            )

        if not required:
            if not saturated:
                return result("unsaturated")
            if not horizon or base is None:
                return result("missing_history_or_rate")
        best = None
        reason = "no_better_rate"
        for cut in ordered:
            if cut == current or projected[cut] < minimum:
                continue
            sample = self.moves.get(f"{state}:{current}:{cut}")
            if sample is None:
                reason = "uncalibrated_switch_cost"
                continue
            if slack is not None and slack <= sample["cost_s"]:
                reason = "deadline"
                continue
            if required:
                return result("required", cut, sample=sample)
            rate = rates.get(str(cut))
            if rate is None or rate <= base:
                continue
            # Charge the measured entire transition as lost target output.
            gain = (rate - base) * horizon - rate * sample["cost_s"]
            if best is None or gain > best.gain_tokens:
                best = result(
                    "migrate" if gain > 0 else "switch_wont_pay_back",
                    cut if gain > 0 else current,
                    gain,
                    sample,
                )
        if required:
            raise RuntimeError(
                "no measured candidate satisfies KV floor and remaining deadline"
            )
        return best or result(reason)
