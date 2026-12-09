# SPDX-License-Identifier: Apache-2.0
"""Candidate selection for pilot PP contention with no future trace labels."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import isfinite
from statistics import median

STATES = ("normal", "busy")


@dataclass(frozen=True)
class Decision:
    target: int
    state: str | None
    reason: str
    remaining_s: float | None = None
    gain_tokens: float | None = None


class Policy:
    """Use a split-conditioned throughput profile from separate calibration.

    The scalar classifier applies only to a matched, saturated request mix;
    low-load samples must be skipped by the caller. Usage as an algorithm-level
    LRP-inspired comparison does not reproduce the full DynoPipe system.
    """

    def __init__(self, rates, losses, *, dwell_aware, horizon, cooldown=20,
                 hysteresis=0.15, confirms=2, separation=0.12):
        self.rates = {state: {int(b): float(v) for b, v in rates[state].items()} for state in STATES}
        if not all(self.rates.values()) or set(self.rates["normal"]) != set(self.rates["busy"]):
            raise ValueError("profiles need the same nonempty candidate set")
        if any(not isfinite(v) or v <= 0 for d in self.rates.values() for v in d.values()):
            raise ValueError("rates must be finite and positive")
        if not (0 < horizon <= 600 and cooldown >= 0 and confirms >= 1
                and 0 <= hysteresis < 1 and 0 < separation < 1):
            raise ValueError("invalid decision parameters")
        self.losses = {k: float(v) for k, v in losses.items()}
        if any(not isfinite(v) or v < 0 for v in self.losses.values()):
            raise ValueError("migration losses must be finite and nonnegative")
        self.horizon = horizon
        self.dwell_aware = dwell_aware
        self.cooldown = cooldown
        self.hysteresis = hysteresis
        self.separation = separation
        self.confirms = confirms
        self.state = None
        self.since = None
        self.last_switch = float("-inf")
        self.pending = None
        self.count = 0
        self.dwell = defaultdict(lambda: deque(maxlen=6))

    def committed(self, now):
        self.last_switch = now
        self.pending = None
        self.count = 0

    def observe(self, now, current, output_per_s):
        if not isfinite(output_per_s) or output_per_s <= 0 or any(
            current not in self.rates[s] for s in STATES
        ):
            return Decision(current, self.state, "unusable_sample")
        normal, busy = (self.rates[s][current] for s in STATES)
        gap = abs(normal - busy)
        if gap < self.separation * max(normal, busy):
            return Decision(current, self.state, "uninformative_boundary")
        middle = (normal + busy) / 2
        if abs(output_per_s - middle) < gap * 0.1:
            self.pending, self.count = None, 0
            return Decision(current, self.state, "uncertain_sample")
        guess = min(STATES, key=lambda s: abs(self.rates[s][current] - output_per_s))
        if guess == self.pending:
            self.count += 1
        else:
            self.pending, self.count = guess, 1
        if self.count < self.confirms:
            return Decision(current, self.state, "await_confirmation")
        if self.state != guess:
            if self.state is not None:
                self.dwell[self.state].append(now - self.since)
            self.state, self.since = guess, now
        if now - self.last_switch < self.cooldown:
            return Decision(current, self.state, "cooldown")
        rates = self.rates[self.state]
        target = max(rates, key=rates.get)
        if target == current:
            return Decision(current, self.state, "already_best")
        expected = self.horizon
        if self.dwell_aware:
            if self.dwell[self.state]:
                expected = median(self.dwell[self.state])
            expected = max(0.0, expected - (now - self.since))
        increase = rates[target] - rates[current]
        if increase < self.hysteresis * rates[current]:
            return Decision(current, self.state, "hysteresis", expected)
        loss = self.losses.get(f"{current}:{target}")
        if loss is None:
            return Decision(current, self.state, "uncalibrated_switch_cost", expected)
        gain = increase * expected - loss
        if gain <= 0:
            return Decision(current, self.state, "switch_wont_pay_back", expected, gain)
        return Decision(target, self.state, "migrate", expected, gain)
