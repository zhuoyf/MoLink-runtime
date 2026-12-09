# SPDX-License-Identifier: Apache-2.0
from benchmarks.dynamic_pp.preemptible_policy import Policy
from benchmarks.dynamic_pp.preemptible_trace_oracle import analyze

RATES = {"normal": {16: 230, 22: 170}, "busy": {16: 115, 22: 165}}


def test_policy_requires_confirmation_and_energy_to_pay_back():
    p = Policy(RATES, {"16:22": 200}, dwell_aware=True, horizon=60)
    assert p.observe(0, 16, 230).target == 16
    assert p.observe(5, 16, 230).reason == "already_best"
    assert p.observe(10, 16, 115).target == 16
    assert p.observe(15, 16, 115).target == 22
    p.committed(20)
    assert p.observe(25, 16, 115).reason == "await_confirmation"
    assert p.observe(30, 16, 115).reason == "cooldown"
    q = Policy(RATES, {"16:22": 10_000}, dwell_aware=True, horizon=60, confirms=1)
    assert q.observe(5, 16, 115).reason == "switch_wont_pay_back"
    v = Policy(RATES, {}, dwell_aware=False, horizon=50, confirms=1)
    assert v.observe(5, 16, 115).reason == "uncalibrated_switch_cost"


def test_trace_oracle_compares_identical_phases_and_all_valid_candidates():
    def point(i, rate):
        return dict(start=50*i, end=50*(i+1), output_tokens=rate*50,
                    output_tokens_per_s=rate)
    def trial(b, normal, busy):
        return dict(initial_boundary=b, status="ok", args=dict(
            replay=None, input_length=512, output_length=256, concurrency=16,
            period=50, periods=2, seed=1234), metrics=dict(
            phases=[point(0, normal), point(1, busy)], summary={}, telemetry=[]))
    result = analyze([trial(16, 100, 40), trial(22, 65, 85)])["results"][0]
    assert result["fixed_boundary"] == 22
    assert result["oracle_boundaries"] == [16, 22]
    assert result["oracle_gain_pct"] == (92.5 / 75 - 1) * 100
