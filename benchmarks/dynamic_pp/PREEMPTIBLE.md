# Partial edge GPU contention

Run from the repository root within the existing experiment container:

```bash
base=runtime/experiments/preemptible-cloud-edge-pp
mkdir -p "$base"
bash benchmarks/dynamic_pp/run_capacity_pilot.sh "$base/capacity-pilot-new"
.venv/bin/python -m benchmarks.dynamic_pp.preemptible_oracle "$base/capacity-pilot-new"
```

Only start with both GPUs idle. This first screen uses steady H0/P30
MPS limits and equal state durations, not online preemption. A small
grid estimates the opportunity among tested candidates, not across every
feasible split. Missing cells do not count as zero throughput.

To test time-varying rank-1 GEMM contention without changing clocks:

```bash
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
py=.venv/bin/python
run="$base/gemm-trace-fixed-new"
"$py" -m benchmarks.dynamic_pp.gpu_control apply --environment H0 \
  --state-dir "$run-control" -- "$py" -m benchmarks.dynamic_pp.preemptible_contention \
  --model /workspace/model/Llama-3.1-8B --output-dir "$run" --port 18643 \
  --partitions 14/18 16/16 18/14 20/12 22/10 24/8 \
  --concurrency 16 --fixed-blocks 4096 --period 60 --periods 4 --warmup 15
```

On held-out runs, expand to all feasible aligned splits for the best
fixed baseline, and match the contention trace and requests. Use
`--rate` with an identical seed for open-loop Goodput. A migration
mechanism check adds `--replay NORMAL_SPLIT BUSY_SPLIT` and uses the
strongest fixed initial split; replay knows the state clock and must not
be labelled a blind scheduler or a DynoPipe reproduction. Keep active
competition, arrival process and KV capacity identical across methods.

Results and logs stay under the ignored runtime directory.
`PREEMPTIBLE_THESIS.md` contains the thesis outline and SOTA comparison.

## Analyze pressure and test causal selection

```bash
.venv/bin/python -m benchmarks.dynamic_pp.preemptible_trace_oracle "$run" \\
  --svg "$base/gemm-contention-throughput.svg"
.venv/bin/python -m pytest -q benchmarks/dynamic_pp/test_preemptible_policy.py
```

Once a separate calibration sweep and migration replay have been measured,
prepare a JSON profile with `rates.normal` and `rates.busy` dictionaries
mapping boundary to output tok/s, `lost_tokens` mapping `from:to` to
measured migration opportunity cost, `horizon_s`, and optional
`cooldown_s` / `sample_s`. Keep replay and calibration samples separate
from evaluation. Missing switch costs forbid that switch.

For a matched saturated closed-loop trace, replace `--replay` with
`--policy lrp-inspired --policy-profile PROFILE` or
`--policy dwell-aware --policy-profile PROFILE`. Both share a causal
rate-based classifier, switch costs and hysteresis. The fixed-horizon
variant is a two-state LRP-inspired reference, not a full reproduction.
The dwell-aware variant estimates remaining duration from previously
observed state intervals. A cut with nearly indistinguishable rates is
classified as uninformative; no switch is forced and the decision is
logged. The classifier is not suitable for offered-load-limited traces.
