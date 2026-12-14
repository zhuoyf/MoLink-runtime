# Matched open-loop VRAM replay

Use a clean checkout in the two-GPU test container. The wrapper takes the
existing experiment lock, snapshots both GPUs, rejects active CUDA processes,
and uses the H0 controller with private MPS pipes and unchanged clocks.
Every invocation creates a new result directory. Keep unsuccessful trials.

## Short correctness gate

Run from the repository root. The input builder produces 54 requests with
11 repeated greedy probes and two 12 GiB leases on ranks 1 and 0. In F the
absolute windows are [18,50) and [50,82) seconds. In H each physical hold
lasts 14 seconds from allocation. Both tests measure 105 seconds after
5 seconds of warmup. Run one protocol at a time.

```bash
root=runtime/experiments/preemptible-cloud-edge-pp/gate-001
py=.venv/bin/python
"$py" -m benchmarks.dynamic_pp.gate_replay --prepare "$root"
profile=F
for method in static dynamic; do
    WARMUP_S=5 bash benchmarks/dynamic_pp/run_replay.sh \
        "$root/$profile-$method" "$root/$profile.json" \
        "$root/requests.jsonl" "$method" 31001 16/16 || break
done
"$py" -m benchmarks.dynamic_pp.gate_replay --compare \
    "$root/$profile-static" "$root/$profile-dynamic"
```

The checker requires both runs to agree on input hashes, Git revision and
every complete request's token digest. It checks the fixed pool shrinks and
regrows, the dynamic cut moves both ways and recovers, and admission is open
after each change. Inspect the before/after resource snapshots as well.
These small runs check correctness. Use the longer profiles for performance.

## Calibration and evaluation

Generate a fresh directory for each seed. The command below creates inputs
only. It writes N, H8, H10, H12 and F12 plans using a common request stream.

```bash
dir=runtime/experiments/preemptible-cloud-edge-pp
.venv/bin/python -m benchmarks.dynamic_pp.replay "$dir/input-41001" --seed 41001
```

A single static calibration cell uses the same elastic KV backend as dynamic
D-Capacity. The argument after the seed specifies the initial partition.

```bash
mkdir -p "$dir/cal-H12"
bash benchmarks/dynamic_pp/run_replay.sh "$dir/cal-H12/41001-b16" \
    "$dir/input-41001/H12.json" "$dir/input-41001/requests.jsonl" \
    static 41001 16/16
```

For each profile, run both calibration seeds 41001 and 41002 over all even
first-stage layer counts from 2 through 30. Freeze the selected split before
collecting test seeds 51001 through 51008. The selector requires all 30 cells,
rejects mixed configurations, duplicate attempts and unresolved failures,
and reports invalid cells separately. It ranks by mean output throughput,
then within 1% of the maximum by Goodput, delivery time and ascending cut.
S-Cal is a calibration choice. An exhaustive held-out comparison needs its
own independent results for every fixed partition.

```bash
.venv/bin/python -m benchmarks.dynamic_pp.select_static \
    "$dir/cal-H12" "$dir/selected-H12.json"
```

Each JSONL request has request_id, arrival_s, input_tokens, output_tokens and
prompt_seed. Times are seconds relative to measurement start. Negative arrivals
warm up the service. Order by arrival, keep unique IDs and limit total length
to 4096 tokens. Replayed output counts include streamed token IDs received
in [0,duration) from non-warmup requests. The client drains by default so
digests cover full sequences. The prompt counter remains a server-side
measurement. Single-token outputs do not have a TPOT sample.

H and F schedule the same four absolute requests at 100, 200, 300 and 400 s.
The holder uses the common monotonic clock. H times 80 s from successful
allocation. F releases at 200, 300, 400 and 500 s. The CPU ACK and physical
timestamps are separate. A 15 s deadline applies to both. Inspect physical
GiB-seconds, delivered GiB-seconds clipped to the requested window, release
error and late seconds independently. A valid F run can still have low coverage.
No time axis is shifted to compensate for a late handoff.

Each attempt records manifest.json, timeline.json, result.json and request
and holder journals where available. A nonzero replay exit requires inspection.
The original periodic and feedback-controlled interfaces remain available.

## Short static screening before calibration

This capacity probe exercises both GPUs at 12 GiB for eight seconds each.
It starts at seconds 8 and 34 and ends at second 64. Keep its output apart
from calibration. The selector rejects the short duration and probe seed.
Each cut below takes the lock separately and creates its own trial record.

```bash
base=runtime/experiments/preemptible-cloud-edge-pp/screen-001
.venv/bin/python -m benchmarks.dynamic_pp.replay "$base" \
    --seed 31002 --screen-h12 --warmup 5 --rate 0.30
for b in 14 18; do
    WARMUP_S=5 bash benchmarks/dynamic_pp/run_replay.sh "$base/b$b" \
        "$base/H12.json" "$base/requests.jsonl" static 31002 "$b/$((32-b))" || break
done
```

Inspect each attempt's actual delivery times, block counts and final release
before scheduling a longer sweep. Treat launch or infrastructure failures as
unresolved and record their cause. Short probes cannot rank partitions.

## Measurement and drain limits

For matched replay the 480-second request timeout applies to control and
monitoring RPCs. Inference streams have a 30-second socket connect timeout
and share an absolute deadline at measurement end plus 600 seconds. The
wrapper uses this limit for both static and dynamic policies. For a 600-second
trial a stream arriving at second 118 can finish up to second 1200. Output
received at or after second 600 contributes zero to the measured throughput.

The request journal includes error type and phase, partial token counts,
and first and last observed token times. A transport timeout or incomplete
stream is still an error. Expiry of the shared deadline marks an unfinished
request with censored_at_drain and invalidates the run separately. The
existing stop-at-cutoff option intentionally cancels at measurement end and
cannot be combined with an explicit drain limit. The result's drain section
reports counts over all streams, including warmup. The summary's backlog
and output exclude warmup arrivals. Compare only trials from the same
revision and drain configuration. Retain older outcomes separately.

## Independent D-Full probe

Start from a clean checkout. Use idle GPUs and fresh directories for every trial.
Here `cal` points at the paired, successful 600 s H12 S-Cal attempts for
41001 and 41002. Keep calibration separate from any performance comparisons.
Run the commands below one stage at a time, checking cleanup after each trial.

```bash
py=.venv/bin/python
run=benchmarks/dynamic_pp/run_replay.sh
base=runtime/experiments/preemptible-cloud-edge-pp/full-probe
"$py" -m benchmarks.dynamic_pp.replay "$base/input-cost" \
    --seed 31003 --warmup 40 --screen-h12
WARMUP_S=40 bash "$run" "$base/cost" "$base/input-cost/H12.json" \
    "$base/input-cost/requests.jsonl" profile-moves 31003 16/16
"$py" -m benchmarks.dynamic_pp.reclaim_calibration "$base/profile.json" \
    "$cal"/41*/static/b*/attempt-000 "$base"/cost/profile-moves/b16/attempt-000
"$py" -m benchmarks.dynamic_pp.replay "$base/input-gate" \
    --seed 31004 --warmup 40 --gate-full
RECLAIM_PROFILE="$base/profile.json" WARMUP_S=40 bash "$run" "$base/gate" \
    "$base/input-gate/H12.json" "$base/input-gate/requests.jsonl" full 31004 16/16
```

The 145 s probe requests 12 GiB at 20 and 80 seconds, first on rank 1,
then rank 0, with 40 s physical holds. The policy receives only the current
demand, its handoff deadline, current capacity, queue saturation and local
observation times. It updates the adaptive model from intervals between
past notifications, pooling equal magnitudes across ranks for dwell only.
The first observation has no duration estimate. A feasible cut stays in
place without a backlog, paired rates, dwell history or a measured move.

Rate estimates use changes in the server generation counter during backlogged
steady intervals from each independent fixed calibration. The two seeds have
equal weight. The cost probe restricts placement to cuts 14, 16 and 18 and
measures each observed directed move. For a candidate with higher rate the
score is the rate increase times predicted remaining seconds, less the
target rate times measured transition seconds. This conservatively charges
all transition time, including KV compaction, as lost production. A single
observed duration is an estimate, not a tail-latency guarantee.

A projected KV budget below 257 blocks forces a capacity decision independent
of the score. Missing deadline-safe measured candidates fail the trial.
Check the same absolute deadline before resize and again before committing
a move. Inspect the decision, any veto and actual holder timestamps in
`timeline.json`. Recovery restores elastic KV even when a return move
does not pay back. The probe covers only calibrated demands and directions.
Measure missing directions and repeat cost calibration before formal runs.

## H12 repeated cost calibration and locked evaluation plan

Run the bounded calibration from the repository root with an unused output
directory and a completed S-Cal directory containing selection.json and
both 41001 and 41002 attempts for cuts 14, 16 and 18.

```bash
.venv/bin/python -m benchmarks.dynamic_pp.h12_batch "$out" "$cal"
```

Use `--first-only` to run or validate 31011 and stop. After review, the
same command without the flag rechecks that result before continuing.
Matched replay uses one new direct connection per inference POST to avoid the
idle-close race with Uvicorn. The client records disconnects without retrying
requests. Control RPC pooling, arrival times and drain deadlines are unchanged.

The batch runs 31011 to 31014 in order. Each 300 s probe has eight 12 GiB
holds of 8 s starting at 12 s and spaced 36 s apart. It measures 16 directed
transitions, including the six normal-state edges between cuts 14, 16 and
18, and the wider 16 to 12 and 16 to 20 excursions and returns. Probe order
is mirrored within each pressure level. The two low pressure probes use 0.18
requests/s and 45 s warmup. Both other probes use 0.60 requests/s and 75 s
warmup. Require higher mean observed pre-move KV use at the higher arrival
rate. Use the maximum of the four measured total durations and the maximum
of the four residual durations separately. This is an empirical guard.
The cost probe alone prescribes moves. Only completed steady-state fixed
calibrations supply rates. Wide moves have cost evidence alone. Missing rates
or costs preclude optional moves. Forced moves still need deadline and
capacity evidence or the attempt fails. Inventory missing rates and improving
edges in profile.json before interpreting coverage.

Only after audit may the batch run one D-Full calibration with the exact
41001 H12 inputs. The batch never launches held-out runs. Inspect progress.json
and the per-seed logs. A STOP file prevents the next launch. Rerunning the
same command validates completed cells and refuses to overwrite any attempt.
Keep failures. An occupied device or changed version stops the batch.

### Pre-registered primary H12 evaluation

Freeze matrix.json, deployment revision, cost profile hash and input hashes
before evaluation. Each of the eight paired seeds 51001 through 51008 has
five cells in rotating order, for 40 runs in total. Fixed cuts 14/18, 16/16
and 18/14 each run independently. D-Capacity and D-Full start at 16/16.
Each matrix cell records the method and first-stage layer count. All groups
share elastic KV, 4096 blocks, the same 0.60 requests/s open loop, 2048
input and 512 output tokens, and 75 s warmup. Both dynamic methods project
all 15 even cuts. S-Cal was selected independently from the fixed feasible
set. Do not report it as the best held-out split. D-Full needs coverage
review before formal execution. Audit repeated measured transition costs and
independent backlogged steady rates separately for each state and cut.
In particular 12/20 and 20/12 need rate evidence beyond their move timings. No automated held-out launch is provided.

The primary contrast is D-Full against S-Cal. Report the mean of the eight
paired percentage changes in output tokens/s in [0,600) and every seed pair.
Report all three fixed results and both dynamic methods per seed. Never stop on effect size or change the load
based on a result. Report Goodput with TTFT <= 1500 ms and TPOT <= 100 ms,
p50/p95/p99 latencies, backlog, recomputations, actual held GiB-seconds,
handoff delays, misses, migration time and pauses. Track drain outcomes
separately up to 600 s. Require all four physical 12 GiB handoffs at
100/200/300/400 s on ranks 1/0/1/0 within 15 s and each hold within 0.5 s
of 80 s, 1% aggregate coverage tolerance, complete streams and KV recovery.
Report failed cells and withhold the complete paired claim on missing data.
Never recode infeasibility as zero throughput. Separate any protocol F,
other loads or policy extensions into their own pre-registered comparisons.
