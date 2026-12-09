#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$(git branch --show-current)" = experiment/preemptible-cloud-edge-pp
out="${1:?usage: run_capacity_pilot.sh NEW_RESULT_DIR [MODEL_PATH]}"
model="${2:-/workspace/model/Llama-3.1-8B}"
mkdir "$out"
exec >"$out/campaign.log" 2>&1
exec 9>runtime/experiments/preemptible-cloud-edge-pp.lock
flock -n 9 || { echo 'Another PP campaign holds the lock'; exit 1; }
printf '%s\n' "$$" > "$out/campaign.pid"
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
python="$PWD/.venv/bin/python"
# Screening only: steady rank-1 MPS cap isolates compute capacity.
# Percent is the configured SM limit, not measured model throughput.
for spec in H0:100 P30:30; do
  state="${spec%:*}"
  pct="${spec#*:}"
  "$python" -c 'import sys; from benchmarks.dynamic_pp import gpu_control as gpu; gpu.ENVIRONMENTS[sys.argv[1]] = ((100, int(sys.argv.pop(2))), None, None); sys.argv.pop(1); gpu.main()' \
    "$state" "$pct" apply --environment "$state" --state-dir "$out/control-$state" -- \
    "$python" -m benchmarks.dynamic_pp.partition_search --model "$model" \
    --environment "$state" --output-dir "$out/$state" --port 18643 \
    --partitions 14/18 16/16 18/14 20/12 22/10 24/8 \
    --input-lengths 512 --concurrencies 16 --fixed-blocks 4096 \
    --warmup 12 --duration 24 --load-timeout 480 --request-timeout 40
done
echo 'CAPACITY_PILOT_FINISHED'
