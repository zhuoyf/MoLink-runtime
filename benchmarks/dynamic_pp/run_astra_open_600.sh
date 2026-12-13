#!/bin/bash
set -euo pipefail
dir="${1:?new output directory}"
seed="${2:-72435}"
rate="${3:-0.60}"
mode="${4:-compare}"
exec 9>runtime/experiments/preemptible-cloud-edge-pp.lock
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || {
  echo 'GPUs busy; no trial started' >&2; exit 1;
}
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$NO_PROXY}"
mkdir -p "$dir"
.venv/bin/python -m benchmarks.dynamic_pp.gpu_control apply --environment H0 --state-dir "$dir/control" -- bash -c '
set -euo pipefail
d="$1"; seed="$2"; rate="$3"; mode="$4"
common=(--model /workspace/model/Llama-3.1-8B --port 18643 --fixed-blocks 4096
        --reserve-mib 12288 --warmup 20 --load-timeout 350 --request-timeout 480
        --input-length 2048 --output-length 512 --concurrency 20 --seed "$seed"
        --resize-grace 2 --recompute-shrink --handoff-deadline 15
        --partitions 16/16)
run() {
  if [[ "$mode" != light-queue ]]; then
    set -- --request-rate "$rate" "$@"
  fi
  .venv/bin/python -m benchmarks.dynamic_pp.preemptible_vram "${common[@]}" "$@"
}
stress=(--period 100 --reserve-rank -1 1 0 1 0 -1)
case "$mode" in
  compare)
    run --method static --period 600 --reserve-rank -1 --output-dir "$d/no-reclaim"
    run --method dynamic "${stress[@]}" --output-dir "$d/dynamic-reclaim"
    run --method static "${stress[@]}" --output-dir "$d/static-reclaim"
    ;;
  saturation)
    run --method dynamic "${stress[@]}" --warmup 75 --request-timeout 900         --stop-at-cutoff --throughput-bin-seconds 1 --output-dir "$d/dynamic-reclaim"
    ;;
  light-queue)
    run --method dynamic "${stress[@]}" --target-waiting 2 --warmup 75 \
        --stop-at-cutoff --throughput-bin-seconds 1 --output-dir "$d/dynamic-reclaim"
    ;;
  *) exit 2 ;;
esac
' _ "$dir" "$seed" "$rate" "$mode"
echo ASTRA_OPEN_600_FINISHED
