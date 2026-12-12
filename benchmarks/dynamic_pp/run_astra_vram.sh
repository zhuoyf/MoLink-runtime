#!/bin/bash
set -euo pipefail
mode="${1:?screen, pilot, full, or open}"
dir="${2:?new output directory}"
seed="${3:-93874}"
reserve="${4:-12288}"
conc="${5:-20}"
period="${6:-90}"
exec 9>runtime/experiments/preemptible-cloud-edge-pp.lock
flock -w 14400 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || {
  echo 'GPUs busy; no trial started' >&2
  exit 1
}
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
mkdir -p "$dir"
.venv/bin/python -m benchmarks.dynamic_pp.gpu_control apply --environment H0 --state-dir "$dir/control" -- bash -c '
set -euo pipefail
mode="$1"; d="$2"; seed="$3"; reserve="$4"; conc="$5"; period="$6"
common=(--model /workspace/model/Llama-3.1-8B --port 18643 --fixed-blocks 4096
        --reserve-mib "$reserve" --warmup 20 --load-timeout 350 --request-timeout 240
        --input-length 2048 --output-length 512 --concurrency "$conc" --seed "$seed")
run() { .venv/bin/python -m benchmarks.dynamic_pp.preemptible_vram "${common[@]}" "$@"; }
if [[ "$mode" == screen ]]; then
  common+=(--period 55 --steady --method static)
  run --reserve-rank 1 --partitions 16/16 18/14 20/12 14/18 --output-dir "$d/steady-1"
  run --reserve-rank 0 --partitions 16/16 14/18 12/20 18/14 --output-dir "$d/steady-0"
  run --reserve-rank -1 --partitions 16/16 14/18 18/14 12/20 20/12 --output-dir "$d/steady--1"
  exit
fi
common+=(--period "$period" --reserve-rank -1 1 0 1 0 -1 --resize-grace 2
         --recompute-shrink --handoff-deadline 15)
case "$mode" in
  pilot) fixed=(16/16 14/18 18/14) ;;
  full) fixed=(12/20 20/12 10/22 22/10 8/24 24/8 6/26 26/6 4/28 28/4 2/30 30/2) ;;
  open) fixed=("${ASTRA_FIXED_CUT:?set this to the best qualified fixed partition}"); common+=(--request-rate 0.45) ;;
  *) echo "Invalid mode $mode" >&2; exit 2 ;;
esac
run --method static --partitions "${fixed[@]}" --output-dir "$d/static"
if [[ "$mode" != full ]]; then
  run --method dynamic --partitions 16/16 --output-dir "$d/dynamic"
fi
' _ "$mode" "$dir" "$seed" "$reserve" "$conc" "$period"
echo ASTRA_VRAM_FINISHED
