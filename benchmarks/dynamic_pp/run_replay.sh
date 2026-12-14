#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# One matched PP2 replay. No clock changes. The controller owns its MPS pipe.
set -euo pipefail
dir="${1:?new trial directory}"
events="${2:?events.json}"
requests="${3:?requests.jsonl}"
method="${4:?static, dynamic, full or profile-moves}"
seed="${5:?trace seed}"
shift 5
extra=()
case "$method" in
    static|dynamic|profile-moves) ;;
    full) extra=(--reclaim-profile "${RECLAIM_PROFILE:?set RECLAIM_PROFILE for full}") ;;
    *) exit 2 ;;
esac
[[ -f "$events" && -f "$requests" ]]
[[ $# -gt 0 ]] || set -- 16/16
test -z "$(git status --porcelain --untracked-files=all)"
mkdir -p runtime/experiments
exec 9>>runtime/experiments/preemptible-cloud-edge-pp.lock
flock -n 9
mkdir "$dir"
snapshot() {
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
}
snapshot | tee "$dir/before.txt"
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
test -z "$busy" || { echo 'GPUs busy' >&2; exit 1; }
trap 'snapshot | tee "$dir/after.txt"' EXIT
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
.venv/bin/python -m benchmarks.dynamic_pp.gpu_control apply \
    --environment H0 --state-dir "$dir/control" -- \
    .venv/bin/python -m benchmarks.dynamic_pp.preemptible_vram \
    --model /workspace/model/Llama-3.1-8B --port 18643 --fixed-blocks 4096 \
    --warmup "${WARMUP_S:-75}" --load-timeout 900 --request-timeout 480 --drain-seconds 600 \
    --input-length 2048 --output-length 512 --concurrency 20 --seed "$seed" \
    --resize-grace 2 --recompute-shrink --partitions "$@" \
    --throughput-bin-seconds 1 --events "$events" --trace "$requests" \
    --method "$method" "${extra[@]}" --output-dir "$dir/$method"
