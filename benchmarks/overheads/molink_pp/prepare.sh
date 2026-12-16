#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Run on an idle pair of GPUs from the root of the vLLM checkout.
set -euo pipefail

model="$(realpath "${1:?provide a local Llama-3.1-8B checkpoint}")"
root="${2:?provide an output directory}"
mkdir -p "$root"
dir="$(realpath "$root")/profile"
mkdir "$dir"  # Never overwrite a calibration run.
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export VLLM_PP_LAYER_PARTITION=16,16 VLLM_PP_RECONFIGURE_DIAGNOSTICS=1
export HETVLLM_RESOURCE_MONITOR_INTERVAL=0.5 HETVLLM_RESOURCE_TIMING_STRIDE=1
export VLLM_PP_ADAPTIVE_WINDOW=15 VLLM_PP_ADAPTIVE_INTERVAL=5
export MOLINK_PORT="${MOLINK_PORT:-27410}" MOLINK_MODE=manual
export VLLM_PP_RECONFIGURE_LOG_DIR="$dir/migrations"
url="http://127.0.0.1:$MOLINK_PORT"
python_bin=.venv/bin/python

"$python_bin" -c 'import socket,sys
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", int(sys.argv[1])))' "$MOLINK_PORT"

VLLM_BATCH_INVARIANT=1 "$python_bin" -m torch.distributed.run --standalone \
    --nproc-per-node 2 -m vllm.distributed.pp_reconfigure.network_profile \
    --output "$dir/network.json" >"$dir/network.log" 2>&1
bash scripts/serve.sh "$model" --served-model-name llama31 --max-model-len 4096 \
    --max-num-seqs 16 --max-num-batched-tokens 512 --block-size 16 \
    --no-enable-prefix-caching --num-gpu-blocks-override 2048 \
    --gpu-memory-utilization 0.8 --shutdown-timeout 40 --disable-uvicorn-access-log \
    >"$dir/server.log" 2>&1 &
api_pid=$!
stop_calibration_service() {
    if kill -0 "$api_pid" 2>/dev/null; then
        kill -TERM "$api_pid"
    fi
    wait "$api_pid"
}
trap stop_calibration_service EXIT
for ((attempt = 0; attempt < 240; attempt++)); do
    kill -0 "$api_pid"
    if curl -fs --max-time 2 "$url/health" >/dev/null; then
        break
    fi
    sleep 1
done
curl -fsS --max-time 3 "$url/health" >/dev/null
"$python_bin" -m vllm.distributed.pp_reconfigure.profile --url "$url" \
    --model "$model" --stack 2 --out "$dir" \
    --config benchmarks/overheads/molink_pp/plan.json | tee "$dir/calibration.log"
"$python_bin" -m benchmarks.overheads.molink_pp.workload --url "$url" \
    --output "$dir/reference.json" | tee "$dir/reference.log"
"$python_bin" -m benchmarks.overheads.molink_pp.capacity --url "$url" \
    --output "$dir/capacity.json" | tee "$dir/capacity.log"
"$python_bin" -m benchmarks.overheads.molink_migration_check --url "$url" \
    --model llama31 --gate --diagnostics --empty-boundaries 14 16 \
    --loaded-boundaries 18 16 --input-len 128 --output-len 64 >"$dir/kvcheck.log"
tail -1 "$dir/kvcheck.log"
