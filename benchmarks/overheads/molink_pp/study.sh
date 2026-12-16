#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Sequential local measurements. An incomplete trial requires explicit inspection.
set -euo pipefail

model="${1:?provide a local Llama-3.1-8B checkpoint}"
root="${2:?provide the directory containing profile/}"
shift 2
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
port="${MOLINK_PORT:-27410}"
runner=(.venv/bin/python -u -m benchmarks.overheads.molink_pp.campaign)
if (( $# == 0 )); then
    set -- grid main open steady rapid edge even
fi

for study in "$@"; do
    if [[ "$study" == even ]] && .venv/bin/python -c \
        'import json,sys
with open(sys.argv[1]) as f:
    sys.exit(0 if json.load(f)["static"] == 16 else 1)' "$root/grid/selection.json"; then
        echo "Equal split is already the static reference"
        continue
    fi
    folder="$root/$study"
    if [[ ! -f "$folder/manifest.json" ]]; then
        "${runner[@]}" freeze "$study" --root "$root" --units 7
    fi
    "${runner[@]}" run "$study" --root "$root" --model "$model" --port "$port" \
        2>&1 | tee -a "$folder/run.log"
    if [[ "$study" == grid && ! -f "$folder/selection.json" ]]; then
        "${runner[@]}" select grid --root "$root" | tee "$folder/selection.log"
    fi
    .venv/bin/python -m benchmarks.overheads.molink_pp.analyze "$study" \
        --root "$root" --output "$root/tables/$study" >"$folder/analysis.log"
    echo "Verified $study at $(date -u +%FT%TZ)"
done
