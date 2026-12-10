#!/bin/bash
set -euo pipefail
mode="${1:?smoke, pilot, full, notice, long-steady or long-online}"
dir="${2:?new output directory}"
exec 9>runtime/experiments/preemptible-cloud-edge-pp.lock
flock -w 4800 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || {
  echo 'GPUs busy; no trial started' >&2
  exit 1
}
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
py=.venv/bin/python
mkdir -p "$dir"
"$py" -m benchmarks.dynamic_pp.gpu_control apply --environment H0 --state-dir "$dir/control" -- bash -c '
set -euo pipefail
mode="$1"; d="$2"; py=.venv/bin/python
common=(--model /workspace/model/Llama-3.1-8B --port 18643 --fixed-blocks 4096
        --reserve-mib 11264 --reserve-rank -1 1 0 -1 --warmup 20 --load-timeout 350)
test_run() {
  "$py" -m benchmarks.dynamic_pp.preemptible_vram "${common[@]}" "$@"
}
case "$mode" in
  smoke)
    test_run --method dynamic --output-dir "$d/dynamic" --partitions 16/16 \
      --period 25 --input-length 512 --output-length 256 --concurrency 16
    ;;
  notice)
    common+=(--period 45 --input-length 1024 --output-length 1024 --concurrency 24 --seed 93871)
    test_run --method static --output-dir "$d/static-reactive" --partitions 16/16
    test_run --method static --output-dir "$d/static-notice" --partitions 16/16 --notice-seconds 8
    test_run --method dynamic --output-dir "$d/dynamic-notice" --partitions 16/16 --notice-seconds 8
    test_run --method dynamic --output-dir "$d/dynamic-reactive" --partitions 16/16
    ;;
  long-steady)
    common+=(--input-length 2048 --output-length 512 --concurrency 24 --seed 93873)
    for rank in -1 1 0; do
      test_run --steady --reserve-rank "$rank" --period 55 --method static \
        --partitions 16/16 14/18 18/14 12/20 20/12 --output-dir "$d/steady-$rank"
    done
    ;;
  long-online)
    common+=(--input-length 2048 --output-length 512 --concurrency 24 --seed 93873 --period 65)
    test_run --method static --output-dir "$d/static" --partitions 16/16 14/18 18/14 12/20 20/12
    test_run --method dynamic --output-dir "$d/dynamic" --partitions 16/16
    ;;
  pilot|full)
    common+=(--period 45 --input-length 1024 --output-length 1024 --concurrency 24 --seed 93871)
    test_run --method dynamic --output-dir "$d/dynamic" --partitions 16/16
    if [[ "$mode" == pilot ]]; then
      cuts=(16/16 14/18 18/14)
    else
      cuts=(16/16 14/18 18/14 12/20 20/12 10/22 22/10 8/24 24/8
            6/26 26/6 4/28 28/4 2/30 30/2)
    fi
    test_run --method static --output-dir "$d/static" --partitions "${cuts[@]}"
    ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
' _ "$mode" "$dir"
echo VRAM_CAPACITY_CAMPAIGN_FINISHED
