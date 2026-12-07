#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

stream_duty="${CROSSHOST_STREAM_DUTY:-}"
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${CROSSHOST_MPS_PERCENTAGE:-100}"
if [[ -z "$stream_duty" && "$CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" == 100 ]]; then
  exec "$@"
fi

control_dir="$(mktemp -d)"
export CUDA_MPS_PIPE_DIRECTORY="$control_dir/pipe"
export CUDA_MPS_LOG_DIRECTORY="$control_dir/log"
mkdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
stream_pid=
child_pid=
cleanup() {
  trap '' TERM INT
  if [[ -n "$child_pid" ]]; then kill "$child_pid" 2>/dev/null || true; fi
  if [[ -n "$stream_pid" ]]; then
    kill "$stream_pid" 2>/dev/null || true
    wait "$stream_pid" 2>/dev/null || true
  fi
  nvidia-cuda-mps-control <<<quit || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
nvidia-cuda-mps-control -d

if [[ -n "$stream_duty" ]]; then
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${CROSSHOST_STREAM_MPS:-25}" .venv/bin/python \
    -m benchmarks.dynamic_pp.memory_stream --duty "$stream_duty" \
    --ready "$control_dir/ready" --clients "${CROSSHOST_STREAM_CLIENTS:-1}" &
  stream_pid=$!
  for ((attempt=0; attempt<240; attempt++)); do
    if [[ -s "$control_dir/ready" ]]; then break; fi
    kill -0 "$stream_pid"
    sleep 0.25
  done
  test -s "$control_dir/ready"
  cat "$control_dir/ready"
  printf '\n'
  test -n "$(nvidia-cuda-mps-control <<<get_server_list)"
fi

"$@" &
child_pid=$!
if [[ -n "$stream_pid" ]]; then
  wait -n "$child_pid" "$stream_pid"
else
  wait "$child_pid"
fi
