#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PATH="$ROOT/.venv/bin:$PATH"
MODEL="${1:?Usage: bash scripts/serve.sh MODEL [vllm serve options]}"
shift

mode="${MOLINK_MODE:-}"
matched=0
if [[ -n "$mode" ]]; then
  export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_BATCH_INVARIANT=1
  export VLLM_PP_RECONFIGURE_ENABLED=1 VLLM_PP_RECONFIGURE_ONLINE=1
  export VLLM_SERVER_DEV_MODE=1 HETVLLM_RESOURCE_MONITOR=1
  export VLLM_USE_FLASHINFER_SAMPLER=0 HETVLLM_PP_LINK=0 HETVLLM_TOK_TAIL=0
  export HETVLLM_TPC=0 HETVLLM_NET_BW_MBPS=0
  unset HETVLLM_SCHED_CTRL HETVLLM_PP_TRACE HETVLLM_PROF_STEPS HETVLLM_LINK_STATS
  case "$mode" in
    native|native-matched)
      export VLLM_PP_RECONFIGURE_ENABLED=0 VLLM_PP_RECONFIGURE_ONLINE=0
      export VLLM_SERVER_DEV_MODE=0 HETVLLM_RESOURCE_MONITOR=0
      if [[ "$mode" == native ]]; then
        unset VLLM_BATCH_INVARIANT VLLM_USE_FLASHINFER_SAMPLER
      else
        matched=1
      fi
      ;;
    molink-static)
      export VLLM_SERVER_DEV_MODE=0 HETVLLM_RESOURCE_MONITOR=0
      ;;
    observe)
      if [[ -z "${VLLM_PP_ADAPTIVE_PROFILE:-}" && -z "${VLLM_PP_ADAPTIVE_MODE:-}" ]]; then
        export VLLM_PP_ADAPTIVE_MODE=static
      fi
      ;;
    manual)
      unset VLLM_PP_ADAPTIVE_PROFILE VLLM_PP_ADAPTIVE_MODE
      ;;
    adaptive)
      if [[ -z "${VLLM_PP_ADAPTIVE_PROFILE:-}" && "${VLLM_PP_ADAPTIVE_MODE:-}" != oracle-replay ]]; then
        echo "Adaptive mode requires VLLM_PP_ADAPTIVE_PROFILE or oracle-replay" >&2
        exit 2
      fi
      ;;
    *)
      echo "Invalid MOLINK_MODE '$mode' (native, native-matched, molink-static, observe, manual, adaptive)" >&2
      exit 2
      ;;
  esac
fi

export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
export VLLM_PP_RECONFIGURE_ENABLED="${VLLM_PP_RECONFIGURE_ENABLED:-1}"
export VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-$VLLM_PP_RECONFIGURE_ENABLED}"
export VLLM_PP_RECONFIGURE_ONLINE="${VLLM_PP_RECONFIGURE_ONLINE:-$VLLM_PP_RECONFIGURE_ENABLED}"
if [[ "$VLLM_PP_RECONFIGURE_ENABLED" == 0 ]]; then
  export VLLM_PP_RECONFIGURE_ONLINE=0
fi
export VLLM_PP_RECONFIGURE_KV_TRANSPORT="${VLLM_PP_RECONFIGURE_KV_TRANSPORT:-pp}"
export VLLM_PP_RECONFIGURE_STACK_SIZE="${VLLM_PP_RECONFIGURE_STACK_SIZE:-2}"
if [[ "$mode" != native ]]; then
  export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-$VLLM_PP_RECONFIGURE_ONLINE}"
  export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
fi
export HETVLLM_PP_LINK="${HETVLLM_PP_LINK:-0}"
export HETVLLM_RESOURCE_MONITOR="${HETVLLM_RESOURCE_MONITOR:-$VLLM_PP_RECONFIGURE_ENABLED}"
export HETVLLM_RESOURCE_MONITOR_INTERVAL="${HETVLLM_RESOURCE_MONITOR_INTERVAL:-2}"
export VLLM_PP_RECONFIGURE_LOG_DIR="${VLLM_PP_RECONFIGURE_LOG_DIR:-runtime/migrations}"

runtime_args=()
if [[ "$VLLM_PP_RECONFIGURE_ENABLED" == 1 || "$matched" == 1 ]]; then
  runtime_args+=(--enforce-eager)
fi
if [[ "$VLLM_PP_RECONFIGURE_ONLINE" == 1 || "$matched" == 1 ]]; then
  runtime_args+=(--attention-backend TRITON_ATTN)
fi

exec .venv/bin/vllm serve "$MODEL" \
  --host 127.0.0.1 --port "${MOLINK_PORT:-8000}" \
  --tensor-parallel-size 1 --pipeline-parallel-size 2 \
  --distributed-executor-backend mp --dtype bfloat16 \
  --generation-config vllm "${runtime_args[@]}" "$@"
