#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PATH="$ROOT/.venv/bin:$PATH"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
MODEL="${1:?Usage: bash scripts/serve.sh MODEL [vllm serve options]}"
shift

mode="${MOLINK_MODE:-}"
eager=0
backend=""
fail() { printf '%s\n' "$*" >&2; exit 2; }

export MOLINK_SECURITY="${MOLINK_SECURITY-plain}"
edge_pp=2
case "$MOLINK_SECURITY" in
  plain) ;;
  scx)
    [[ -n "${MOLINK_SCX_TLS_DIR:-}" ]] || fail "scx requires MOLINK_SCX_TLS_DIR"
    edge_pp="${MOLINK_SCX_EDGE_PP-1}"
    case "$edge_pp" in
      1)
        [[ -z "$mode" || "$mode" == native-matched ]] ||
          fail "MoLink migration needs MOLINK_SCX_EDGE_PP=2 on the trusted edge"
        mode=native-matched
        ;;
      2)
        [[ "$mode" != native ]] || fail "scx requires eager MRv2"
        mode="${mode:-molink-static}"
        if [[ "$mode" != native-matched ]]; then
          export VLLM_PP_RECONFIGURE_KV_TRANSPORT="${VLLM_PP_RECONFIGURE_KV_TRANSPORT-mtls}"
          [[ "$VLLM_PP_RECONFIGURE_KV_TRANSPORT" == mtls ]] || fail "scx migration requires mtls"
        fi
        ;;
      *) fail "MOLINK_SCX_EDGE_PP must be 1 or 2" ;;
    esac
    # No remote rank, process group or scheduler traffic on the cloud link.
    export MOLINK_MODE="$mode" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
    export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME='=lo' NCCL_IB_DISABLE=1
    ;;
  *) fail "MOLINK_SECURITY must be plain or scx" ;;
esac

case "$mode" in
  native|native-matched)
    export VLLM_PP_RECONFIGURE_ENABLED=0 VLLM_PP_RECONFIGURE_ONLINE=0
    export VLLM_SERVER_DEV_MODE=0 HETVLLM_RESOURCE_MONITOR=0
    unset VLLM_USE_V2_MODEL_RUNNER VLLM_BATCH_INVARIANT VLLM_USE_FLASHINFER_SAMPLER
    ;;
  molink-static|monitor-only|observe|manual|adaptive)
    export VLLM_PP_RECONFIGURE_ENABLED=1 VLLM_PP_RECONFIGURE_ONLINE=1
    export VLLM_SERVER_DEV_MODE=1 HETVLLM_RESOURCE_MONITOR=1
    if [[ "$mode" != manual && "$mode" != adaptive ]]; then
      export VLLM_SERVER_DEV_MODE=0
    fi
    if [[ "$mode" == molink-static ]]; then
      export HETVLLM_RESOURCE_MONITOR=0
    elif [[ "$mode" == manual ]]; then
      export HETVLLM_RESOURCE_MONITOR="${MOLINK_RESOURCE_MONITOR:-1}"
    fi
    ;;
  "")
    export VLLM_PP_RECONFIGURE_ENABLED="${VLLM_PP_RECONFIGURE_ENABLED:-1}"
    export VLLM_PP_RECONFIGURE_ONLINE="${VLLM_PP_RECONFIGURE_ONLINE:-$VLLM_PP_RECONFIGURE_ENABLED}"
    export VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-$VLLM_PP_RECONFIGURE_ENABLED}"
    export HETVLLM_RESOURCE_MONITOR="${HETVLLM_RESOURCE_MONITOR:-$VLLM_PP_RECONFIGURE_ENABLED}"
    ;;
  *) fail "Invalid MOLINK_MODE '$mode' (native, native-matched, molink-static, monitor-only, observe, manual, adaptive)" ;;
esac

if [[ -n "$mode" ]]; then
  export HETVLLM_PP_LINK=0 HETVLLM_TOK_TAIL=0 HETVLLM_TPC=0 HETVLLM_NET_BW_MBPS=0
  unset HETVLLM_SCHED_CTRL HETVLLM_PP_TRACE HETVLLM_PROF_STEPS HETVLLM_LINK_STATS
  case "$mode" in
    observe)
      [[ -f "${VLLM_PP_ADAPTIVE_PROFILE:-}" ]] || fail "Observe mode requires VLLM_PP_ADAPTIVE_PROFILE"
      export VLLM_PP_ADAPTIVE_MODE="${VLLM_PP_ADAPTIVE_MODE:-full}"
      case "$VLLM_PP_ADAPTIVE_MODE" in
        full|compute-only|compute-kv|cost-aware) ;;
        *) fail "Observe mode requires a predictive VLLM_PP_ADAPTIVE_MODE" ;;
      esac
      unset VLLM_PP_ADAPTIVE_REPLAY
      ;;
    adaptive)
      if [[ "${VLLM_PP_ADAPTIVE_MODE:-}" == oracle-replay ]]; then
        [[ -f "${VLLM_PP_ADAPTIVE_REPLAY:-}" ]] || fail "Oracle replay requires VLLM_PP_ADAPTIVE_REPLAY"
      else
        [[ -f "${VLLM_PP_ADAPTIVE_PROFILE:-}" ]] || fail "Adaptive mode requires VLLM_PP_ADAPTIVE_PROFILE"
        unset VLLM_PP_ADAPTIVE_REPLAY
      fi
      ;;
    *)
      unset VLLM_PP_ADAPTIVE_PROFILE VLLM_PP_ADAPTIVE_MODE VLLM_PP_ADAPTIVE_CONFIG VLLM_PP_ADAPTIVE_REPLAY
      ;;
  esac
fi

if [[ "$VLLM_PP_RECONFIGURE_ENABLED" == 0 ]]; then
  export VLLM_PP_RECONFIGURE_ONLINE=0
fi
if [[ "$mode" != native ]]; then
  export VLLM_USE_V2_MODEL_RUNNER="${MOLINK_RUNNER_V2:-${VLLM_USE_V2_MODEL_RUNNER:-1}}"
  invariant="$VLLM_PP_RECONFIGURE_ONLINE"
  [[ "$mode" != native-matched ]] || invariant=1
  export VLLM_BATCH_INVARIANT="${MOLINK_BATCH_INVARIANT:-${VLLM_BATCH_INVARIANT:-$invariant}}"
  export VLLM_USE_FLASHINFER_SAMPLER="${MOLINK_FLASHINFER_SAMPLER:-${VLLM_USE_FLASHINFER_SAMPLER:-0}}"
fi
if [[ "$VLLM_PP_RECONFIGURE_ENABLED" == 1 || "$mode" == native-matched ]]; then
  eager=1
fi
if [[ "$VLLM_PP_RECONFIGURE_ONLINE" == 1 || "$mode" == native-matched ]]; then
  backend=TRITON_ATTN
fi
eager="${MOLINK_EAGER:-$eager}"
backend="${MOLINK_ATTENTION_BACKEND:-$backend}"
if [[ "$VLLM_PP_RECONFIGURE_ONLINE" == 1 ]] &&
   [[ "$VLLM_USE_V2_MODEL_RUNNER" != 1 || "$VLLM_BATCH_INVARIANT" != 1 ||
      "$VLLM_USE_FLASHINFER_SAMPLER" != 0 || "$eager" != 1 || "$backend" != TRITON_ATTN ]]; then
  fail "Online migration requires V2, eager, batch invariance, TRITON_ATTN and the default sampler"
fi
[[ "$eager" == 0 || "$eager" == 1 ]] || fail "MOLINK_EAGER must be 0 or 1"
for key in VLLM_PP_RECONFIGURE_ENABLED VLLM_PP_RECONFIGURE_ONLINE VLLM_PP_RECONFIGURE_DIAGNOSTICS \
  VLLM_USE_V2_MODEL_RUNNER VLLM_BATCH_INVARIANT VLLM_USE_FLASHINFER_SAMPLER HETVLLM_RESOURCE_MONITOR; do
  case "${!key-}" in
    ''|0|1) ;;
    *) fail "$key must be 0 or 1" ;;
  esac
done

export HETVLLM_PP_LINK="${HETVLLM_PP_LINK:-0}"
export HETVLLM_RESOURCE_MONITOR_INTERVAL="${HETVLLM_RESOURCE_MONITOR_INTERVAL:-2}"
export VLLM_PP_RECONFIGURE_STACK_SIZE="${VLLM_PP_RECONFIGURE_STACK_SIZE:-2}"
export VLLM_PP_RECONFIGURE_KV_TRANSPORT="${VLLM_PP_RECONFIGURE_KV_TRANSPORT-pp}"
case "$VLLM_PP_RECONFIGURE_KV_TRANSPORT" in
  pp|nixl) ;;
  mtls)
    [[ "$VLLM_PP_RECONFIGURE_ENABLED" == 1 ]] || fail "mtls requires MoLink migration"
    [[ -n "${VLLM_PP_RECONFIGURE_KV_TLS_DIR:-}" ]] || fail "mtls requires VLLM_PP_RECONFIGURE_KV_TLS_DIR"
    ;;
  *) fail "VLLM_PP_RECONFIGURE_KV_TRANSPORT must be pp, nixl or mtls" ;;
esac
export VLLM_PP_RECONFIGURE_LOG_DIR="${VLLM_PP_RECONFIGURE_LOG_DIR:-runtime/migrations}"

runtime_args=()
if [[ "$MOLINK_SECURITY" == scx ]]; then
  runtime_args+=(--no-enable-prefix-caching --shutdown-timeout 15)
fi
[[ "$eager" == 0 ]] || runtime_args+=(--enforce-eager)
[[ -z "$backend" ]] || runtime_args+=(--attention-backend "$backend")
command=(.venv/bin/vllm serve "$MODEL"
  --host 127.0.0.1 --port "${MOLINK_PORT:-8000}"
  --tensor-parallel-size 1 --pipeline-parallel-size "$edge_pp"
  --distributed-executor-backend mp --dtype bfloat16
  --generation-config vllm "${runtime_args[@]}")
printf 'MoLink effective configuration (%s)\n' "${mode:-environment}" >&2
for key in MOLINK_SECURITY MOLINK_SCX_PERMUTATION CUDA_VISIBLE_DEVICES NCCL_BUFFSIZE NCCL_P2P_DISABLE NCCL_SHM_DISABLE \
  VLLM_MQ_MAX_CHUNK_BYTES_MB VLLM_USE_V2_MODEL_RUNNER VLLM_BATCH_INVARIANT VLLM_USE_FLASHINFER_SAMPLER \
  VLLM_PP_LAYER_PARTITION VLLM_PP_RECONFIGURE_ENABLED VLLM_PP_RECONFIGURE_ONLINE \
  VLLM_PP_RECONFIGURE_STACK_SIZE VLLM_PP_RECONFIGURE_KV_TRANSPORT \
  VLLM_PP_RECONFIGURE_KV_HOST VLLM_PP_RECONFIGURE_KV_PORT \
  VLLM_PP_RECONFIGURE_LOG_DIR VLLM_PP_RECONFIGURE_DIAGNOSTICS VLLM_SERVER_DEV_MODE \
  HETVLLM_RESOURCE_MONITOR HETVLLM_RESOURCE_MONITOR_INTERVAL HETVLLM_RESOURCE_TIMING_STRIDE \
  HETVLLM_RESOURCE_MONITOR_LOG VLLM_PP_ADAPTIVE_MODE VLLM_PP_ADAPTIVE_PROFILE \
  VLLM_PP_ADAPTIVE_REPLAY VLLM_PP_ADAPTIVE_CONFIG VLLM_PP_ADAPTIVE_INTERVAL VLLM_PP_ADAPTIVE_WINDOW; do
  printf '  %s=%q\n' "$key" "${!key:-<default>}" >&2
done
printf '  %q' "${command[@]}" >&2
printf '\n' >&2
exec "${command[@]}" "$@"
