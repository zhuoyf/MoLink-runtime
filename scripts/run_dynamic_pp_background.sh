#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
model="${MOLINK_CAMPAIGN_MODEL:-/workspace/model/Llama-3.1-8B}"
run_dir="$(realpath -m -- "${MOLINK_CAMPAIGN_DIR:-runtime/experiments/local-3090ti-heterogeneous-pp/worker-mps-rerun}")"
log="$run_dir/campaign.log"
module=benchmarks.dynamic_pp.campaign

campaign_pid() {
    local pid index has_module=0 has_directory=0
    local -a command_line
    [[ -r "$run_dir/campaign.pid" ]] || return 1
    read -r pid < "$run_dir/campaign.pid" || return 1
    [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/cmdline" ]] || return 1
    mapfile -d '' -t command_line 2>/dev/null < "/proc/$pid/cmdline" || return 1

    for ((index = 0; index < ${#command_line[@]}; ++index)); do
        case "${command_line[index]}" in
            --inside) return 1 ;;
            -m)
                if [[ "${command_line[index + 1]:-}" == "$module" ]]; then
                    has_module=1
                fi
                ;;
            --output-dir)
                if [[ "${command_line[index + 1]:-}" == "$run_dir" ]]; then
                    has_directory=1
                fi
                ;;
        esac
    done
    [[ "$has_module" == 1 && "$has_directory" == 1 ]] || return 1
    printf '%s\n' "$pid"
}

case "${1:-start}" in
    start)
        mkdir -p -- "$run_dir"
        exec 9>"$run_dir/.campaign-launch.lock"
        flock 9
        if pid="$(campaign_pid)"; then
            printf 'Campaign already active (PID %s). Log %s\n' "$pid" "$log"
            exit 0
        fi

        [[ -r "$model/config.json" && -x .venv/bin/python ]] || {
            printf 'Model or repository Python environment is missing.\n' >&2
            exit 1
        }
        setsid --fork --wait uv run --no-sync .venv/bin/python -m "$module" \
            --model "$model" --output-dir "$run_dir" \
            --poll-seconds 30 --idle-samples 2 --retry-failed \
            >>"$log" 2>&1 </dev/null 9>&- &
        launcher=$!
        for ((attempt = 0; attempt < 90; ++attempt)); do
            if pid="$(campaign_pid)"; then
                printf 'Campaign active (PID %s). Log %s\n' "$pid" "$log"
                exit 0
            fi
            kill -0 "$launcher" 2>/dev/null || break
            sleep 1
        done
        printf 'Campaign startup has not been confirmed. Inspect %s\n' "$log" >&2
        exit 1
        ;;
    status)
        if pid="$(campaign_pid)"; then
            ps -p "$pid" -o pid,etime,stat
            tail -n 5 -- "$log"
        else
            printf 'Campaign inactive. Log %s\n' "$log"
            exit 1
        fi
        ;;
    *)
        printf 'Usage: %s [start|status]\n' "$0" >&2
        exit 2
        ;;
esac
