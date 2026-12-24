#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Test-only credentials. Keep the cloud outside the local PP trust domain.
set -euo pipefail
umask 077
dir="${1:?Usage: bash scripts/create_molink_scx_certs.sh NEW_DIRECTORY}"
generate="$(dirname "$0")/create_molink_kv_certs.sh"
mkdir -p -- "$(dirname -- "$dir")"
mkdir -- "$dir"
printf '*\n' > "$dir/.gitignore"
bash "$generate" "$dir/edge"
mkdir -- "$dir/cloud"
cp -- "$dir/edge/ca.crt" "$dir/cloud/"
mv -- "$dir/edge/pp1.crt" "$dir/edge/pp1.key" "$dir/cloud/"
bash "$generate" "$dir/edge-pp"
