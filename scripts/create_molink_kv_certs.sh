#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Short-lived credentials for a single local MoLink PP2 test deployment.
set -euo pipefail
umask 077
dir="${1:?Usage: bash scripts/create_molink_kv_certs.sh NEW_DIRECTORY}"
mkdir -p -- "$(dirname -- "$dir")"
mkdir -- "$dir"
cd -- "$dir"
printf '*\n' > .gitignore
trap 'rm -f ca.key' EXIT
key_args=(-newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes)
openssl req -new -x509 "${key_args[@]}" -days 7 -subj "/CN=MoLink KV test CA" \
  -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
  -addext "keyUsage=critical,keyCertSign,cRLSign" -keyout ca.key -out ca.crt
for rank in 0 1; do
  purpose=clientAuth
  if [[ "$rank" == 1 ]]; then purpose=serverAuth; fi
  name="molink-pp-$rank"
  openssl req -new "${key_args[@]}" -keyout "pp$rank.key" -subj "/CN=$name" |
    openssl x509 -req -CA ca.crt -CAkey ca.key -set_serial "$((rank + 1))" \
      -days 7 -out "pp$rank.crt" -extfile <(printf '%s\n' \
        "basicConstraints=critical,CA:FALSE" "keyUsage=critical,digitalSignature" \
        "extendedKeyUsage=$purpose" "subjectAltName=DNS:$name")
done
