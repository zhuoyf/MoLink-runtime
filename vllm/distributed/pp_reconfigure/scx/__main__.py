# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the MoLink SCX cloud attention worker."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=16444)
    parser.add_argument("--tls-dir", type=Path, required=True)
    parser.add_argument("--max-kv-mib", type=int, default=16384)
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or args.max_kv_mib <= 0:
        parser.error("Invalid port or KV budget")

    # The Triton kernel reads this at module import.
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    import torch

    from .server import SCXServer

    if not torch.cuda.is_available():
        parser.error("SCX cloud attention requires a CUDA device")
    with SCXServer(
        (args.host, args.port), args.tls_dir, args.max_kv_mib << 20
    ) as server:
        print(f"MoLink SCX/1 (mTLS) listening on {server.server_address}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
