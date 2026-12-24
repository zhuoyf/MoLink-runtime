# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline layer reconfiguration and online KV migration."""

import os

import vllm.envs as envs


def inference_security() -> dict:
    """Describe the configured trust boundary without exposing credentials."""
    if envs.MOLINK_SECURITY == "plain":
        return {"mode": "plain"}
    return {
        "mode": "scx",
        "permutation": envs.MOLINK_SCX_PERMUTATION,
        "cloud": "encoded_attention",
        "transport": "mtls-tls1.3",
        "verification": "bitwise",
    }


def resource_monitor_enabled() -> bool:
    default = "1" if envs.VLLM_PP_RECONFIGURE_ENABLED else "0"
    return os.environ.get("HETVLLM_RESOURCE_MONITOR", default) == "1"
