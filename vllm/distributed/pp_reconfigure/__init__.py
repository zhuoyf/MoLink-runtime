# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline layer reconfiguration and online KV migration."""

import os

import vllm.envs as envs


def resource_monitor_enabled() -> bool:
    default = "1" if envs.VLLM_PP_RECONFIGURE_ENABLED else "0"
    return os.environ.get("HETVLLM_RESOURCE_MONITOR", default) == "1"
