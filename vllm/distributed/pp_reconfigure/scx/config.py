# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Enforce the SCX trust boundary before starting distributed workers."""

import os
from dataclasses import dataclass
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.distributed.pp_reconfigure.kv_stream import tls_context


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    tls_dir: Path

    @classmethod
    def from_env(cls) -> "Endpoint":
        directory = os.getenv("MOLINK_SCX_TLS_DIR")
        if not directory:
            raise ValueError("SCX requires MOLINK_SCX_TLS_DIR")
        host = os.getenv("MOLINK_SCX_HOST", "127.0.0.1")
        port = int(os.getenv("MOLINK_SCX_PORT", "16444"))
        if not host or host in ("0.0.0.0", "::") or not 1 <= port <= 65535:
            raise ValueError("Invalid MOLINK_SCX_HOST or MOLINK_SCX_PORT")
        return cls(host, port, Path(directory))


def validate_frontend(args) -> None:
    if (
        args.host not in ("127.0.0.1", "::1")
        or getattr(args, "headless", False)
        or getattr(args, "api_server_count", None) == 0
        or getattr(args, "grpc", False)
        or envs.VLLM_USE_RUST_FRONTEND
        or args.nnodes != 1
        or args.node_rank != 0
        or args.data_parallel_size != 1
    ):
        raise ValueError(
            "SCX requires a loopback Python API on a single trusted edge host. "
            "Start the cloud separately with python -m "
            "vllm.distributed.pp_reconfigure.scx"
        )


def validate_edge(config) -> None:
    """Keep prompt IDs, activation transfers and sampling inside one host."""
    endpoint = Endpoint.from_env()
    parallel = config.parallel_config
    model = config.model_config
    if (
        parallel.nnodes != 1
        or parallel.node_rank != 0
        or parallel.pipeline_parallel_size not in (1, 2)
        or parallel.tensor_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.distributed_executor_backend not in ("mp", "uni")
        or parallel.master_addr not in ("127.0.0.1", "::1", "localhost")
        or envs.VLLM_HOST_IP not in ("127.0.0.1", "::1")
        or os.getenv("HETVLLM_PP_LINK", "0") != "0"
    ):
        raise ValueError(
            "SCX requires one trusted edge host, loopback traffic, local PP=1 "
            "or PP=2 and TP=DP=CP=1"
        )
    if parallel.pipeline_parallel_size == 2 and (
        os.getenv("GLOO_SOCKET_IFNAME") != "lo"
        or os.getenv("NCCL_SOCKET_IFNAME") != "=lo"
        or os.getenv("NCCL_IB_DISABLE") != "1"
    ):
        raise ValueError(
            "Use scripts/serve.sh to restrict SCX edge PP traffic to loopback"
        )
    if (
        model.architecture not in ("LlamaForCausalLM", "Qwen2ForCausalLM")
        or model.runner_type != "generate"
        or model.trust_remote_code
        or getattr(model.hf_text_config, "qk_norm", False)
        or getattr(model.hf_text_config, "dual_chunk_attention_config", None)
        or not getattr(model.hf_text_config, "is_causal", True)
        or model.rswa_window is not None
        or config.attention_config.backend is None
        or config.attention_config.backend.name != "TRITON_ATTN"
        or not model.enforce_eager
        or not config.use_v2_model_runner
        or not envs.VLLM_BATCH_INVARIANT
        or model.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError(
            "SCX requires native causal Llama or Qwen2, eager MRv2, "
            "batch invariance, TRITON_ATTN and BF16 or FP16"
        )
    if (
        config.cache_config.enable_prefix_caching
        or config.cache_config.cache_dtype != "auto"
        or config.kv_transfer_config is not None
        or config.ec_transfer_config is not None
        or config.speculative_config is not None
        or config.quant_config is not None
        or config.lora_config is not None
    ):
        raise ValueError(
            "SCX requires private, unquantized KV. Disable prefix caching, "
            "connectors, speculative decoding, quantization and LoRA"
        )
    edge = tls_context(0, endpoint.tls_dir)
    if not envs.VLLM_PP_RECONFIGURE_ENABLED:
        return

    directory = envs.VLLM_PP_RECONFIGURE_KV_TLS_DIR
    if (
        model.architecture != "LlamaForCausalLM"
        or parallel.pipeline_parallel_size != 2
        or envs.VLLM_PP_RECONFIGURE_KV_TRANSPORT != "mtls"
        or envs.VLLM_PP_RECONFIGURE_KV_HOST != "127.0.0.1"
        or not directory
    ):
        raise ValueError(
            "SCX migration requires local Llama PP=2, loopback mTLS and "
            "separate edge migration and cloud credentials"
        )
    # Comparing paths alone would let a copy of the cloud CA authenticate a
    # migration peer. Both deployment certificates must use dedicated roots.
    migration = tls_context(0, Path(directory))
    if set(edge.get_ca_certs(binary_form=True)).intersection(
        migration.get_ca_certs(binary_form=True)
    ):
        raise ValueError("SCX and local PP migration must use separate CAs")
