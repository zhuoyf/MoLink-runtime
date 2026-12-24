# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trusted SCX endpoint for the vLLM V2 GPU runner."""

import secrets
import socket
from contextlib import suppress
from dataclasses import asdict

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.distributed.pp_reconfigure.kv_stream import KVStream, tls_context
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import FullAttentionSpec

from .codec import Permutations, RequestKeys
from .config import Endpoint
from .protocol import PROTOCOL, READY, REPLY, TIMEOUT, Layout, Step, channel

logger = init_logger(__name__)


def connect(endpoint: Endpoint, layout: Layout, session: str, rank: int) -> KVStream:
    context = tls_context(0, endpoint.tls_dir)
    context.set_alpn_protocols([PROTOCOL])
    with socket.create_connection((endpoint.host, endpoint.port), TIMEOUT) as sock:
        link = channel(sock, context, 0)
    try:
        link.send_control({"session": session, "rank": rank, "layout": asdict(layout)})
        if link.reader.read(len(READY)) != READY:
            raise ConnectionError("Cloud rejected SCX configuration")
        return link
    except BaseException:
        link.close()
        raise


class SCXEdge:
    def __init__(self, runner):
        from vllm.model_executor.models.llama import LlamaForCausalLM
        from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

        model = runner.get_model()
        groups = runner.kv_cache_config.kv_cache_groups
        if (
            type(model) not in (LlamaForCausalLM, Qwen2ForCausalLM)
            or len(groups) != 1
            or type(groups[0].kv_cache_spec) is not FullAttentionSpec
            or runner.kernel_block_sizes != [groups[0].kv_cache_spec.block_size]
        ):
            raise ValueError("SCX requires native Llama/Qwen2 with uniform full KV")
        spec = groups[0].kv_cache_spec
        pp = get_pp_group()
        self.layout = Layout(
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
            spec.num_kv_heads,
            spec.head_size,
            spec.block_size,
            runner.kv_cache_config.num_blocks,
            str(spec.dtype).removeprefix("torch."),
            pp.world_size,
        )
        # Both ranks are local to the trusted host. Only the public session
        # identifier is sent to the remote attention service.
        material = torch.tensor(
            list(secrets.token_bytes(48)), dtype=torch.uint8, device=runner.device
        )
        shared = bytes(pp.broadcast(material).tolist())
        self.keys = RequestKeys(
            shared[:32],
            self.layout.layers,
            self.layout.head_dim,
            runner.device,
            envs.MOLINK_SCX_PERMUTATION,
        )
        self.link = connect(
            Endpoint.from_env(), self.layout, shared[32:].hex(), pp.rank_in_group
        )
        self.sequence = 0
        logger.info("MoLink SCX/1 connected (TLS 1.3, verified attention)")

    def update_requests(self, scheduler_output):
        for req_id in scheduler_output.finished_req_ids:
            self.keys.discard(req_id)
        for req_id in scheduler_output.preempted_req_ids or ():
            self.keys.discard(req_id)
        for request in scheduler_output.scheduled_new_reqs:
            self.keys.add(request.req_id)

    def run(self, model, inputs, batch, block_tables):
        step = Step.from_batch(
            model.model, batch, block_tables[0], self.layout.block_size
        )
        step.validate(self.layout)
        permutations = self.keys.for_batch(batch.req_ids, step.queries)
        current = SCXBatch(self.link, self.sequence, step, permutations)
        get_forward_context().additional_kwargs["molink_scx"] = current
        try:
            self.link.send_control(asdict(step))
            result = model(**inputs)
            if current.next_layer != step.end:
                raise RuntimeError("Incomplete SCX layer coverage")
            self.sequence += 1
            return result
        except BaseException:
            self.link.close()
            raise

    def close(self):
        with suppress(OSError):
            self.link.send_control({"op": "close"})
        self.link.close()


class SCXBatch:
    def __init__(self, link: KVStream, sequence: int, step: Step, keys: Permutations):
        self.link = link
        self.sequence = sequence
        self.next_layer = step.first
        self.keys = keys

    def attention(self, layer, index: int, positions, hidden_states):
        if index != self.next_layer:
            raise RuntimeError("Unexpected SCX layer order")
        qkv = self.keys.project(layer, positions, hidden_states)
        encoded = self.keys.encode(qkv, index, layer.num_kv_heads)
        self.link.send_tensor(encoded)
        # Re-execute on the edge to reject even well-framed, incorrect cloud
        # results. The native migration machinery also keeps this encoded KV.
        kv = layer.num_kv_heads
        q, k, v = encoded.split((layer.num_heads, kv, kv), dim=1)
        expected = layer.attn(q, k, v).view_as(q)
        header = self.link.reader.read(REPLY.size)
        if header != REPLY.pack(self.sequence, index):
            raise ConnectionError("Missing or out-of-order SCX response")
        result = torch.empty_like(expected)
        self.link.receive_tensor(result)
        if not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
            raise RuntimeError("SCX cloud attention verification failed")
        self.next_layer += 1
        decoded = self.keys.decode(result, index).flatten(1)
        output, _ = layer.o_proj(decoded)
        return output
