# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SCX/1 wire format. Only the trusted edge supplies dimensions and indices."""

import socket
import ssl
import struct
from dataclasses import dataclass

import torch

from vllm.distributed.pp_reconfigure.kv_stream import KVStream, authenticate_peer

PROTOCOL = "molink-scx/1"
READY = b"SCX1"
TIMEOUT = 60
# Fixed-size reply before each tensor. No cloud-provided allocation or pickle.
REPLY = struct.Struct("!QI")


def channel(sock: socket.socket, context: ssl.SSLContext, rank: int) -> KVStream:
    sock.settimeout(TIMEOUT)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    tls = authenticate_peer(sock, context, rank)
    if tls.selected_alpn_protocol() != PROTOCOL:
        tls.close()
        raise ConnectionError("Expected a MoLink SCX/1 peer")
    return KVStream(tls)


@dataclass(frozen=True)
class Layout:
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    block_size: int
    blocks: int
    dtype: str
    ranks: int

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n <= 0
                for n in (
                    self.layers,
                    self.q_heads,
                    self.kv_heads,
                    self.head_dim,
                    self.block_size,
                    self.blocks,
                    self.ranks,
                )
            )
            or self.layers > 256
            or self.q_heads > 256
            or self.q_heads % self.kv_heads
            or self.head_dim not in (32, 64, 128, 256)
            or self.block_size not in (16, 32, 64, 128)
            or not 2 <= self.blocks <= 1 << 20
            or self.ranks not in (1, 2)
            or self.dtype not in ("bfloat16", "float16")
        ):
            raise ValueError("Unsupported SCX attention layout")

    @property
    def torch_dtype(self):
        return torch.bfloat16 if self.dtype == "bfloat16" else torch.float16

    def qkv_shape(self, tokens: int) -> tuple[int, int, int]:
        return tokens, self.q_heads + 2 * self.kv_heads, self.head_dim


@dataclass(frozen=True)
class Step:
    first: int
    end: int
    queries: list[int]
    lengths: list[int]
    blocks: list[list[int]]

    @classmethod
    def from_batch(cls, model, batch, table, block_size: int) -> "Step":
        if batch.num_tokens != batch.num_tokens_after_padding:
            raise ValueError("SCX requires unpadded eager batches")
        lengths = batch.seq_lens[: batch.num_reqs].tolist()
        counts = [(n + block_size - 1) // block_size for n in lengths]
        pages = table[: batch.num_reqs, : max(counts)].tolist()
        return cls(
            model.start_layer,
            model.end_layer,
            batch.num_scheduled_tokens.tolist(),
            lengths,
            [row[:n] for row, n in zip(pages, counts)],
        )

    def validate(self, layout: Layout) -> None:
        requests = len(self.queries)
        if (
            type(self.first) is not int
            or type(self.end) is not int
            or not 0 <= self.first < self.end <= layout.layers
            or not 0 < requests <= 4096
            or requests != len(self.lengths)
            or requests != len(self.blocks)
        ):
            raise ValueError("Invalid SCX batch dimensions")
        seen = set()
        for query, length, row in zip(self.queries, self.lengths, self.blocks):
            if (
                type(query) is not int
                or type(length) is not int
                or not 0 < query <= length <= 1 << 20
                or len(row) != (length + layout.block_size - 1) // layout.block_size
            ):
                raise ValueError("Invalid SCX context length or block table")
            for block in row:
                if type(block) is not int or not 0 < block < 1 << 20 or block in seen:
                    raise ValueError("Invalid or shared SCX cache block")
                seen.add(block)
        tokens, heads, dim = layout.qkv_shape(sum(self.queries))
        if tokens * heads * dim * 2 > 512 << 20:
            raise ValueError("SCX layer packet exceeds 512 MiB")
