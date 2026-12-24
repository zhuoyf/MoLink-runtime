# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt the sequence and head permutations of yuanmu97/scx (MIT).

See LICENSE-SCX and scx-vllm/scx/models/{llama,qwen2}_scx.py at b88f621.
The trusted device here is the edge worker, including its GPU.
"""

import hashlib
import hmac
import secrets

import numpy as np
import torch


class RequestKeys:
    """Independent channel orders for each request and global layer index."""

    def __init__(
        self,
        secret: bytes,
        num_layers: int,
        head_dim: int,
        device,
        permutation: str = "aligned",
    ):
        if permutation not in ("aligned", "reference") or head_dim % 8:
            raise ValueError("Invalid SCX permutation or head dimension")
        self._permutation = permutation
        self._secret = secret
        self._num_layers = num_layers
        self._head_dim = head_dim
        self._device = device
        self._orders: dict[str, torch.Tensor] = {}
        self._generation = 0
        # Don't perturb sampling or repeat sequence shuffles with the model seed.
        self.rows = torch.Generator(device=device).manual_seed(secrets.randbits(63))

    def add(self, req_id: str) -> None:
        if req_id in self._orders:
            return
        # All local PP workers receive new requests in scheduler order. Generate
        # all layers here so migration never needs to transmit a permutation.
        self._generation += 1
        label = self._generation.to_bytes(8, "big") + req_id.encode()
        seed = hmac.digest(self._secret, label, "sha256")
        size = self._num_layers * self._head_dim
        random_bytes = hashlib.shake_256(seed).digest(2 * 8 * size)
        scores = np.frombuffer(random_bytes, dtype="<u8").reshape(
            2, self._num_layers, self._head_dim
        )
        value = torch.from_numpy(scores[0].argsort(axis=1))
        if self._permutation == "reference":
            qk = value
        else:
            # Preserve the groups of eight products accumulated together by
            # the Ampere BF16/FP16 dot. V is not on the reduction axis.
            lanes = scores[1].reshape(self._num_layers, -1, 8).argsort(axis=2)
            lanes += np.arange(0, self._head_dim, 8)[None, :, None]
            qk = torch.from_numpy(lanes.reshape(self._num_layers, self._head_dim))
        self._orders[req_id] = torch.stack((qk, value, value.argsort(dim=1))).to(
            self._device
        )

    def discard(self, req_id: str) -> None:
        self._orders.pop(req_id, None)

    def for_batch(self, req_ids: list[str], lengths: list[int]) -> "Permutations":
        orders = torch.stack([self._orders[req_id] for req_id in req_ids], dim=2)
        owners = np.repeat(np.arange(len(req_ids)), lengths)
        return Permutations(
            orders, torch.from_numpy(owners).to(self._device), self.rows
        )


class Permutations:
    """Q and K share a permutation. Restore the V order after attention."""

    def __init__(self, orders, owners, rows):
        self.orders = orders
        self.owners = owners
        self.rows = rows

    def project(self, layer, positions, hidden_states) -> torch.Tensor:
        # SCX left permutation is removed *before* RoPE and causal attention.
        # Even the shuffled embeddings stay on the trusted side.
        n = hidden_states.size(0)
        if n > 1:
            order = torch.randperm(n, device=hidden_states.device, generator=self.rows)
            shuffled, _ = layer.qkv_proj(hidden_states.index_select(0, order))
            qkv = torch.empty_like(shuffled).index_copy_(0, order, shuffled)
        else:
            qkv, _ = layer.qkv_proj(hidden_states)
        q, k, v = qkv.split((layer.q_size, layer.kv_size, layer.kv_size), dim=-1)
        q, k = layer.rotary_emb(positions, q, k)
        return torch.cat((q, k, v), dim=-1).view(n, -1, layer.head_dim)

    def _channels(self, tensor, order) -> torch.Tensor:
        indices = order.index_select(0, self.owners)
        return tensor.gather(-1, indices[:, None, :].expand_as(tensor))

    def encode(self, tensor, index: int, kv_heads: int) -> torch.Tensor:
        qk = self._channels(tensor[:, :-kv_heads], self.orders[0, index])
        value = self._channels(tensor[:, -kv_heads:], self.orders[1, index])
        return torch.cat((qk, value), dim=1)

    def decode(self, tensor, index: int) -> torch.Tensor:
        return self._channels(tensor, self.orders[2, index])
