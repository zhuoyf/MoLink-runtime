# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig
from vllm.distributed.pp_reconfigure.cache import KVSlabLayout, StackedKVCache
from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec


@pytest.mark.parametrize("heads", [8, 32])
@pytest.mark.parametrize("stack_size", [1, 2, 4, 8])
def test_slab_capacity_rounds_to_whole_layer_groups(heads, stack_size):
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=heads, head_size=128, dtype=torch.bfloat16
    )
    layout = KVSlabLayout(stack_size * spec.page_size_bytes)
    slots = layout.slots_per_slab
    assert slots * layout.stack_bytes == layout.slab_bytes
    budget = 2 * layout.slab_bytes
    assert layout.block_capacity(budget - 1, 2) == 0
    assert layout.block_capacity(budget, 2) == slots
    assert layout.physical_bytes(slots + 1, 2) == 2 * budget


def test_sparse_shrink_preserves_kv_and_reclaims_complete_slabs():
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=32, head_size=128, dtype=torch.bfloat16
    )
    names = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
    cache = StackedKVCache(names, spec, 21, "cpu", stack_factor=2)
    physical_before = cache.allocated_bytes
    null_pointer = cache.handles[names[0]][0].item()
    key_value = cache.key_value(names[0])
    for index, name in enumerate(names):
        cache.block(name, 20).fill_(index + 7)

    cache.remove_blocks([1, 5])
    assert cache.allocated_bytes == physical_before // 2
    assert cache.handles[names[0]][0].item() == null_pointer
    assert cache.key_value(names[0]) is key_value
    for index, name in enumerate(names):
        assert cache.handles[name][1].item() == 0
        assert cache.handles[name][20].item() == cache.block(name, 20).data_ptr()
        assert torch.all(cache.block(name, 20) == index + 7)

    cache.add_blocks([1, 5])
    assert cache.allocated_bytes == physical_before
    assert torch.count_nonzero(cache.block(names[0], 1)) == 0
    cache.retire_layers(names[-2:])
    assert cache.allocated_bytes == physical_before // 2
    assert torch.all(cache.block(names[0], 20) == 7)


def test_initial_planner_uses_physical_slab_capacity(monkeypatch):
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_ONLINE", "1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_STACK_SIZE", "2")
    model = SimpleNamespace(cache_config=CacheConfig())
    model.cache_config.kv_cache_layout = "LBNHC"
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=32, head_size=128, dtype=torch.bfloat16
    )
    names = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
    groups = [KVCacheGroupSpec(names, spec)]
    budget = 39 << 20
    config = get_kv_cache_config_from_groups(model, groups, budget)
    assert config.num_blocks == 20
    assert config.kv_cache_tensors[0].size == 20 << 20
    config = get_kv_cache_config_from_groups(model, groups, budget, num_blocks=17)
    assert config.num_blocks == 17


def test_zero_relocated_block_across_live_stacks():
    from vllm.v1.worker.utils import KVBlockZeroer

    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
    )
    names = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
    cache = StackedKVCache(names, spec, 4, "cpu", stack_factor=2)
    group = SimpleNamespace(kv_cache_spec=spec, kv_cache_group_id=0, layer_names=names)
    context = {k: SimpleNamespace(kv_cache=v) for k, v in cache.handles.items()}
    zeroer = KVBlockZeroer(torch.device("cpu"), [group], [16], context)
    for name in names:
        cache.block(name, 2).fill_(7)
        cache.block(name, 3).fill_(8)
    cache.remove_blocks([1])
    zeroer.zero_block_ids([3])
    for name in names:
        assert torch.count_nonzero(cache.block(name, 3)) == 0
        assert torch.all(cache.block(name, 2) == 7)
