# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.pp_reconfigure.communication import (
    MigrationChannel,
    MigrationCommState,
    serialize_inference_nccl,
)
from vllm.distributed.pp_reconfigure.live import LiveLayerMigration
from vllm.distributed.pp_reconfigure.patching import PatchLifecycle, live_sampling
from vllm.distributed.pp_reconfigure.worker import LayerMigration


def test_inference_nccl_handle_stays_async_outside_migration(monkeypatch):
    stream = MagicMock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
    event_factory = MagicMock()
    monkeypatch.setattr(torch.cuda, "Event", event_factory)
    work = MagicMock()

    @serialize_inference_nccl
    def isend_tensor_dict(group):
        return [work]

    @live_sampling
    def sample_tokens(worker):
        return "sample"

    mutex = MagicMock()
    channel = MigrationChannel.__new__(MigrationChannel)
    channel.state = MigrationCommState.IDLE
    channel.mutex = mutex
    channel.group = SimpleNamespace(
        device="cuda", pp_reconfigure_mutex=None, pp_reconfigure_pending=None
    )
    worker = SimpleNamespace(
        _pp_reconfigure=SimpleNamespace(channel=channel),
        model_runner=SimpleNamespace(
            pp_handler=SimpleNamespace(broadcast_stream=stream)
        ),
    )

    assert isend_tensor_dict(channel.group) == [work]
    assert sample_tokens(worker) == "sample"
    mutex.__enter__.assert_not_called()
    work.wait.assert_not_called()
    stream.record_event.assert_not_called()
    event_factory.assert_not_called()

    channel.enter()
    assert channel.state is MigrationCommState.ENTERING_MIGRATION
    channel.start()
    assert channel.state is MigrationCommState.MIGRATING
    isend_tensor_dict(channel.group)
    sample_tokens(worker)
    assert mutex.__enter__.call_count == 2
    work.wait.assert_called_once()
    event_factory.assert_called_once()
    event_factory.return_value.synchronize.assert_called_once()

    channel.begin_exit()
    assert channel.state is MigrationCommState.EXITING_MIGRATION
    channel.finish_exit()
    assert channel.state is MigrationCommState.IDLE
    assert channel.group.pp_reconfigure_pending is None
    isend_tensor_dict(channel.group)
    sample_tokens(worker)
    assert mutex.__enter__.call_count == 2
    assert stream.record_event.call_count == 2


def test_generation_delta_rejects_stale_patches_and_out_of_order_updates():
    lifecycle = PatchLifecycle([0, 1, 1], 7)
    assert lifecycle.observe(7, 1, {1: 2}) == [1]
    assert lifecycle.accept(1, [(1, 1), (2, 1)]) == {2}
    with pytest.raises(ValueError, match="out-of-order"):
        lifecycle.observe(6, 2, {1: 3})
    with pytest.raises(ValueError, match="out-of-order"):
        lifecycle.observe(7, 3, {1: 3})
    # A patch can arrive ahead of the destination's scheduler output.
    assert lifecycle.accept(2, [(1, 3)]) == {1}
    assert lifecycle.observe(7, 2, {1: 3}) == []
    assert lifecycle.accept(3, [(1, 2)]) == set()


def test_rollback_clears_entering_communication_state(monkeypatch):
    monkeypatch.setattr(LayerMigration, "rollback", lambda self: {"rolled_back": True})
    migration = LiveLayerMigration.__new__(LiveLayerMigration)
    migration.active = migration.preparing = False
    migration.channel = MigrationChannel.__new__(MigrationChannel)
    migration.channel.group = SimpleNamespace(
        pp_reconfigure_mutex=None, pp_reconfigure_pending=None
    )
    migration.channel.state = MigrationCommState.IDLE
    migration.channel.enter()
    assert migration.rollback()["rolled_back"]
    assert migration.channel.state is MigrationCommState.IDLE
    assert migration.channel.group.pp_reconfigure_mutex is None
