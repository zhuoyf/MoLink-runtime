# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from vllm.distributed.pp_reconfigure.communication import (
    MigrationChannel,
    MigrationCommState,
    serialize_inference_nccl,
)
from vllm.distributed.pp_reconfigure.patching import live_sampling


def test_inference_nccl_handle_stays_async_outside_migration(monkeypatch):
    stream = MagicMock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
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

    channel.enter()
    assert channel.state is MigrationCommState.ENTERING_MIGRATION
    channel.start()
    assert channel.state is MigrationCommState.MIGRATING
    isend_tensor_dict(channel.group)
    sample_tokens(worker)
    assert mutex.__enter__.call_count == 2
    work.wait.assert_called_once()
    stream.record_event.return_value.synchronize.assert_called_once()

    channel.begin_exit()
    assert channel.state is MigrationCommState.EXITING_MIGRATION
    channel.finish_exit()
    assert channel.state is MigrationCommState.IDLE
    assert channel.group.pp_reconfigure_pending is None
    isend_tensor_dict(channel.group)
    sample_tokens(worker)
    assert mutex.__enter__.call_count == 2
    assert stream.record_event.call_count == 2
