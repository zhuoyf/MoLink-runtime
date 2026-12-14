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


def test_link_out_of_order_arrivals_and_repeated_wait(monkeypatch):
    from vllm.distributed import pp_link

    link = pp_link.PPLink()
    first, (first_handle,), _ = link.recv_tensor_dict_async()
    second, (second_handle,), _ = link.recv_tensor_dict_async()
    messages = {1: {"step": 1}, 0: {"step": 0}}
    monkeypatch.setattr(link, "next_message", messages.pop)
    second_handle.wait()
    assert first == {} and second == {"step": 1}
    first_handle.wait()
    first_handle.wait()
    assert first == {"step": 0} and not messages


def test_link_duplicate_ack_frees_window_once():
    from vllm.distributed.pp_link import PPLink

    link = PPLink()
    msg = MagicMock(nbytes=32)
    link.pending[5] = msg
    link.unacked = 48
    socket = MagicMock()
    socket.recv.return_value = b'{"ack":"5"}'
    for _ in range(2):
        link._recv_frame("bwd_hi", socket)
    assert link.unacked == 16 and not link.pending
    msg.event.set.assert_called_once()


@pytest.mark.parametrize("codec", ["bf16", "int8", "int4"])
def test_link_codec_round_trip(codec):
    from vllm.distributed.pp_link import _Codec

    wire = _Codec(codec)
    values = torch.linspace(-1, 1, 256, dtype=torch.bfloat16).view(2, 128)
    scratch = torch.empty(wire.cpu_need(values.numel()), dtype=torch.uint8)
    payload, metadata = wire.encode(values, scratch)
    assert metadata["nbytes"] == payload.numel()
    restored = wire.decode_gpu(payload, metadata, "cpu")
    tolerance = {"bf16": 0, "int8": 0.012, "int4": 0.15}
    torch.testing.assert_close(restored, values, rtol=0, atol=tolerance[codec])


def test_link_pacing_wait_sends_one_header(monkeypatch):
    from vllm.distributed import pp_link

    link = pp_link.PPLink()
    link.device = 0
    link.sock["fwd_hi"] = socket = MagicMock()
    msg = pp_link._OutMsg(b"header", [torch.zeros(8, dtype=torch.uint8)], 8, 0)
    link.send_q = MagicMock()
    link.send_q.get.side_effect = [msg, None]
    link.send_q.get_nowait.side_effect = pp_link.queue.Empty
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda _: None)
    monkeypatch.setattr(pp_link, "_RATE", 4)
    monkeypatch.setattr(pp_link, "_SLICE", 8)
    monkeypatch.setattr(
        pp_link,
        "time",
        SimpleNamespace(
            perf_counter=MagicMock(side_effect=[0, 0, 1]), sleep=MagicMock()
        ),
    )
    link._send_loop()
    assert socket.send.call_count == 2
    assert socket.send.call_args_list[0].args[0] == b"header"
    assert bytes(socket.send.call_args_list[1].args[0]) == bytes(8)
