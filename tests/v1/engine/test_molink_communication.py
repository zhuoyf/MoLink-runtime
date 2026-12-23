# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import shutil
import ssl
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.pp_reconfigure import kv_stream
from vllm.distributed.pp_reconfigure.communication import (
    MigrationChannel,
    MigrationCommState,
    serialize_inference_nccl,
)
from vllm.distributed.pp_reconfigure.live import LiveLayerMigration
from vllm.distributed.pp_reconfigure.patching import PatchLifecycle, live_sampling
from vllm.distributed.pp_reconfigure.transport import MTLSTransport
from vllm.distributed.pp_reconfigure.worker import LayerMigration


def _certificates(path):
    script = Path(__file__).parents[3] / "scripts/create_molink_kv_certs.sh"
    subprocess.run(["bash", str(script), str(path)], check=True)


@pytest.fixture
def kv_peers(tmp_path, monkeypatch):
    """Only substitute the distributed port exchange. Use real TLS over TCP."""
    directory = tmp_path / "certs"
    _certificates(directory)
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TLS_DIR", str(directory))
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_HOST", "127.0.0.1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_PORT", "0")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TRANSPORT", "mtls")
    ports: list[Queue[torch.Tensor]] = [Queue(), Queue()]

    def exchange(group, port):
        ports[1 - group.rank_in_group].put(torch.tensor(port))
        return ports[group.rank_in_group].get(timeout=5)

    monkeypatch.setattr(kv_stream, "_exchange", exchange)

    def connect():
        with ThreadPoolExecutor(2) as pool:
            return [
                pool.submit(
                    kv_stream.KVStream.connect,
                    SimpleNamespace(rank_in_group=rank),
                    secure=True,
                )
                for rank in range(2)
            ]

    return connect


def test_mtls_full_layers_preserve_strided_bf16_bits_both_ways(kv_peers, monkeypatch):
    monkeypatch.setattr(kv_stream, "_STAGING_BYTES", 16)
    left, right = MTLSTransport(), MTLSTransport()
    left.link, right.link = (f.result() for f in kv_peers())
    try:
        assert left.link.socket.version() == right.link.socket.version() == "TLSv1.3"
        bits = torch.arange(-64, 64, dtype=torch.int16).view(2, 8, 8).transpose(1, 2)
        src = bits.view(torch.bfloat16)
        with ThreadPoolExecutor(1) as pool:
            for rank, (sender, receiver) in enumerate([(left, right), (right, left)]):
                dst = torch.zeros_like(src)
                sent = pool.submit(sender.copy, src, None, rank)
                assert receiver.copy(None, dst, rank) == sent.result() == src.nbytes
                assert torch.equal(bits, dst.view(torch.int16))
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("rank", [0, 1])
def test_mtls_rejects_untrusted_peer_on_both_workers(kv_peers, tmp_path, rank):
    other = tmp_path / "other"
    _certificates(other)
    for suffix in ("crt", "key"):
        name = f"pp{rank}.{suffix}"
        shutil.copyfile(other / name, tmp_path / "certs" / name)
    errors = [f.exception() for f in kv_peers()]
    assert all(isinstance(e, OSError) for e in errors), errors
    assert any(isinstance(e, ssl.SSLCertVerificationError) for e in errors)


@pytest.mark.parametrize("rank", [0, 1])
def test_mtls_rejects_other_role_even_with_the_same_ca(kv_peers, tmp_path, rank):
    root = tmp_path / "certs"
    for suffix in ("crt", "key"):
        shutil.copyfile(root / f"pp{1 - rank}.{suffix}", root / f"pp{rank}.{suffix}")
    errors = [f.exception() for f in kv_peers()]
    assert all(isinstance(e, OSError) for e in errors), errors
    assert any(isinstance(e, ssl.SSLCertVerificationError) for e in errors)


def test_mtls_unavailable_key_stops_both_peers(kv_peers, tmp_path):
    (tmp_path / "certs/pp0.key").unlink()
    client, server = kv_peers()
    assert isinstance(client.exception(), FileNotFoundError)
    assert isinstance(server.exception(), ConnectionError)


def test_mtls_rejects_plaintext_peer_before_backend_setup(monkeypatch):
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_ENABLED", "1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_ONLINE", "1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TRANSPORT", "mtls")
    group = SimpleNamespace(world_size=2)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
        kv_transfer_config=None,
    )
    monkeypatch.setattr(kv_stream, "_exchange", lambda *_: torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="disagree"):
        kv_stream.validate_kv_transport(group, config)


def test_mtls_does_not_allow_an_unprotected_external_kv_connector(monkeypatch):
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_ENABLED", "1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TRANSPORT", "mtls")
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
        kv_transfer_config=object(),
    )
    with pytest.raises(ValueError, match="without a KV connector"):
        kv_stream.validate_kv_transport(SimpleNamespace(world_size=2), config)


def test_mtls_interrupted_patch_never_reaches_cache(kv_peers, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", MagicMock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    channel = MigrationChannel(SimpleNamespace(), "cpu")
    source, channel.link = (f.result() for f in kv_peers())
    apply = MagicMock()
    try:
        with ThreadPoolExecutor(1) as pool:
            received = pool.submit(channel.receive, apply)
            source.send_control({"op": "ACK", "shape": [16], "dtype": "bfloat16"})
            assert source.receive_control() == {"op": "ACCEPT"}
            source.socket.sendall(b"short")
            source.close()
            with pytest.raises(ConnectionError, match="Incomplete"):
                received.result()
        apply.assert_not_called()
    finally:
        source.close()
        channel.close()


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
    channel.secure = False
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
    migration.channel.secure = False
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
