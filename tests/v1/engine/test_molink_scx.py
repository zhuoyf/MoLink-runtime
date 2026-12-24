# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SCX must preserve attention, bind KV to a request and fail closed."""

import io
import shutil
import socket
import ssl
import subprocess
import threading
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from vllm.distributed.pp_reconfigure.kv_stream import tls_context
from vllm.distributed.pp_reconfigure.scx.codec import RequestKeys
from vllm.distributed.pp_reconfigure.scx.config import (
    Endpoint,
    validate_edge,
    validate_frontend,
)
from vllm.distributed.pp_reconfigure.scx.edge import SCXBatch, connect
from vllm.distributed.pp_reconfigure.scx.protocol import (
    PROTOCOL,
    REPLY,
    Layout,
    Step,
    channel,
)


def attend(qkv, kv_heads):
    q, k, v = qkv.split((4, kv_heads, kv_heads), dim=1)
    values = scaled_dot_product_attention(
        q.transpose(0, 1),
        k.transpose(0, 1),
        v.transpose(0, 1),
        is_causal=True,
        enable_gqa=True,
    )
    return values.transpose(0, 1)


@pytest.mark.parametrize("mode", ["reference", "aligned"])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_mixed_prefill_decode_after_pp_move(kv_heads, mode):
    """Move an in-flight request and reverse the batch order before decode."""
    left, right = (RequestKeys(b"x" * 32, 3, 32, "cpu", mode) for _ in range(2))
    for rank in (left, right):
        rank.add("a")
        rank.add("b")
    prefill = left.for_batch(["a", "b"], [5, 2])
    decode = right.for_batch(["b", "a"], [3, 1])
    qkv = torch.randn(11, 4 + 2 * kv_heads, 32, dtype=torch.float64)
    prefix = prefill.encode(qkv[:7], 2, kv_heads)
    suffix = decode.encode(qkv[7:], 2, kv_heads)
    assert not torch.equal(prefix, qkv[:7])
    assert not torch.equal(prefix, prefill.encode(qkv[:7], 1, kv_heads))

    def results(history, update):
        b = attend(torch.cat((history[5:], update[:3])), kv_heads)[-3:]
        a = attend(torch.cat((history[:5], update[3:])), kv_heads)[-1:]
        return torch.cat((b, a))

    expected = results(qkv[:7], qkv[7:])
    actual = decode.decode(results(prefix, suffix), 2)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


def test_request_isolation_and_reuse():
    keys = RequestKeys(b"x" * 32, 2, 32, "cpu")
    for req in ("one", "two"):
        keys.add(req)
    values = torch.arange(32).expand(2, 8, 32)
    a, b = keys.for_batch(["one", "two"], [1, 1]).encode(values, 1, 2)
    assert not torch.equal(a, b)
    # Each 8-wide group of dot products stays intact.
    assert torch.equal(a[0].view(-1, 8).sort().values.flatten(), torch.arange(32))
    keys.discard("one")
    with pytest.raises(KeyError):
        keys.for_batch(["one"], [1])
    keys.add("one")
    c, d = keys.for_batch(["one", "two"], [1, 1]).encode(values, 1, 2)
    assert not torch.equal(c, a)
    assert torch.equal(d, b)


def test_row_shuffle_undone_before_rope_preserves_sampling_rng():
    states = torch.arange(7 * 96).view(7, 96)
    positions = torch.arange(7)
    before = torch.random.get_rng_state()
    keys = RequestKeys(b"x" * 32, 1, 32, "cpu")
    keys.rows.manual_seed(97)
    keys.add("one")
    order = keys.for_batch(["one"], [7])
    projection = MagicMock(side_effect=lambda x: (x + 1, None))
    rotary = MagicMock(side_effect=lambda pos, q, k: (q, k))
    layer = SimpleNamespace(
        qkv_proj=projection,
        rotary_emb=rotary,
        q_size=32,
        kv_size=32,
        head_dim=32,
    )
    result = order.project(layer, positions, states)
    assert not torch.equal(projection.call_args.args[0], states)
    pos, q, k = rotary.call_args.args
    assert torch.equal(pos, positions)
    assert torch.equal(q, states[:, :32] + 1)
    assert torch.equal(k, states[:, 32:64] + 1)
    assert torch.equal(result.flatten(1), states + 1)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("failure", ["altered", "late", "truncated", "layer"])
def test_distrust_cloud_replies_before_output_projection(failure):
    keys = RequestKeys(b"x" * 32, 1, 32, "cpu")
    keys.add("test")
    link = MagicMock()
    link.reader = io.BytesIO(REPLY.pack(3 if failure == "late" else 4, 0))
    if failure == "truncated":
        link.receive_tensor.side_effect = ConnectionError("truncated")
    else:
        link.receive_tensor.side_effect = lambda x: x.fill_(1)
    step = Step(0, 1, [2], [2], [[1]])
    batch = SCXBatch(link, 4, step, keys.for_batch(["test"], [2]))
    layer = SimpleNamespace(
        qkv_proj=lambda x: (x, None),
        rotary_emb=lambda pos, q, k: (q, k),
        q_size=32,
        kv_size=32,
        head_dim=32,
        num_heads=1,
        num_kv_heads=1,
        attn=lambda q, k, v: torch.zeros_like(q),
        o_proj=MagicMock(),
    )
    with pytest.raises((ConnectionError, RuntimeError), match="SCX|truncated"):
        batch.attention(
            layer,
            int(failure == "layer"),
            torch.arange(2),
            torch.randn(2, 96, dtype=torch.bfloat16),
        )
    layer.o_proj.assert_not_called()
    if failure == "layer":
        link.send_tensor.assert_not_called()


@pytest.mark.parametrize("rows", [[[0]], [[-1]], [[1, 2]], [[1 << 20]], [[True]]])
def test_invalid_page_never_reaches_attention(rows):
    with pytest.raises(ValueError):
        Step(0, 1, [2], [2], rows).validate(Layout(1, 4, 2, 32, 16, 8, "bfloat16", 1))


def test_batch_excludes_prompt_ids_and_unused_block_table_entries():
    batch = SimpleNamespace(
        req_ids=["private"],
        num_tokens=3,
        num_tokens_after_padding=3,
        num_reqs=1,
        seq_lens=torch.tensor([17]),
        input_ids=torch.tensor([98, 1, 2]),
        num_scheduled_tokens=torch.tensor([3]),
    )
    model = SimpleNamespace(start_layer=0, end_layer=4)
    step = Step.from_batch(model, batch, torch.tensor([[7, 2, 998]]), 16)
    assert vars(step) == {
        "first": 0,
        "end": 4,
        "queries": [3],
        "lengths": [17],
        "blocks": [[7, 2]],
    }


def test_plaintext_api_cannot_bind_to_untrusted_network():
    with pytest.raises(ValueError, match="loopback"):
        validate_frontend(SimpleNamespace(host="0.0.0.0"))


def test_cloud_cannot_be_a_distributed_worker(monkeypatch):
    monkeypatch.setenv("MOLINK_SCX_TLS_DIR", "/run/test")
    with pytest.raises(ValueError, match="one trusted edge"):
        validate_edge(
            SimpleNamespace(
                parallel_config=SimpleNamespace(nnodes=2), model_config=None
            )
        )


@pytest.fixture(scope="module")
def credentials(tmp_path_factory):
    path = tmp_path_factory.mktemp("scx") / "tls"
    script = Path(__file__).parents[3] / "scripts/create_molink_scx_certs.sh"
    subprocess.run(["bash", str(script), str(path)], check=True)
    return path


@pytest.fixture
def configuration(credentials, monkeypatch):
    monkeypatch.setenv("MOLINK_SCX_TLS_DIR", str(credentials / "edge"))
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "=lo")
    monkeypatch.setenv("NCCL_IB_DISABLE", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_ENABLED", "1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TRANSPORT", "mtls")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_HOST", "127.0.0.1")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TLS_DIR", str(credentials / "edge-pp"))
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            nnodes=1,
            node_rank=0,
            pipeline_parallel_size=2,
            tensor_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            distributed_executor_backend="mp",
            master_addr="127.0.0.1",
        ),
        model_config=SimpleNamespace(
            architecture="LlamaForCausalLM",
            runner_type="generate",
            hf_text_config=SimpleNamespace(),
            rswa_window=None,
            trust_remote_code=False,
            enforce_eager=True,
            dtype=torch.bfloat16,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto"),
        attention_config=SimpleNamespace(backend=SimpleNamespace(name="TRITON_ATTN")),
        use_v2_model_runner=True,
        kv_transfer_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        quant_config=None,
        lora_config=None,
    )


def test_distinct_trust_domains_even_for_copied_ca(
    credentials, configuration, monkeypatch, tmp_path
):
    validate_edge(configuration)
    duplicate = shutil.copytree(credentials / "edge", tmp_path / "copy")
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TLS_DIR", str(duplicate))
    with pytest.raises(ValueError, match="separate CAs"):
        validate_edge(configuration)


def test_no_plain_transport_or_shared_prefixes(configuration, monkeypatch):
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_KV_TRANSPORT", "pp")
    with pytest.raises(ValueError, match="mTLS"):
        validate_edge(configuration)
    monkeypatch.setenv("VLLM_PP_RECONFIGURE_ENABLED", "0")
    configuration.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix"):
        validate_edge(configuration)
    configuration.cache_config.enable_prefix_caching = False
    configuration.kv_transfer_config = object()
    with pytest.raises(ValueError, match="connectors"):
        validate_edge(configuration)


def test_no_exposed_pp_or_api(configuration, monkeypatch):
    from vllm.entrypoints.launchers.launcher import setup_server

    monkeypatch.setenv("MOLINK_SECURITY", "scx")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")
    with pytest.raises(ValueError, match="loopback"):
        validate_edge(configuration)
    with pytest.raises(ValueError, match="loopback"):
        setup_server(SimpleNamespace(host="0.0.0.0"), reuse_port=False)


@pytest.fixture
def remote(credentials):
    from vllm.distributed.pp_reconfigure.scx.server import SCXServer

    with SCXServer(("127.0.0.1", 0), credentials / "cloud", 64 << 20) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield Endpoint(*server.server_address, credentials / "edge")
        finally:
            server.shutdown()
            thread.join()


def test_separate_roles_and_migration_credentials(credentials, remote):
    for role, keys in (("cloud", ["pp1.key"]), ("edge", ["pp0.key"])):
        assert [p.name for p in (credentials / role).glob("*.key")] == keys
    assert not list(credentials.rglob("ca.key"))
    layout = Layout(2, 4, 2, 64, 16, 8, "bfloat16", 1)
    with pytest.raises(ssl.SSLCertVerificationError):
        connect(
            Endpoint(remote.host, remote.port, credentials / "edge-pp"),
            layout,
            "a" * 32,
            0,
        )
    with pytest.raises(FileNotFoundError, match="pp0.key"):
        connect(
            Endpoint(remote.host, remote.port, credentials / "cloud"),
            layout,
            "a" * 32,
            0,
        )


def test_scx_refuses_other_protocols(remote):
    # A migration peer with a trusted client certificate still lacks SCX ALPN.
    context = tls_context(0, remote.tls_dir)
    with (
        socket.create_connection((remote.host, remote.port), timeout=5) as sock,
        pytest.raises(ConnectionError, match="SCX/1"),
    ):
        channel(sock, context, 0)


def test_cloud_rejects_unrelated_engine_and_duplicate_rank(remote, monkeypatch):
    from vllm.distributed.pp_reconfigure.scx import server

    layout = Layout(2, 4, 2, 64, 16, 8, "bfloat16", 2)
    worker = MagicMock(layout=layout)
    monkeypatch.setattr(server, "CloudAttention", lambda *args: worker)
    with closing(connect(remote, layout, "a" * 32, 0)):
        for session, rank in [("b" * 32, 1), ("a" * 32, 0)]:
            with pytest.raises(ConnectionError, match="rejected"):
                connect(remote, layout, session, rank)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_tls_cloud_paged_gqa_across_pp_workers(remote, dtype):
    """The new owner decodes using the first worker's encoded history."""
    layout = Layout(2, 4, 2, 64, 16, 8, dtype, 2)
    session = "a" * 32
    keys = RequestKeys(b"x" * 32, layout.layers, 64, "cpu")
    keys.add("private")
    source = torch.randn(
        layout.qkv_shape(18),
        dtype=layout.torch_dtype,
        generator=torch.Generator().manual_seed(23),
    )
    reference = attend(source.float(), layout.kv_heads)
    with (
        closing(connect(remote, layout, session, 0)) as first,
        closing(connect(remote, layout, session, 1)) as second,
    ):
        assert first.socket.version() == "TLSv1.3"
        assert first.socket.selected_alpn_protocol() == PROTOCOL
        for link, start, end in [(first, 0, 17), (second, 17, 18)]:
            step = Step(1, 2, [end - start], [end], [[4, 2]])
            order = keys.for_batch(["private"], step.queries)
            encoded = order.encode(source[start:end], 1, 2)
            link.send_control(asdict(step))
            link.send_tensor(encoded)
            assert link.reader.read(REPLY.size) == REPLY.pack(0, 1)
            out = torch.empty_like(source[start:end, :4])
            link.receive_tensor(out)
            decoded = order.decode(out, 1).float()
            torch.testing.assert_close(
                decoded, reference[start:end], rtol=0.02, atol=0.02
            )
            link.send_control({"op": "close"})
