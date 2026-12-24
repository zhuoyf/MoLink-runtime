# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoLink migration control stream and optional mutually authenticated KV data."""

import json
import socket
import ssl
from contextlib import ExitStack
from pathlib import Path

import torch

import vllm.envs as envs

_TIMEOUT = 30
_STAGING_BYTES = 16 << 20


def _exchange(group, *values: int):
    # Rendezvous carries fixed-size integers only, never a pickle.
    data = torch.tensor(values, dtype=torch.int64, device="cpu")
    pair = [torch.empty_like(data) for _ in range(2)]
    torch.distributed.all_gather(pair, data, group=group.cpu_group)
    return pair[1 - group.rank_in_group]


def _tls_context(rank: int) -> ssl.SSLContext:
    directory = envs.VLLM_PP_RECONFIGURE_KV_TLS_DIR
    if not directory:
        raise ValueError("mtls requires VLLM_PP_RECONFIGURE_KV_TLS_DIR")
    return tls_context(rank, Path(directory))


def tls_context(rank: int, root: Path) -> ssl.SSLContext:
    """Build credentials for one MoLink TLS client (0) or server (1)."""
    context = ssl.SSLContext(
        ssl.PROTOCOL_TLS_CLIENT if rank == 0 else ssl.PROTOCOL_TLS_SERVER
    )
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.verify_mode = ssl.CERT_REQUIRED
    context.hostname_checks_common_name = False
    try:
        context.load_verify_locations(cafile=root / "ca.crt")
        context.load_cert_chain(
            root / f"pp{rank}.crt", root / f"pp{rank}.key", password=b""
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"MoLink PP{rank} requires ca.crt, pp{rank}.crt and pp{rank}.key "
            "in the TLS directory"
        ) from exc
    return context


def authenticate_peer(
    sock: socket.socket, context: ssl.SSLContext, rank: int
) -> ssl.SSLSocket:
    """Check both peer roles before sending application data."""
    peer = f"molink-pp-{1 - rank}"
    tls = context.wrap_socket(
        sock, server_side=rank == 1, server_hostname=peer if not rank else None
    )
    try:
        cert = tls.getpeercert()
        if not cert or ("DNS", peer) not in cert.get("subjectAltName", ()):
            raise ssl.SSLCertVerificationError("unexpected MoLink peer identity")
        # TLS 1.3 clients can finish before the server checks their cert.
        if rank == 1:
            tls.sendall(b"\x01")
        elif tls.recv(1) != b"\x01":
            raise ConnectionError("MoLink peer did not confirm mTLS")
        return tls
    except BaseException:
        tls.close()
        raise


def validate_kv_transport(group, config) -> None:
    """Check agreement before workers choose different communication backends."""
    backend = envs.VLLM_PP_RECONFIGURE_KV_TRANSPORT
    choices = ("pp", "nixl", "mtls")
    if backend not in choices:
        raise ValueError("VLLM_PP_RECONFIGURE_KV_TRANSPORT must be pp, nixl or mtls")
    if backend == "mtls" and (
        not envs.VLLM_PP_RECONFIGURE_ENABLED
        or group.world_size != 2
        or config.parallel_config.tensor_parallel_size != 1
        or config.parallel_config.data_parallel_size != 1
        or config.kv_transfer_config is not None
    ):
        raise ValueError("mtls requires MoLink PP=2, TP=DP=1 without a KV connector")
    if group.world_size != 2:
        return
    mode = [choices.index(backend), int(envs.VLLM_PP_RECONFIGURE_ONLINE)]
    if _exchange(group, *mode).tolist() != mode:
        raise ValueError("MoLink workers disagree on KV transport or online mode")
    if backend == "mtls":
        # Fail before serving if either peer has missing or invalid credentials.
        KVStream.connect(group, secure=True).close()


def _chunks(tensor):
    """Bound CPU staging even for strided caches with a large leading row."""
    if not tensor.numel():
        return
    if tensor.nbytes <= _STAGING_BYTES:
        yield tensor
        return
    rows = _STAGING_BYTES // tensor[0].nbytes
    if rows:
        yield from tensor.split(rows)
    else:
        for row in tensor:
            yield from _chunks(row)


def iter_kv_bytes(tensor):
    """Preserve exact storage bits in logical order, including BF16 NaN payloads."""
    for part in _chunks(tensor):
        host = part.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        yield memoryview(host.reshape(-1).view(torch.uint8).numpy())


class KVStream:
    """One ordered stream for control and, with mTLS, the associated tensors."""

    def __init__(self, sock: socket.socket):
        self.socket = sock
        self.reader = sock.makefile("rb")

    @classmethod
    def connect(cls, group, *, secure: bool):
        rank = group.rank_in_group
        with ExitStack() as stack:
            try:
                host = envs.VLLM_PP_RECONFIGURE_KV_HOST
                if not host or host == "0.0.0.0":
                    raise ValueError("Specify a reachable PP1 address for KV migration")
                context = _tls_context(rank) if secure else None
                port = 0
                if rank == 1:
                    port = envs.VLLM_PP_RECONFIGURE_KV_PORT
                    listener = stack.enter_context(socket.create_server((host, port)))
                    listener.settimeout(_TIMEOUT)
                    port = listener.getsockname()[1]
            except Exception:
                # Wake the other worker even on a local certificate or bind error.
                _exchange(group, -1)
                raise
            peer_port = _exchange(group, port).item()
            if peer_port == -1:
                raise ConnectionError("Peer failed to prepare KV stream")
            if rank == 1:
                sock, _ = listener.accept()
            else:
                sock = socket.create_connection((host, peer_port), _TIMEOUT)
        try:
            sock.settimeout(_TIMEOUT if secure else 60)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if context is not None:
                sock = authenticate_peer(sock, context, rank)
            return cls(sock)
        except BaseException:
            sock.close()
            raise

    def close(self):
        self.reader.close()
        self.socket.close()

    def send_control(self, item):
        self.socket.sendall(json.dumps(item, separators=(",", ":")).encode() + b"\n")

    def receive_control(self):
        line = self.reader.readline(16 << 20)
        if not line or not line.endswith(b"\n"):
            raise ConnectionError("Migration control channel closed or oversized frame")
        return json.loads(line)

    def send_tensor(self, tensor):
        if not isinstance(self.socket, ssl.SSLSocket):
            raise RuntimeError("KV tensors require an authenticated TLS stream")
        for data in iter_kv_bytes(tensor):
            self.socket.sendall(data)

    def receive_tensor(self, tensor):
        if not isinstance(self.socket, ssl.SSLSocket):
            raise RuntimeError("KV tensors require an authenticated TLS stream")
        for part in _chunks(tensor):
            host = torch.empty(part.shape, dtype=part.dtype, device="cpu")
            data = memoryview(host.reshape(-1).view(torch.uint8).numpy())
            if self.reader.readinto(data) != len(data):
                raise ConnectionError("Incomplete TLS KV payload")
            part.copy_(host)
