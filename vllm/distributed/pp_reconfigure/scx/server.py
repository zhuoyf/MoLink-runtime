# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SCX cloud worker. Never joins a vLLM process group or loads a checkpoint."""

import socketserver
import threading
from contextlib import closing, contextmanager
from pathlib import Path

import torch

from vllm.distributed.pp_reconfigure.kv_stream import tls_context
from vllm.logger import init_logger

from .attention import CloudAttention
from .protocol import PROTOCOL, READY, REPLY, TIMEOUT, Layout, Step, channel

logger = init_logger(__name__)


class SCXServer(socketserver.ThreadingTCPServer):
    """Serve one edge deployment, with up to two local PP workers sharing KV."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, tls_dir: Path, max_kv_bytes: int):
        self.tls = tls_context(1, tls_dir)
        self.tls.set_alpn_protocols([PROTOCOL])
        self.max_kv_bytes = max_kv_bytes
        self.lock = threading.Lock()
        self._clients = threading.BoundedSemaphore(4)
        self._ranks: set[int] = set()
        self._session: str | None = None
        self._attention: CloudAttention | None = None
        super().__init__(address, SCXHandler)

    def process_request(self, request, client_address):
        if not self._clients.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._clients.release()

    @contextmanager
    def join(self, session: str, rank: int, layout: dict):
        spec = Layout(**layout)
        with self.lock:
            if (
                not isinstance(session, str)
                or len(session) != 32
                or type(rank) is not int
                or not 0 <= rank < spec.ranks
                or rank in self._ranks
            ):
                raise ValueError("Invalid SCX peer")
            if self._attention is None:
                self._attention = CloudAttention(
                    spec, self.max_kv_bytes, torch.device("cuda")
                )
                self._session = session
            elif self._session != session or self._attention.layout != spec:
                raise ValueError("SCX worker already in use by a different deployment")
            self._ranks.add(rank)
            attention = self._attention
        try:
            yield attention
        finally:
            with self.lock:
                self._ranks.discard(rank)
                if not self._ranks:
                    attention.close()
                    self._attention = None
                    self._session = None


class SCXHandler(socketserver.BaseRequestHandler):
    server: SCXServer

    @torch.inference_mode()
    def handle(self):
        try:
            with (
                closing(channel(self.request, self.server.tls, 1)) as link,
                self.server.join(**link.receive_control()) as attention,
            ):
                link.socket.sendall(READY)
                self._serve(link, attention)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            logger.warning("SCX connection closed (%s)", type(exc).__name__)

    def _serve(self, link, attention):
        sequence = 0
        layout = attention.layout
        while True:
            # A healthy edge can be idle between requests.
            link.socket.settimeout(None)
            control = link.receive_control()
            if control == {"op": "close"}:
                return
            link.socket.settimeout(TIMEOUT)
            step = Step(**control)
            with self.server.lock:
                metadata = attention.metadata(step)
            qkv = torch.empty(
                layout.qkv_shape(metadata.num_actual_tokens),
                device=attention.device,
                dtype=layout.torch_dtype,
            )
            for index in range(step.first, step.end):
                link.receive_tensor(qkv)
                with self.server.lock:
                    output = attention.forward(index, qkv, metadata)
                link.socket.sendall(REPLY.pack(sequence, index))
                link.send_tensor(output)
            sequence += 1
