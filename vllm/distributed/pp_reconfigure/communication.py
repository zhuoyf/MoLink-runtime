# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online migration with a shared handshake for NCCL and mTLS transfers."""

import functools
import threading
import time
from collections import defaultdict
from enum import Enum, auto

import torch

import vllm.envs as envs
from vllm.distributed.pp_reconfigure.kv_stream import KVStream


class MigrationCommState(Enum):
    IDLE = auto()
    ENTERING_MIGRATION = auto()
    MIGRATING = auto()
    EXITING_MIGRATION = auto()


def record_pending(group, stream):
    if group.pp_reconfigure_pending is None:
        group.pp_reconfigure_pending = torch.cuda.Event()
        count_migration(group, "migration_events_created")
    stream.record_event(group.pp_reconfigure_pending)


def count_migration(group, counter, count=1):
    if (counters := getattr(group, "pp_reconfigure_counters", None)) is not None:
        counters[counter] += count


def synchronize_pending(group):
    if pending := getattr(group, "pp_reconfigure_pending", None):
        pending.synchronize()
        count_migration(group, "migration_event_synchronizations")


def serialize_inference_nccl(operation):
    @functools.wraps(operation)
    def call(group, *args, **kwargs):
        mutex = getattr(group, "pp_reconfigure_mutex", None)
        if mutex is None:
            return operation(group, *args, **kwargs)
        with mutex:
            count_migration(group, "migration_mutex_acquisitions")
            synchronize_pending(group)
            result = operation(group, *args, **kwargs)
            handles = []
            if operation.__name__ == "isend_tensor_dict":
                handles = result
            elif operation.__name__ == "_irecv_tensor_dict_payload":
                handles = result[1]
            for handle in handles:
                handle.wait()
            if handles:
                count_migration(group, "migration_handle_waits", len(handles))
            # Reserve GPU entry until completion while allowing the worker to
            # enqueue computation. Every inference/migration entry checks it.
            record_pending(group, torch.cuda.current_stream(group.device))
            return result

    return call


class MigrationChannel:
    """One bounded transfer per successful ACK/ACCEPT handshake."""

    def __init__(self, group, device):
        self.group = group
        self.device = device
        self.mutex = threading.RLock()
        self.state = MigrationCommState.IDLE
        group.pp_reconfigure_mutex = None
        group.pp_reconfigure_pending = None
        group.pp_reconfigure_counters = (
            dict.fromkeys(
                (
                    "migration_mutex_acquisitions",
                    "migration_event_synchronizations",
                    "migration_handle_waits",
                    "migration_events_created",
                ),
                0,
            )
            if envs.VLLM_PP_RECONFIGURE_DIAGNOSTICS
            else None
        )
        self.stream = torch.cuda.Stream(device=device, priority=0)
        self.secure = envs.VLLM_PP_RECONFIGURE_KV_TRANSPORT == "mtls"
        self.link: KVStream | None = None
        if not self.secure:
            from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

            self.comm = PyNcclCommunicator(group.cpu_group, device)
            if not self.comm.available or self.comm.disabled:
                raise ValueError(
                    "Online migration requires an available PyNccl communicator"
                )
            self.link = KVStream.connect(group, secure=False)
        self.rejections = 0
        self.timings_ms = defaultdict(float)

    def enter(self):
        if self.state is not MigrationCommState.IDLE:
            raise RuntimeError(f"cannot enter migration from {self.state.name}")
        self.state = MigrationCommState.ENTERING_MIGRATION
        if self.secure:
            # A new session per transaction also discards any failed stream.
            self.link = KVStream.connect(self.group, secure=True)

    def start(self):
        if self.state is not MigrationCommState.ENTERING_MIGRATION:
            raise RuntimeError(f"cannot start migration from {self.state.name}")
        # Only overlapping NCCL groups require serialization. Do not stall
        # inference while an independent TLS stream is waiting on the network.
        if not self.secure:
            self.group.pp_reconfigure_mutex = self.mutex
        self.state = MigrationCommState.MIGRATING

    def begin_exit(self):
        self.state = MigrationCommState.EXITING_MIGRATION

    def finish_exit(self):
        self.close()
        self.group.pp_reconfigure_pending = None
        self.group.pp_reconfigure_mutex = None
        self.state = MigrationCommState.IDLE

    def close(self):
        if self.secure and self.link is not None:
            self.link.close()
            self.link = None

    def send_control(self, item):
        assert self.link is not None
        self.link.send_control(item)

    def receive_control(self):
        assert self.link is not None
        return self.link.receive_control()

    def send(self, tensor, metadata):
        while True:
            started = time.perf_counter()
            with self.mutex:
                count_migration(self.group, "migration_mutex_acquisitions")
                acquired = time.perf_counter()
                self.timings_ms["communication_lock_wait"] += (
                    acquired - started
                ) * 1000
                synchronize_pending(self.group)
                pending_done = time.perf_counter()
                self.timings_ms["inference_nccl_wait"] += (
                    pending_done - acquired
                ) * 1000
                self.send_control({"op": "ACK", **metadata})
                reply = self.receive_control()
                handshake_done = time.perf_counter()
                self.timings_ms["handshake"] += (handshake_done - pending_done) * 1000
                if reply["op"] == "ACCEPT":
                    with torch.cuda.stream(self.stream):
                        begin = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        count_migration(self.group, "migration_events_created", 2)
                        begin.record()
                        if self.secure:
                            assert self.link is not None
                            self.link.send_tensor(tensor)
                        elif tensor.numel():
                            self.comm.send(
                                tensor, 1 - self.group.rank_in_group, self.stream
                            )
                        end.record()
                        end.synchronize()
                        count_migration(self.group, "migration_event_synchronizations")
                    sent = time.perf_counter()
                    key = "mtls_send" if self.secure else "nccl_enqueue_and_wait"
                    self.timings_ms[key] += (sent - handshake_done) * 1000
                    applied = self.receive_control()
                    self.timings_ms["applied_ack_wait"] += (
                        time.perf_counter() - sent
                    ) * 1000
                    if applied["op"] != "APPLIED":
                        raise RuntimeError(
                            f"invalid migration acknowledgement: {applied}"
                        )
                    return begin, end
                if reply["op"] != "REJECT":
                    raise RuntimeError(f"invalid migration handshake: {reply}")
                self.rejections += 1
            retry_started = time.perf_counter()
            time.sleep(0.001)
            self.timings_ms["retry_backoff"] += (
                time.perf_counter() - retry_started
            ) * 1000

    def receive(self, apply):
        metadata = self.receive_control()
        if metadata["op"] == "STOP":
            self.send_control({"op": "STOPPED"})
            return False
        if metadata["op"] != "ACK":
            raise RuntimeError(f"invalid migration frame: {metadata}")
        if not self.mutex.acquire(blocking=False):
            self.send_control({"op": "REJECT"})
            return True
        try:
            count_migration(self.group, "migration_mutex_acquisitions")
            pending = getattr(self.group, "pp_reconfigure_pending", None)
            if pending is not None and not pending.query():
                self.send_control({"op": "REJECT"})
                return True
            self.send_control({"op": "ACCEPT"})
            with torch.cuda.stream(self.stream):
                tensor = torch.empty(
                    metadata["shape"],
                    dtype=getattr(torch, metadata["dtype"]),
                    device=self.device,
                )
                if self.secure:
                    assert self.link is not None
                    self.link.receive_tensor(tensor)
                elif tensor.numel():
                    self.comm.recv(tensor, 1 - self.group.rank_in_group, self.stream)
                apply(tensor, metadata)
                self.stream.synchronize()
            self.send_control({"op": "APPLIED"})
        finally:
            self.mutex.release()
        return True
