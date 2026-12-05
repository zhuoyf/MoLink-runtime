# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.v1.executor.multiproc_executor import WorkerProc


class _ExitWorkerLoop(RuntimeError):
    pass


class _RpcPayload:
    pass


class _PayloadLifetimeCheckingQueue:
    def __init__(self) -> None:
        self.payload_ref: weakref.ReferenceType[_RpcPayload] | None = None
        self.dequeue_count = 0

    def dequeue(self, *, indefinite: bool):
        assert indefinite
        self.dequeue_count += 1
        if self.dequeue_count == 1:
            payload = _RpcPayload()
            self.payload_ref = weakref.ref(payload)
            return "consume", (payload,), {}, None

        assert self.payload_ref is not None
        assert self.payload_ref() is None
        raise _ExitWorkerLoop


def test_worker_rpc_payload_released_before_next_dequeue():
    queue = _PayloadLifetimeCheckingQueue()
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = queue
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(consume=lambda payload: payload)
    worker_proc.handle_output = lambda output: None

    with pytest.raises(_ExitWorkerLoop):
        worker_proc.worker_busy_loop()

    assert queue.dequeue_count == 2


def test_execute_worker_rpc_returns_worker_exception():
    def fail():
        raise RuntimeError("test error")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(fail=fail)
    outputs: list[Any] = []
    worker_proc.handle_output = outputs.append

    worker_proc._execute_worker_rpc(("fail", (), {}, None))

    assert len(outputs) == 1
    assert isinstance(outputs[0], RuntimeError)
    assert str(outputs[0]) == "test error"


@pytest.mark.parametrize("configured,expected_mb", [(None, 24), ("1", 1)])
def test_worker_response_queue_honors_explicit_memory_limit(
    monkeypatch, configured, expected_mb
):
    """Allow local PP smoke tests in containers with 64 MiB shared memory."""
    from unittest.mock import Mock

    from vllm.v1.executor import multiproc_executor

    if configured is None:
        monkeypatch.delenv("VLLM_MQ_MAX_CHUNK_BYTES_MB", raising=False)
    else:
        monkeypatch.setenv("VLLM_MQ_MAX_CHUNK_BYTES_MB", configured)
    queue = Mock()
    monkeypatch.setattr(multiproc_executor, "MessageQueue", queue)
    proc = WorkerProc.__new__(WorkerProc)
    proc.worker = SimpleNamespace(rank=0)
    config = SimpleNamespace(parallel_config=SimpleNamespace(nnodes_within_dp=1))
    proc._init_message_queues(None, config)
    queue.assert_called_once_with(1, 1, max_chunk_bytes=expected_mb * 1024 * 1024)


def test_mps_limits_are_set_at_worker_process_start(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.executor import multiproc_executor

    env_key = "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
    monkeypatch.setenv(env_key, "75")
    monkeypatch.setenv("VLLM_WORKER_MPS_ACTIVE_THREAD_PERCENTAGES", "100,60")
    context = Mock()
    context.get_start_method.return_value = "spawn"
    context.Pipe.side_effect = lambda **_: (Mock(), Mock())
    seen = []
    context.Process.return_value.start.side_effect = lambda: seen.append(
        os.environ[env_key]
    )
    monkeypatch.setattr(multiproc_executor, "get_mp_context", lambda: context)
    monkeypatch.setattr(
        multiproc_executor.numa_utils,
        "configure_subprocess",
        lambda *_, **__: nullcontext(),
    )

    config = SimpleNamespace(parallel_config=SimpleNamespace(local_world_size=2))
    for rank in range(2):
        WorkerProc.make_worker_process(config, rank, rank, "", None, Mock(), True)
        assert os.environ[env_key] == "75"
    assert seen == ["100", "60"]
