# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import time
import uuid
from pathlib import Path

from vllm.distributed.pp_reconfigure.errors import ReconfigurationValidationError
from vllm.distributed.pp_reconfigure.monitor import write_event


def validate_workers(workers):
    if len(workers) != 2 or {w.get("stage") for w in workers} != {0, 1}:
        raise ValueError("expected exactly two pipeline workers")
    failures = [w for w in workers if not w.get("ok")]
    if failures:
        error_type = (
            ReconfigurationValidationError
            if all(w.get("error_category") == "validation" for w in failures)
            else RuntimeError
        )
        raise error_type(str(failures))
    for key in (
        "old_boundary",
        "boundary",
        "num_blocks",
        "spec",
        "layout",
        "transport",
        "weight_manifest",
    ):
        if workers[0].get(key) != workers[1].get(key):
            raise ValueError(f"pipeline workers disagree on {key}")


def migration_limits(workers):
    """Shared capacity during transfer and after retiring the source layers."""
    final = min(w["max_final_blocks"] for w in workers)
    return min(final, min(w["max_intermediate_blocks"] for w in workers)), final


class ReconfigurationController:
    """Serialize manual transactions using vLLM's existing engine control plane."""

    def __init__(self, engine, log_root):
        self.engine = engine
        self.log_root = Path(log_root)
        self.lock = asyncio.Lock()
        self.version = 0

    async def state(self, include_workers=False):
        return await self.engine.engine_core.call_utility_async(
            "molink_state", include_workers
        )

    async def resource_state(self, *, allow_locked=False):
        from vllm.distributed.pp_reconfigure.resource_monitor import (
            read_resource_reports,
        )

        version = self.version
        result = await self.engine.engine_core.call_utility_async(
            "molink_resource_state"
        )
        workers = await asyncio.to_thread(
            read_resource_reports,
            result.pop("snapshot_dir"),
            result["scheduler_kv_used_blocks"],
        )
        if version != self.version or (self.lock.locked() and not allow_locked):
            raise ReconfigurationValidationError("configuration changed while sampling")
        result["workers"] = []
        for worker in workers:
            metrics = worker["metrics"]
            if metrics["sample_started"] >= result["layout_since"] and (
                "sample_error" in metrics
                or (
                    metrics["num_blocks"] == result["scheduler_num_blocks"]
                    and metrics["layer_range"][1 - worker["stage"]]
                    == result["boundary"]
                )
            ):
                result["workers"].append(worker)
        result["configuration_version"] = version
        return result

    async def reconfigure(
        self,
        boundary,
        mode="sync",
        verify_kv=False,
        *,
        expected_version=None,
        expected_boundary=None,
        kv_block_limit=None,
        bounded_patch_wait=False,
    ):
        if mode not in ("sync", "async", "async_no_patching"):
            raise ReconfigurationValidationError(
                "migration mode must be sync, async, or async_no_patching"
            )
        if kv_block_limit is not None and kv_block_limit < 2:
            raise ReconfigurationValidationError("KV block limit must be at least 2")
        if self.lock.locked():
            raise ReconfigurationValidationError("a reconfiguration is already running")
        async with self.lock:
            if expected_version is not None and expected_version != self.version:
                raise ReconfigurationValidationError(
                    "stale scheduler configuration version"
                )
            if expected_boundary is not None:
                current = await self.state()
                if current["boundary"] != expected_boundary:
                    raise ReconfigurationValidationError("stale scheduler partition")
            self.version += 1
            run_id = uuid.uuid4().hex
            directory = str(self.log_root / run_id)
            timings = {}
            pause_attempted = False
            paused = False
            finalized = False
            background_started = False
            transaction_started = time.perf_counter()
            pause_started = None
            live_stats = None
            original_capacity = None
            capacity_shrunk = False
            observation_active = False
            output_counters = {}
            weight_ready_ms = history_ready_ms = None
            history_bytes = parallel_started = None
            background_setup_ms = background_tail_ms = 0.0

            async def phase(name, operation):
                start = time.perf_counter()
                write_event(directory, name, event="begin", boundary=boundary)
                try:
                    result = await operation()
                except BaseException as exc:
                    write_event(directory, name, event="error", error=str(exc))
                    raise
                finally:
                    timings[name] = (time.perf_counter() - start) * 1000
                write_event(
                    directory,
                    name,
                    event="end",
                    elapsed_ms=timings[name],
                    result=result,
                )
                return result

            async def rpc(action):
                workers = await self.engine.engine_core.call_utility_async(
                    "molink_migrate", action, boundary, directory
                )
                validate_workers(workers)
                return workers

            try:
                if await self.engine.is_paused():
                    raise ReconfigurationValidationError("engine is already paused")
                output_counters[
                    "start"
                ] = await self.engine.engine_core.call_utility_async(
                    "molink_migration_observation", True
                )
                transaction_started = time.perf_counter()
                descriptions = await phase("validate", lambda: rpc("describe"))
                original_capacity = descriptions[0].get("num_blocks")
                resize_restore = None
                online = all(w.get("online_reconfiguration") for w in descriptions)
                if online:
                    shrink, resize_restore = migration_limits(descriptions)
                    if kv_block_limit is not None:
                        shrink = min(shrink, kv_block_limit)
                        resize_restore = min(resize_restore, kv_block_limit)
                    if shrink < 2:
                        raise ReconfigurationValidationError(
                            "insufficient memory for migration and null/live KV blocks"
                        )
                    if shrink < descriptions[0]["num_blocks"]:
                        await phase(
                            "resize_before",
                            lambda: self.engine.engine_core.call_utility_async(
                                "molink_resize_kv", shrink
                            ),
                        )
                        capacity_shrunk = True
                    checked = await phase(
                        "capacity_after_resize", lambda: rpc("describe")
                    )
                    if any(
                        w["num_blocks"]
                        > min(w["max_intermediate_blocks"], w["max_final_blocks"])
                        for w in checked
                    ):
                        raise ReconfigurationValidationError(
                            "physical peak capacity changed after KV resize"
                        )
                if kv_block_limit is not None and not online:
                    raise ReconfigurationValidationError(
                        "KV block limit requires online KV resizing"
                    )
                if mode != "sync":
                    if not online:
                        raise ReconfigurationValidationError(
                            "async migration requires "
                            "VLLM_PP_RECONFIGURE_ONLINE=1 at startup"
                        )
                    background_started = True
                    await phase("prepare_live", lambda: rpc("prepare_live"))
                    prepare_deadline = time.monotonic() + 180
                    while not all(w["prepared"] for w in await rpc("prepared_live")):
                        if time.monotonic() >= prepare_deadline:
                            raise TimeoutError(
                                "background KV allocation did not complete"
                            )
                        await asyncio.sleep(0.01)
                    pause_attempted = True
                    await phase(
                        "pause_for_live_enter",
                        lambda: self.engine.engine_core.pause_scheduler_async(
                            mode="keep", clear_cache=False
                        ),
                    )
                    paused = True
                    await phase("enter_live", lambda: rpc("enter_live"))
                    parallel_started = time.perf_counter()
                    background_setup_ms = (
                        parallel_started - transaction_started
                    ) * 1000
                    initiated = await phase(
                        "start_live",
                        lambda: rpc(
                            "start_history"
                            if mode == "async_no_patching"
                            else "start_live"
                        ),
                    )
                    await phase("resume_live", self.engine.resume_generation)
                    paused = False
                    history_bytes = initiated[0].get("history_bytes")
                    deadline = time.monotonic() + 180
                    while True:
                        progress = await rpc("progress_live")
                        source = next(w for w in progress if w["stage"] == w["source"])
                        destination = next(
                            w for w in progress if w["stage"] != w["source"]
                        )
                        elapsed_ms = (time.perf_counter() - parallel_started) * 1000
                        if weight_ready_ms is None and all(
                            w["weights_ready"] for w in progress
                        ):
                            weight_ready_ms = elapsed_ms
                        if history_ready_ms is None and all(
                            w["full_done"] for w in progress
                        ):
                            history_ready_ms = elapsed_ms
                        write_event(directory, "progress", workers=progress)
                        debt = source["scheduled"] - destination["applied"]
                        if (
                            weight_ready_ms is not None
                            and history_ready_ms is not None
                            and (
                                mode == "async_no_patching"
                                or debt < 50
                                # Avoid chasing a small, continuously replenished
                                # tail. The existing keep-pause drains and
                                # verifies every patch before commit.
                                or (
                                    bounded_patch_wait
                                    and debt <= 256
                                    and elapsed_ms
                                    - max(weight_ready_ms, history_ready_ms)
                                    >= 500
                                )
                            )
                        ):
                            background_tail_ms = max(
                                0, elapsed_ms - max(weight_ready_ms, history_ready_ms)
                            )
                            break
                        if time.monotonic() >= deadline:
                            raise TimeoutError("KV patching did not converge")
                        await asyncio.sleep(0.01)
                pause_attempted = True
                pause_started = time.perf_counter()
                # Engine acknowledgement includes the keep-pause pipeline drain.
                await phase(
                    "pause",
                    lambda: self.engine.engine_core.pause_scheduler_async(
                        mode="keep", clear_cache=False
                    ),
                )
                paused = True
                before = await self.state()
                output_counters["paused"] = before["output_counter"]
                if before["batch_queue_depth"]:
                    raise RuntimeError("pipeline batches did not drain")
                write_event(directory, "state", event="before", **before)
                if mode != "sync":
                    live_stats = await phase("sync_live", lambda: rpc("sync_live"))
                    parallel = live_stats
                else:
                    for action in ("prepare", "connect"):
                        await phase(action, lambda action=action: rpc(action))
                    if online:
                        await phase("enter_live", lambda: rpc("enter_live"))
                    parallel = await phase(
                        "load_and_transfer", lambda: rpc("load_and_transfer")
                    )
                    if online:
                        live_stats = parallel
                if live_stats is not None:
                    source = next(w for w in live_stats if w["stage"] == w["source"])
                    destination = next(
                        w for w in live_stats if w["stage"] != w["source"]
                    )
                    if (
                        not all(w["kv_ready"] for w in live_stats)
                        or source["dirty_slots"]
                        or source["scheduled"] != source["applied"]
                        or source["scheduled"] != destination["applied"]
                        or source.get("patch_version")
                        != destination.get("patch_version")
                    ):
                        raise RuntimeError("required KV updates remain before commit")
                verification = None
                if verify_kv:
                    verification = await phase(
                        "verify_live", lambda: rpc("verify_live")
                    )
                    if len({w["kv_digest"] for w in verification}) != 1:
                        raise RuntimeError("source/destination KV digest mismatch")
                await phase("commit", lambda: rpc("commit"))
                after = await self.state()
                for request_id, request in before["requests"].items():
                    if (
                        request_id in after["requests"]
                        and after["requests"][request_id] != request
                    ):
                        raise RuntimeError(f"request/KV mapping changed: {request_id}")
                write_event(directory, "state", event="after", **after)
                # After release begins, rollback is no longer safe on every rank.
                finalized = True
                finalized_workers = await phase("finalize", lambda: rpc("finalize"))
                deferred_cleanup = any(
                    w.get("cleanup_pending") for w in finalized_workers
                )

                async def restore_capacity():
                    if resize_restore is not None:
                        current = await self.state()
                        if resize_restore != current.get("num_blocks", resize_restore):
                            await phase(
                                "resize_after",
                                lambda: self.engine.engine_core.call_utility_async(
                                    "molink_resize_kv", resize_restore
                                ),
                            )

                if not deferred_cleanup:
                    await restore_capacity()
                await phase("resume", self.engine.resume_generation)
                paused = False
                output_counters[
                    "resumed"
                ] = await self.engine.engine_core.call_utility_async(
                    "molink_output_counter"
                )
                pause_ms = (time.perf_counter() - pause_started) * 1000
                if deferred_cleanup:

                    async def cleanup():
                        await rpc("start_cleanup")
                        deadline = time.monotonic() + 60
                        while not all(
                            w["cleanup_done"] for w in await rpc("cleanup_progress")
                        ):
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    "post-resume cleanup did not complete"
                                )
                            await asyncio.sleep(0.01)

                    await phase("cleanup", cleanup)
                    await restore_capacity()
                output_counters[
                    "end"
                ] = await self.engine.engine_core.call_utility_async(
                    "molink_migration_observation", False
                )
                observation_active = False
                total_ms = (time.perf_counter() - transaction_started) * 1000
                result = {
                    "status": "resumed",
                    "run_id": run_id,
                    "boundary": boundary,
                    "timings_ms": timings,
                    "load_and_transfer": parallel,
                    "log_dir": directory,
                    "snapshot": await self.state(True),
                    "mode": mode,
                    "total_ms": total_ms,
                    "pause_ms": pause_ms,
                    "kv_verification": verification,
                    "output_counters": output_counters,
                }
                if live_stats is not None:
                    source_stats = next(
                        w for w in live_stats if w["stage"] == w["source"]
                    )
                    communication = source_stats["communication_intervals_ms"]
                    computation = source_stats["compute_intervals_ms"]
                    communication_ms = sum(end - start for start, end in communication)
                    overlap_ms = sum(
                        max(0, min(ce, ge) - max(cs, gs))
                        for cs, ce in communication
                        for gs, ge in computation
                    )
                    result["metrics"] = {
                        "communication_ms": communication_ms,
                        "communication_bytes": source_stats["bytes"],
                        "compute_communication_overlap_ms": overlap_ms,
                        "overlap_fraction": overlap_ms / communication_ms
                        if communication_ms
                        else 0,
                        "inference_steps_during_migration": source_stats["steps"],
                    }
                    if history_bytes is not None:
                        assert (
                            weight_ready_ms is not None and history_ready_ms is not None
                        )
                        patch_ms = sum(
                            end - start
                            for start, end in source_stats["patch_intervals_ms"]
                        )
                        result["metrics"].update(
                            history_bytes=history_bytes,
                            patch_bytes=max(0, source_stats["bytes"] - history_bytes),
                            cost_ms={
                                "setup": background_setup_ms,
                                "weight": weight_ready_ms,
                                "history": history_ready_ms,
                                "patch": patch_ms,
                                "patch_tail": background_tail_ms,
                                "commit": pause_ms,
                                "cleanup": max(
                                    0,
                                    total_ms
                                    - pause_ms
                                    - background_setup_ms
                                    - max(weight_ready_ms, history_ready_ms)
                                    - background_tail_ms,
                                ),
                            },
                        )
                write_event(directory, "transaction", **result)
                return result
            except BaseException as exc:
                recovery = "unchanged"
                if background_started and not paused and not finalized:
                    try:
                        pause_attempted = True
                        await self.engine.engine_core.pause_scheduler_async(
                            mode="keep", clear_cache=False
                        )
                        paused = True
                    except Exception as recovery_error:
                        recovery = (
                            f"could not pause background migration: {recovery_error}"
                        )
                if paused and not finalized:
                    try:
                        await phase("rollback", lambda: rpc("rollback"))
                        await phase("resume", self.engine.resume_generation)
                        paused = False
                        recovery = "rolled_back_and_resumed"
                    except Exception as recovery_error:
                        recovery = f"paused: {recovery_error}"
                elif finalized and not paused:
                    recovery = (
                        "committed; service paused after finalization failure"
                        if await self.engine.is_paused()
                        else "committed_and_resumed; post-resume finalization failed"
                    )
                elif pause_attempted:
                    recovery = "pause state requires inspection"
                if capacity_shrunk and recovery in (
                    "unchanged",
                    "rolled_back_and_resumed",
                ):
                    try:
                        await phase(
                            "restore_capacity_on_failure",
                            lambda: self.engine.engine_core.call_utility_async(
                                "molink_resize_kv", original_capacity
                            ),
                        )
                    except Exception as capacity_error:
                        write_event(
                            directory,
                            "capacity_restore_failed",
                            error=str(capacity_error),
                        )
                write_event(
                    directory,
                    "transaction",
                    status="failed",
                    error=str(exc),
                    recovery=recovery,
                    timings_ms=timings,
                )
                error_type = (
                    ReconfigurationValidationError
                    if isinstance(exc, ReconfigurationValidationError)
                    and recovery in ("unchanged", "rolled_back_and_resumed")
                    else RuntimeError
                )
                raise error_type(
                    f"{exc}; recovery={recovery}; logs={directory}"
                ) from exc
            finally:
                if observation_active:
                    await self.engine.engine_core.call_utility_async(
                        "molink_migration_observation", False
                    )
