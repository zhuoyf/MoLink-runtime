# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import math
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, StrictInt

import vllm.envs as envs
from vllm.distributed.pp_reconfigure import resource_monitor_enabled
from vllm.distributed.pp_reconfigure.control import ReconfigurationController
from vllm.distributed.pp_reconfigure.errors import ReconfigurationValidationError

router = APIRouter(prefix="/molink")


class ReconfigureRequest(BaseModel):
    boundary: StrictInt
    mode: Literal["sync", "async", "async_no_patching"] = "sync"
    verify_kv: bool = False
    expected_version: StrictInt | None = None
    expected_boundary: StrictInt | None = None
    kv_block_limit: StrictInt | None = None
    bounded_patch_wait: bool = False


class ResizeRequest(BaseModel):
    num_blocks: StrictInt
    recompute: bool = False


def controller(request):
    if not hasattr(request.app.state, "molink_controller"):
        request.app.state.molink_controller = ReconfigurationController(
            request.app.state.engine_client,
            envs.VLLM_PP_RECONFIGURE_LOG_DIR,
        )
    return request.app.state.molink_controller


def require_mutation():
    mode = os.environ.get("MOLINK_MODE")
    if mode in ("molink-static", "monitor-only", "observe"):
        raise HTTPException(status_code=409, detail=f"{mode} mode is read-only")


@router.get("/monitor")
async def monitor(request: Request):
    control = controller(request)
    monitored = resource_monitor_enabled()
    version = control.version
    result = await control.state(include_workers=not monitored)
    if monitored:
        result["workers"] = []
        with suppress(ReconfigurationValidationError):
            resource = await control.resource_state()
            if (
                resource["configuration_version"] == version
                and resource["boundary"] == result["boundary"]
            ):
                result["workers"] = [w["metrics"] for w in resource["workers"]]
    result["configuration_version"] = version
    return result


@router.post("/reconfigure")
async def reconfigure(body: ReconfigureRequest, request: Request):
    require_mutation()
    try:
        return await asyncio.shield(
            controller(request).reconfigure(
                body.boundary,
                body.mode,
                body.verify_kv,
                expected_version=body.expected_version,
                expected_boundary=body.expected_boundary,
                kv_block_limit=body.kv_block_limit,
                bounded_patch_wait=body.bounded_patch_wait,
            )
        )
    except ReconfigurationValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/resource_status")
async def resource_status(request: Request):
    try:
        return await controller(request).resource_state()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/diagnostics")
async def diagnostics(request: Request):
    if not envs.VLLM_PP_RECONFIGURE_DIAGNOSTICS:
        raise HTTPException(status_code=404)
    report = await controller(request).engine.engine_core.call_utility_async(
        "molink_diagnostics"
    )
    adaptive = getattr(request.app.state, "molink_adaptive", None)
    report["decision_latency_ms"] = (
        (adaptive.latest or {}).get("decision_latency_ms") if adaptive else None
    )
    return report


@router.post("/resize_kv")
async def resize_kv(body: ResizeRequest, request: Request):
    require_mutation()
    control = controller(request)
    if control.lock.locked():
        raise HTTPException(
            status_code=409, detail="a reconfiguration is already running"
        )
    async with control.lock:
        control.version += 1
        paused_here = resume_after = False
        try:
            if body.recompute:
                if await control.engine.is_paused():
                    raise ReconfigurationValidationError("engine is already paused")
                await control.engine.engine_core.pause_scheduler_async(
                    mode="keep", clear_cache=False
                )
                paused_here = True
            result = await control.engine.engine_core.call_utility_async(
                "molink_resize_kv", body.num_blocks, body.recompute
            )
            resume_after = True
            return result
        except ReconfigurationValidationError as exc:
            resume_after = True
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
            if paused_here and resume_after:
                await control.engine.resume_generation()


@router.get("/migration_capacity")
async def migration_capacity(boundary: int, request: Request):
    control = controller(request)
    if control.lock.locked():
        raise HTTPException(
            status_code=409, detail="a reconfiguration is already running"
        )
    async with control.lock:
        try:
            return await control.engine.engine_core.call_utility_async(
                "molink_migration_capacity", boundary
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


class AdmissionRequest(BaseModel):
    action: Literal["open", "close", "renew"]
    owner: str
    timeout: float = 10


@router.get("/admission")
async def admission_status(request: Request):
    return await controller(request).engine.engine_core.call_utility_async(
        "molink_admission_gate"
    )


@router.post("/admission")
async def admission_update(body: AdmissionRequest, request: Request):
    require_mutation()
    try:
        return await controller(request).engine.engine_core.call_utility_async(
            "molink_admission_gate", body.action, body.owner, body.timeout
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def attach_router(app: FastAPI):
    if envs.VLLM_PP_RECONFIGURE_ENABLED:
        app.include_router(router)
        profile = envs.VLLM_PP_ADAPTIVE_PROFILE
        mode = envs.VLLM_PP_ADAPTIVE_MODE or ("full" if profile else "")
        if mode:
            from vllm.distributed.pp_reconfigure.adaptive.optimizer import (
                OptimizerConfig,
                partition_boundaries,
            )
            from vllm.distributed.pp_reconfigure.adaptive.runtime import (
                AdaptiveScheduler,
            )

            async def start_adaptive():
                control = ReconfigurationController(
                    app.state.engine_client, envs.VLLM_PP_RECONFIGURE_LOG_DIR
                )
                app.state.molink_controller = control
                params = json.loads(envs.VLLM_PP_ADAPTIVE_CONFIG)
                params.setdefault("stack_size", envs.VLLM_PP_RECONFIGURE_STACK_SIZE)
                params["mode"] = mode
                if os.environ.get("MOLINK_MODE") == "observe":
                    params["migration_enabled"] = False
                config = OptimizerConfig(**params)
                if (
                    os.environ.get("MOLINK_MODE") == "observe"
                    and not config.auto_schedule
                ):
                    raise ValueError("Observe mode requires auto_schedule=true")
                model_config = app.state.vllm_config.model_config
                hf_config = model_config.hf_text_config
                boundaries = partition_boundaries(
                    hf_config.num_hidden_layers, config.stack_size
                )
                if config.stack_size != envs.VLLM_PP_RECONFIGURE_STACK_SIZE:
                    raise ValueError("adaptive and runtime stack sizes must match")
                monitored = resource_monitor_enabled()
                predictive = config.auto_schedule and mode not in (
                    "static",
                    "oracle-replay",
                )
                if predictive and (not profile or not monitored):
                    raise ValueError(
                        "predictive scheduling requires a profile and monitoring"
                    )
                replay = []
                if mode == "oracle-replay":
                    replay_path = envs.VLLM_PP_ADAPTIVE_REPLAY
                    if not replay_path:
                        raise ValueError(
                            "oracle replay requires VLLM_PP_ADAPTIVE_REPLAY"
                        )
                    plan = json.loads(Path(replay_path).read_text())
                    previous = 0
                    for item in plan:
                        at, boundary = item["at_seconds"], item["boundary"]
                        if (
                            not math.isfinite(at)
                            or at < previous
                            or type(boundary) is not int
                            or boundary not in boundaries
                        ):
                            raise ValueError(
                                "invalid or out-of-order oracle replay entry"
                            )
                        replay.append((at, boundary))
                        previous = at
                scheduler = AdaptiveScheduler(
                    control,
                    profile,
                    envs.VLLM_PP_ADAPTIVE_LOG_DIR,
                    config,
                    interval=envs.VLLM_PP_ADAPTIVE_INTERVAL,
                    replay=replay,
                    monitor=monitored,
                )
                conditions = scheduler.model.conditions
                if profile:
                    if conditions.get("stack_size") != config.stack_size:
                        raise ValueError(
                            "adaptive profile layer stacking does not match"
                        )
                    from vllm.distributed.pp_reconfigure.adaptive.model import (
                        model_fingerprint,
                    )

                    if conditions.get("model_fingerprint") != model_fingerprint(
                        model_config.model
                    ):
                        raise ValueError(
                            "adaptive profile model fingerprint does not match"
                        )
                    if monitored:
                        deadline = asyncio.get_running_loop().time() + 20
                        while True:
                            reports = await control.resource_state()
                            workers = reports["workers"]
                            if len(workers) == 2 and all(
                                "sample_error" not in w["metrics"] for w in workers
                            ):
                                break
                            if asyncio.get_running_loop().time() > deadline:
                                raise ValueError(
                                    "adaptive profile requires fresh worker snapshots"
                                )
                            await asyncio.sleep(0.25)
                        scheduler.ingest(reports, reports["configuration_version"])
                    if conditions.get("dtype") != str(model_config.dtype).removeprefix(
                        "torch."
                    ):
                        raise ValueError("adaptive profile dtype does not match")
                    if (
                        invariant := conditions.get("batch_invariant")
                    ) is not None and invariant != envs.VLLM_BATCH_INVARIANT:
                        raise ValueError(
                            "adaptive profile batch invariance does not match"
                        )
                conditions.setdefault("total_layers", hf_config.num_hidden_layers)
                conditions.setdefault(
                    "activation_bytes_per_token",
                    hf_config.hidden_size * model_config.dtype.itemsize,
                )
                if alpha := envs.VLLM_PP_ADAPTIVE_ALPHA:
                    from vllm.distributed.pp_reconfigure.adaptive.model import (
                        PerformanceModel,
                    )

                    scheduler.model.alpha = PerformanceModel(float(alpha)).alpha
                app.state.molink_adaptive = scheduler
                scheduler.start()

            async def stop_adaptive():
                if scheduler := getattr(app.state, "molink_adaptive", None):
                    await scheduler.stop()

            previous_lifespan = app.router.lifespan_context

            @asynccontextmanager
            async def adaptive_lifespan(application):
                async with previous_lifespan(application):
                    await start_adaptive()
                    try:
                        yield
                    finally:
                        await stop_adaptive()

            app.router.lifespan_context = adaptive_lifespan


@router.get("/adaptive/status")
async def adaptive_status(request: Request):
    scheduler = getattr(request.app.state, "molink_adaptive", None)
    return scheduler.status() if scheduler else {"running": False}
