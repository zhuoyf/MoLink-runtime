# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import hashlib
import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, StrictInt

import vllm.envs as envs
from vllm.distributed.pp_reconfigure.control import ReconfigurationController
from vllm.distributed.pp_reconfigure.errors import ReconfigurationValidationError

router = APIRouter(prefix="/molink")


class ReconfigureRequest(BaseModel):
    boundary: StrictInt
    mode: Literal["sync", "async", "async_no_patching"] = "sync"
    verify_kv: bool = False
    expected_version: StrictInt | None = None
    expected_boundary: StrictInt | None = None


class ResizeRequest(BaseModel):
    num_blocks: StrictInt


def controller(request):
    if not hasattr(request.app.state, "molink_controller"):
        request.app.state.molink_controller = ReconfigurationController(
            request.app.state.engine_client,
            envs.VLLM_PP_RECONFIGURE_LOG_DIR,
        )
    return request.app.state.molink_controller


@router.get("/monitor")
async def monitor(request: Request):
    control = controller(request)
    result = await control.state(True)
    result["configuration_version"] = control.version
    return result


@router.post("/reconfigure")
async def reconfigure(body: ReconfigureRequest, request: Request):
    try:
        return await asyncio.shield(
            controller(request).reconfigure(
                body.boundary,
                body.mode,
                body.verify_kv,
                expected_version=body.expected_version,
                expected_boundary=body.expected_boundary,
            )
        )
    except ReconfigurationValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/resource_status")
async def resource_status(request: Request):
    try:
        result = await request.app.state.engine_client.engine_core.call_utility_async(
            "molink_resource_state"
        )
        result["configuration_version"] = controller(request).version
        return result
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/resize_kv")
async def resize_kv(body: ResizeRequest, request: Request):
    control = controller(request)
    if control.lock.locked():
        raise HTTPException(
            status_code=409, detail="a reconfiguration is already running"
        )
    async with control.lock:
        control.version += 1
        try:
            return await control.engine.engine_core.call_utility_async(
                "molink_resize_kv", body.num_blocks
            )
        except ReconfigurationValidationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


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
                config = OptimizerConfig(**params)
                model_config = app.state.vllm_config.model_config
                hf_config = model_config.hf_text_config
                boundaries = partition_boundaries(
                    hf_config.num_hidden_layers, config.stack_size
                )
                if config.stack_size != envs.VLLM_PP_RECONFIGURE_STACK_SIZE:
                    raise ValueError("adaptive and runtime stack sizes must match")
                monitored = os.environ.get("HETVLLM_RESOURCE_MONITOR", "1") == "1"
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
                    config_file = Path(model_config.model) / "config.json"
                    if (
                        conditions.get("config_sha256")
                        != hashlib.sha256(config_file.read_bytes()).hexdigest()
                    ):
                        raise ValueError(
                            "adaptive profile model configuration does not match"
                        )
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
