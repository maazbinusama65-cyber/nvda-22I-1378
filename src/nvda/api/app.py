"""Student-hosted API on :8000. Never exposes the instructor token or any secret."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse

from nvda.agent.runtime import Runtime
from nvda.config import Config
from nvda.metrics import Metrics


def create_app(cfg: Config | None = None, *, runtime: Runtime | None = None, bootstrap: bool = False,
               autostart: bool = True) -> FastAPI:
    config = cfg or (runtime.cfg if runtime else Config.from_env(os.environ))
    rt = runtime or Runtime(config, metrics=Metrics(), bootstrap=bootstrap, autostart=autostart)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        rt.start()  # replay: the listener starts with the service, no manual step
        try:
            yield
        finally:
            rt.stop()

    app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)
    app.state.runtime = rt

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "roll_no": config.roll_no}

    @app.get("/ready")
    def ready() -> JSONResponse:
        loaded = rt.serving.loaded
        return JSONResponse({"ready": loaded is not None, "model_version": loaded.version if loaded else None},
                            status_code=200 if loaded is not None else 503)

    @app.get("/prediction/latest")
    def latest() -> JSONResponse:
        payload = rt.agent.latest_prediction() if rt.agent else None
        if payload is None:
            return JSONResponse({"error_code": "NO_PREDICTION", "message": "no prediction attempted yet"}, status_code=404)
        return JSONResponse(payload)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(rt.metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/agent/status")
    def status() -> dict[str, Any]:
        if rt.agent is None:
            return {"roll_no": config.roll_no, "last_event_id": None, "state": "DISABLED", "last_action": None,
                    "model_version": rt.serving.loaded.version if rt.serving.loaded else None,
                    "drift_detected": None, "last_receipt_id": None}
        snap = rt.agent.status.snapshot(config.roll_no)
        if snap["model_version"] is None and rt.serving.loaded:
            snap["model_version"] = rt.serving.loaded.version
        return snap

    return app


def app_from_env() -> FastAPI:
    """Uvicorn factory: `uvicorn nvda.api.app:app_from_env --factory`."""
    return create_app(Config.from_env(os.environ), bootstrap=True)
