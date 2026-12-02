"""FastAPI single-port LAN dashboard server (REST, 10-15 Hz WebSocket, static SPA)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from evotrade.core.config import ArenaConfig
from evotrade.ecology.runner import ArenaRunner

from .controller import DashboardController, UnsupportedModeError, sanitize_telemetry_json
from .schemas import (
    AlertConfigRequest,
    CheckpointLoadRequest,
    CheckpointSaveRequest,
    ExperimentCompareRequest,
    ExperimentSnapshotRequest,
    HealthResponse,
    MetaPortfolioBuildRequest,
    MutationControlRequest,
    PaperStartRequest,
    PauseControlRequest,
    RoundsConfigureRequest,
    SpeedControlRequest,
    SyntheticControlRequest,
    ValidationRunRequest,
    ValidationStatusResponse,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="color-scheme" content="dark light">
  <title>EvoTrade Arena</title>
</head>
<body>
  <main id="root">
    <h1>EvoTrade Arena Dashboard API</h1>
    <p>Build frontend/dist via npm run build.</p>
  </main>
</body>
</html>
"""


def _resolve_dist_dir(raw_dir: str) -> Path:
    candidate = Path(raw_dir)
    if candidate.is_absolute() or candidate.is_dir():
        return candidate
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.is_dir():
        return repo_candidate
    return candidate


def _clamp_ws_hz(ws_hz: float | None, config: ArenaConfig) -> float:
    raw = float(config.server.ws_hz if ws_hz is None else ws_hz)
    return min(15.0, max(10.0, raw))


def _sanitize_json_value(value: Any, *, nonfinite_fallback: Any = 0.0) -> Any:
    """Recursively convert non-finite floats, bytes, and exceptions to JSON-safe values."""
    return sanitize_telemetry_json(value, nonfinite_fallback=nonfinite_fallback)


def create_app(
    config: ArenaConfig | None = None,
    *,
    offline: bool = False,
    runner: ArenaRunner | None = None,
    export_dir: Path | str = "exports/finalists",
    checkpoint_dir: Path | str | None = None,
    experiments_db: Path | str = "data/experiments.db",
    auto_step: bool = True,
    ws_hz: float | None = None,
) -> FastAPI:
    """Create and configure the EvoTrade Arena FastAPI application."""
    controller = DashboardController(
        config=config,
        offline=offline,
        runner=runner,
        export_dir=export_dir,
        checkpoint_dir=checkpoint_dir,
        experiments_db=experiments_db,
        auto_step=auto_step,
    )
    eff_ws_hz = _clamp_ws_hz(ws_hz, controller.config)
    pace_hz = max(eff_ws_hz, 10.05) if eff_ws_hz <= 10.05 else eff_ws_hz
    ws_interval = 1.0 / pace_hz

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        controller.start()
        try:
            yield
        finally:
            controller.stop()

    app = FastAPI(
        title="EvoTrade Arena Dashboard",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.controller = controller
    app.state.ws_hz = eff_ws_hz

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = _sanitize_json_value(exc.errors(), nonfinite_fallback="NaN")
        return JSONResponse(status_code=422, content={"detail": sanitized_errors})

    @app.exception_handler(ValidationError)
    async def pydantic_validation_exception_handler(
        _request: Request,
        exc: ValidationError,
    ) -> JSONResponse:
        sanitized_errors = _sanitize_json_value(exc.errors(), nonfinite_fallback="NaN")
        return JSONResponse(status_code=422, content={"detail": sanitized_errors})

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def api_health() -> dict[str, Any]:
        health = controller.get_health()
        health["ws_hz"] = eff_ws_hz
        out: dict[str, Any] = _sanitize_json_value(health)
        return out

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        sanitized = _sanitize_json_value(controller.get_state())
        return JSONResponse(content=json.loads(json.dumps(sanitized, allow_nan=False)))

    @app.get("/api/genealogy")
    def api_genealogy() -> JSONResponse:
        sanitized = _sanitize_json_value(controller.get_genealogy())
        return JSONResponse(content=json.loads(json.dumps(sanitized, allow_nan=False)))

    @app.get("/api/cryobank")
    def api_cryobank() -> JSONResponse:
        sanitized = _sanitize_json_value(controller.get_cryobank())
        return JSONResponse(content=json.loads(json.dumps(sanitized, allow_nan=False)))

    @app.get("/api/finalists")
    def api_finalists() -> list[dict[str, Any]]:
        res: list[dict[str, Any]] = _sanitize_json_value(controller.get_finalists())
        return res

    @app.get("/api/bots/{bot_id}")
    def api_bot_detail(bot_id: str) -> JSONResponse:
        detail = controller.get_bot_detail(bot_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Bot {bot_id!r} not found")
        sanitized = _sanitize_json_value(detail)
        return JSONResponse(content=json.loads(json.dumps(sanitized, allow_nan=False)))

    @app.get("/api/checkpoints")
    def api_checkpoints_list() -> list[dict[str, Any]]:
        res: list[dict[str, Any]] = _sanitize_json_value(controller.list_checkpoints())
        return res

    @app.post("/api/checkpoints/save")
    def api_checkpoints_save(body: CheckpointSaveRequest | None = None) -> dict[str, Any]:
        req = body if body is not None else CheckpointSaveRequest()
        try:
            saved = controller.save_checkpoint(name=req.name)
            return {"status": "ok", "checkpoint": _sanitize_json_value(saved)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/checkpoints/load")
    def api_checkpoints_load(body: CheckpointLoadRequest) -> dict[str, Any]:
        try:
            loaded = controller.load_checkpoint(body.filename)
            return {"status": "ok", "checkpoint": _sanitize_json_value(loaded)}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/finalists/meta-portfolio")
    def api_meta_portfolio_get() -> dict[str, Any]:
        meta = controller.get_meta_portfolio()
        return {"exists": meta is not None, "meta_portfolio": meta}

    @app.post("/api/finalists/meta-portfolio")
    def api_meta_portfolio_build(
        body: MetaPortfolioBuildRequest | None = None,
    ) -> dict[str, Any]:
        req = body if body is not None else MetaPortfolioBuildRequest()
        try:
            manifest = controller.build_meta_portfolio(req)
            return {"status": "ok", "meta_portfolio": manifest}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/experiments")
    def api_experiments_list(limit: int = 50) -> list[dict[str, Any]]:
        return controller.list_experiments(limit=limit)

    @app.post("/api/experiments/snapshot")
    def api_experiments_snapshot(
        body: ExperimentSnapshotRequest | None = None,
    ) -> dict[str, Any]:
        req = body if body is not None else ExperimentSnapshotRequest()
        rec = controller.record_current_experiment(req)
        return {"status": "ok", "experiment": rec}

    @app.post("/api/experiments/compare")
    def api_experiments_compare(body: ExperimentCompareRequest) -> dict[str, Any]:
        return controller.compare_experiments(body.run_ids)

    @app.delete("/api/experiments/{run_id}")
    def api_experiments_delete(run_id: str) -> dict[str, Any]:
        deleted = controller.delete_experiment(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Experiment {run_id!r} not found")
        return {"status": "ok", "deleted": run_id}

    @app.get("/api/paper/status")
    def api_paper_status() -> dict[str, Any]:
        return controller.get_paper_status()

    @app.post("/api/paper/start")
    def api_paper_start(body: PaperStartRequest) -> dict[str, Any]:
        try:
            return controller.start_paper_trading(body)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/paper/stop")
    def api_paper_stop() -> dict[str, Any]:
        return controller.stop_paper_trading()

    @app.get("/api/alerts/status")
    def api_alerts_status() -> dict[str, Any]:
        return controller.get_alert_status()

    @app.post("/api/alerts/config")
    def api_alerts_config(body: AlertConfigRequest) -> dict[str, Any]:
        try:
            return controller.update_alert_config(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/alerts/test")
    def api_alerts_test() -> dict[str, Any]:
        return controller.send_test_alert()

    @app.get("/api/rounds/status")
    def api_rounds_status() -> JSONResponse:
        sanitized = _sanitize_json_value(controller.get_round_status())
        return JSONResponse(content=json.loads(json.dumps(sanitized, allow_nan=False)))

    @app.get("/api/rounds/estimate")
    def api_rounds_estimate(
        period_days: float = 30.0,
        timeframe: str = "15m",
        turbo: bool = True,
    ) -> dict[str, Any]:
        try:
            return controller.estimate_round(
                period_days=period_days,
                timeframe=timeframe,
                turbo=turbo,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rounds/configure")
    def api_rounds_configure(body: RoundsConfigureRequest) -> JSONResponse:
        try:
            status = controller.configure_rounds(body)
            sanitized = _sanitize_json_value(status)
            return JSONResponse(content=json.loads(json.dumps(sanitized, allow_nan=False)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rounds/complete-turbo")
    def api_rounds_complete_turbo() -> JSONResponse:
        try:
            status = controller.complete_round_turbo()
            sanitized = _sanitize_json_value(status)
            return JSONResponse(content=json.loads(json.dumps(sanitized, allow_nan=False)))
        except UnsupportedModeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/control/pause")
    def api_control_pause(body: PauseControlRequest) -> dict[str, Any]:
        return controller.set_paused(body.paused)

    @app.post("/api/control/speed")
    def api_control_speed(body: SpeedControlRequest) -> dict[str, Any]:
        try:
            return controller.set_speed(body.speed_multiplier)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/control/mutation")
    def api_control_mutation(body: MutationControlRequest) -> dict[str, Any]:
        try:
            return controller.set_mutation_rates(
                small_mutation_rate=body.small_mutation_rate,
                large_mutation_rate=body.large_mutation_rate,
                crossover_rate=body.crossover_rate,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/control/synthetic")
    def api_control_synthetic(body: SyntheticControlRequest) -> dict[str, Any]:
        try:
            payload = body.model_dump(exclude_none=True)
            return controller.update_synthetic_params(**payload)
        except UnsupportedModeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/validation/run", response_model=ValidationStatusResponse)
    def api_validation_run(
        body: ValidationRunRequest | None = None,
    ) -> dict[str, Any]:
        req = body if body is not None else ValidationRunRequest()
        return controller.trigger_validation(req)

    @app.get("/api/validation/status", response_model=ValidationStatusResponse)
    def api_validation_status() -> dict[str, Any]:
        return controller.get_validation_status()

    @app.websocket("/ws/arena")
    async def ws_arena(websocket: WebSocket) -> None:
        await websocket.accept()
        controller.increment_ws_clients()
        try:
            snapshot = _sanitize_json_value(controller.get_snapshot())
            await websocket.send_text(json.dumps(snapshot, allow_nan=False))
            last_seq = int(snapshot.get("seq", 0))
            loop = asyncio.get_running_loop()
            next_tick = loop.time() + ws_interval
            while True:
                now = loop.time()
                delay = next_tick - now
                if delay > 0.0:
                    await asyncio.sleep(delay)
                next_tick += ws_interval
                if next_tick < loop.time():
                    next_tick = loop.time() + ws_interval
                delta = _sanitize_json_value(controller.get_delta(last_seq))
                await websocket.send_text(json.dumps(delta, allow_nan=False))
                last_seq = int(delta.get("seq", last_seq))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            controller.decrement_ws_clients()

    dist_dir = _resolve_dist_dir(controller.config.server.frontend_dist_dir)
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    def _serve_index() -> Response:
        index_path = dist_dir / "index.html"
        if index_path.is_file():
            return FileResponse(index_path, media_type="text/html")
        return HTMLResponse(content=_FALLBACK_HTML, status_code=200)

    @app.get("/", include_in_schema=False)
    def spa_root() -> Response:
        return _serve_index()

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str) -> Response:
        normalized = full_path.lstrip("/")
        if (
            normalized == "api"
            or normalized.startswith("api/")
            or normalized == "ws"
            or normalized.startswith("ws/")
        ):
            raise HTTPException(status_code=404, detail="Not Found")

        if dist_dir.is_dir():
            dist_root = dist_dir.resolve()
            candidate = (dist_root / normalized).resolve()
            if not candidate.is_relative_to(dist_root):
                raise HTTPException(status_code=404, detail="Not Found")
            if candidate.is_file():
                return FileResponse(candidate)

        return _serve_index()

    return app


build_app = create_app
