"""M4B unit and integration tests for FastAPI dashboard REST, WebSocket, and validation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from evotrade.core.config import ArenaConfig
from evotrade.core.types import MarketStepView
from evotrade.dashboard.app import build_app, create_app
from evotrade.dashboard.controller import DashboardController
from evotrade.ecology.runner import ArenaRunner


class _FiniteFeed:
    """Deterministic finite DataFeed raising StopIteration after N bars."""

    def __init__(self, views: list[MarketStepView]) -> None:
        self._views = views
        self._idx = 0

    def next_step(self) -> MarketStepView:
        if self._idx >= len(self._views):
            raise StopIteration("Feed exhausted")
        v = self._views[self._idx]
        self._idx += 1
        return v

    def reset(self, seed: int | None = None) -> None:
        _ = seed
        self._idx = 0


def test_dashboard_rest_endpoints_and_recent_candles(tmp_path: Path) -> None:
    cfg = ArenaConfig.from_yaml("configs/live_lan.yaml")
    app = create_app(config=cfg, offline=True, export_dir=tmp_path / "finalists")
    assert build_app is create_app

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers.get("content-type", "")

        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["data_mode"] == "hybrid"
        assert 10.0 <= h_json["ws_hz"] <= 15.0

        # Allow background stepper to execute a couple of steps
        deadline = time.monotonic() + 3.0
        state_json: dict[str, Any] = {}
        while time.monotonic() < deadline:
            state_resp = client.get("/api/state")
            assert state_resp.status_code == 200
            state_json = state_resp.json()
            if state_json.get("steps_executed", 0) >= 2 and state_json.get("recent_candles"):
                break
            time.sleep(0.05)

        assert len(state_json.get("bots", [])) == 144
        assert len(state_json.get("recent_candles", [])) >= 1

        genealogy = client.get("/api/genealogy")
        assert genealogy.status_code == 200
        g_json = genealogy.json()
        assert "events" in g_json and "bots_lineage" in g_json
        assert len(g_json["bots_lineage"]) == 144

        cryobank = client.get("/api/cryobank")
        assert cryobank.status_code == 200
        assert "counts_by_regime" in cryobank.json()

        finalists = client.get("/api/finalists")
        assert finalists.status_code == 200
        assert finalists.json() == []


def test_dashboard_ws_snapshot_and_throttled_deltas_even_when_paused(tmp_path: Path) -> None:
    cfg = ArenaConfig.from_yaml("configs/live_lan.yaml")
    app = create_app(
        config=cfg,
        offline=True,
        export_dir=tmp_path / "finalists",
        ws_hz=12.0,
    )

    with TestClient(app) as client, client.websocket_connect("/ws/arena") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["seq"] >= 1
        assert len(snap["payload"]["bots"]) == 144

        # Pause simulation and verify WS continues emitting non-stalling frames
        assert client.post("/api/control/pause", json={"paused": True}).status_code == 200
        prev_seq = int(snap["seq"])
        for _ in range(3):
            frame = ws.receive_json()
            assert frame["type"] in ("delta", "snapshot")
            assert int(frame["seq"]) >= prev_seq
            prev_seq = int(frame["seq"])


def test_dashboard_controls_validation_and_historical_only_400(tmp_path: Path) -> None:
    cfg_hist = ArenaConfig.from_yaml(
        "configs/live_lan.yaml",
        overrides={"data": {"mode": "historical_only"}},
    )
    app_hist = create_app(
        config=cfg_hist,
        offline=True,
        export_dir=tmp_path / "finalists_hist",
        auto_step=False,
    )

    with TestClient(app_hist) as client:
        # offline=True must preserve historical_only mode
        assert client.get("/api/health").json()["data_mode"] == "historical_only"

        r_syn_400 = client.post("/api/control/synthetic", json={"volatility_scale": 1.4})
        assert r_syn_400.status_code == 400

        assert client.post("/api/control/speed", json={"speed_multiplier": -1.0}).status_code == 422
        assert client.post("/api/control/mutation", json={}).status_code == 422
        assert client.post("/api/control/synthetic", json={}).status_code == 422
        assert (
            client.post("/api/control/synthetic", json={"unknown_param": 1.0}).status_code == 422
        )

    cfg_hyb = ArenaConfig.from_yaml("configs/live_lan.yaml")
    app_hyb = create_app(
        config=cfg_hyb,
        offline=True,
        export_dir=tmp_path / "finalists_hyb",
        auto_step=False,
    )
    with TestClient(app_hyb) as client:
        before_hashes = {
            b["bot_id"]: b["genome_hash"] for b in client.get("/api/state").json()["bots"]
        }

        assert client.post("/api/control/pause", json={"paused": True}).status_code == 200
        assert client.get("/api/health").json()["paused"] is True
        assert client.post("/api/control/speed", json={"speed_multiplier": 3.5}).status_code == 200
        assert (
            client.post(
                "/api/control/mutation",
                json={
                    "small_mutation_rate": 0.2,
                    "large_mutation_rate": 0.05,
                    "crossover_rate": 0.5,
                },
            ).status_code
            == 200
        )
        r_syn_ok = client.post(
            "/api/control/synthetic",
            json={"volatility_scale": 1.4, "jump_intensity": 2.0},
        )
        assert r_syn_ok.status_code == 200
        assert r_syn_ok.json()["synthetic_params"]["volatility_scale"] == 1.4

        after_hashes = {
            b["bot_id"]: b["genome_hash"] for b in client.get("/api/state").json()["bots"]
        }
        assert before_hashes == after_hashes


def test_dashboard_spa_path_traversal_and_api_404(tmp_path: Path) -> None:
    cfg = ArenaConfig.from_yaml("configs/live_lan.yaml")
    app = create_app(
        config=cfg,
        offline=True,
        export_dir=tmp_path / "finalists",
        auto_step=False,
    )
    with TestClient(app) as client:
        assert client.get("/api/does-not-exist").status_code == 404
        assert client.get("/ws/does-not-exist").status_code == 404
        # Traversal attempt must not return pyproject.toml
        resp = client.get("/..%2F..%2Fpyproject.toml")
        assert resp.status_code in (200, 404)
        assert "hatchling" not in resp.text


def test_controller_handles_finite_feed_exhaustion_cleanly(tmp_path: Path) -> None:
    from evotrade.validation.pipeline import build_offline_step_views

    cfg = ArenaConfig.from_yaml("configs/live_lan.yaml")
    views = build_offline_step_views(
        symbol=cfg.sim.symbol,
        total_bars=3,
        config=cfg,
        seed=7,
        offline=True,
    )
    runner = ArenaRunner(config=cfg, seed=7, device="cpu", feed=_FiniteFeed(views))
    ctrl = DashboardController(
        config=cfg,
        offline=True,
        runner=runner,
        export_dir=tmp_path / "finalists",
        auto_step=False,
    )
    assert ctrl.step_once() is not None
    assert ctrl.step_once() is not None
    assert ctrl.step_once() is not None
    assert ctrl.step_once() is None
    assert ctrl.get_health()["exhausted"] is True
    assert ctrl.get_health()["paused"] is True


def test_dashboard_async_validation_endpoint_uses_tmp_export_dir(tmp_path: Path) -> None:
    cfg = ArenaConfig.from_yaml("configs/live_lan.yaml")
    export_dir = tmp_path / "finalists"
    app = create_app(
        config=cfg,
        offline=True,
        export_dir=export_dir,
        auto_step=False,
    )
    with TestClient(app) as client:
        r_start = client.post(
            "/api/validation/run",
            json={"candidate_limit": 1, "validation_bars": 1200, "offline": True},
        )
        assert r_start.status_code == 200
        assert r_start.json()["status"] in ("running", "completed")

        deadline = time.monotonic() + 30.0
        final_status: dict[str, Any] = {}
        while time.monotonic() < deadline:
            st = client.get("/api/validation/status").json()
            final_status = st
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert final_status["status"] == "completed", f"Validation failed: {final_status}"
        summary = final_status["summary"]
        assert summary["candidates_evaluated"] == 1
        assert "schema_hash" in summary


def test_dashboard_nonfinite_json_and_validation_k_bounds_return_422(tmp_path: Path) -> None:
    cfg = ArenaConfig.from_yaml("configs/live_lan.yaml")
    app = create_app(
        config=cfg,
        offline=True,
        export_dir=tmp_path / "finalists",
        auto_step=False,
    )
    nonfinite_cases = [
        ("/api/control/speed", b'{"speed_multiplier": NaN}'),
        ("/api/control/speed", b'{"speed_multiplier": Infinity}'),
        ("/api/control/speed", b'{"speed_multiplier": -Infinity}'),
        ("/api/control/mutation", b'{"small_mutation_rate": NaN}'),
        ("/api/control/mutation", b'{"crossover_rate": Infinity}'),
        ("/api/control/synthetic", b'{"volatility_scale": NaN}'),
        ("/api/control/synthetic", b'{"volatility_scale": Infinity}'),
        ("/api/control/synthetic", b'{"regime_bias": {"bull_trend": NaN}}'),
    ]
    with TestClient(app) as client:
        for endpoint, raw_body in nonfinite_cases:
            resp = client.post(
                endpoint,
                content=raw_body,
                headers={"Content-Type": "application/json"},
            )
            assert resp.status_code == 422, (
                f"Expected 422 for {endpoint} {raw_body!r}, got {resp.status_code}: {resp.text}"
            )
            detail = resp.json()["detail"]
            assert isinstance(detail, list) and len(detail) >= 1

        r_bad_k = client.post(
            "/api/validation/run",
            json={"candidate_limit": 1, "validation_bars": 1200, "min_k": 5, "top_k": 3},
        )
        assert r_bad_k.status_code == 422
        assert "min_k" in r_bad_k.text
