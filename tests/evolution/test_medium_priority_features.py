"""Tests for medium-priority features: macro-TF, Meta-Portfolio, Tracker, Paper & Alerts."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from evotrade.breeds.registry import BreedRegistry
from evotrade.core.config import ArenaConfig
from evotrade.core.types import BreedType, Candle1m
from evotrade.dashboard.app import create_app
from evotrade.ecology.tracker import ExperimentTracker
from evotrade.export.exporter import export_finalist_bundle
from evotrade.export.meta_portfolio import (
    build_and_export_meta_portfolio,
    compute_portfolio_weights,
    load_meta_portfolio,
)
from evotrade.export.notifier import WebhookNotifier
from evotrade.features.ring_buffer import FeaturePipeline
from evotrade.features.schema import FEATURE_GROUPS, FEATURE_INDEX
from evotrade.sim.constraints import resolve_pair_constraints


def test_macro_tf_15m_1h_and_microstructure_features_scale_invariant() -> None:
    pipe_a = FeaturePipeline(capacity=256, device="cpu")
    pipe_b = FeaturePipeline(capacity=256, device="cpu")
    scale = 125.0
    ts0 = 1_700_000_400_000  # aligned to hour boundary
    price = 100.0
    idx_a = 0
    idx_b = 0

    for i in range(140):
        # Smooth upward trend with varying funding rates
        drift = 1.0012 if (i % 7) != 0 else 0.9985
        o = price
        c = price * drift
        h = max(o, c) * 1.0008
        lo = min(o, c) * 0.9992
        fr = 0.0001 * (1.0 + 0.5 * np.sin(i / 10.0))
        ca = Candle1m(
            ts_ms=ts0 + i * 60_000,
            open=o,
            high=h,
            low=lo,
            close=c,
            volume=20.0 + i,
            funding_rate=fr,
        )
        cb = Candle1m(
            ts_ms=ts0 + i * 60_000,
            open=o * scale,
            high=h * scale,
            low=lo * scale,
            close=c * scale,
            volume=20.0 + i,
            funding_rate=fr,
        )
        idx_a, _ = pipe_a.push_candle(ca)
        idx_b, _ = pipe_b.push_candle(cb)
        price = c

    last_a = pipe_a.get_causal_numpy(idx_a, 1)[0]
    last_b = pipe_b.get_causal_numpy(idx_b, 1)[0]
    macro_cols = [FEATURE_INDEX[name] for name in FEATURE_GROUPS["macro_tf_microstructure"]]
    for col in macro_cols:
        assert np.isfinite(last_a[col])
        assert np.isclose(last_a[col], last_b[col], atol=1e-4, rtol=1e-4)
    # Every macro-TF & microstructure feature should be populated after 140m
    assert sum(abs(float(last_a[col])) > 1e-6 for col in macro_cols) >= 6


def test_meta_portfolio_weighting_export_and_inference(tmp_path: Path) -> None:
    weights = compute_portfolio_weights(
        [
            {"dsr": 0.98, "stage2": {"bootstrap_p95_dd": 0.10}},
            {"dsr": 0.50, "stage2": {"bootstrap_p95_dd": 0.25}},
        ],
        weighting="risk_parity",
    )
    assert len(weights) == 2
    assert np.isclose(sum(weights), 1.0)
    assert weights[0] > weights[1]

    cfg = ArenaConfig()
    reg = BreedRegistry(cfg.breeds)
    a1 = reg.random_agent(BreedType.LINEAR_LOGISTIC, "bot_meta_1", seed=11)
    a2 = reg.random_agent(BreedType.RULE_SPECIALIST, "bot_meta_2", seed=22)

    export_finalist_bundle(
        agent=a1,
        validation_report={"passed": True, "dsr": 0.96, "stage2": {"bootstrap_p95_dd": 0.12}},
        config=cfg,
        output_dir=tmp_path,
    )
    export_finalist_bundle(
        agent=a2,
        validation_report={"passed": True, "dsr": 0.85, "stage2": {"bootstrap_p95_dd": 0.20}},
        config=cfg,
        output_dir=tmp_path,
    )

    manifest = build_and_export_meta_portfolio(tmp_path, weighting="risk_parity")
    assert manifest["member_count"] == 2
    assert np.isclose(sum(m["weight"] for m in manifest["members"]), 1.0, atol=1e-4)

    meta_agent, loaded_manifest, _ = load_meta_portfolio(manifest["bundle_dir"])
    assert loaded_manifest["member_count"] == 2
    win = np.zeros((meta_agent.required_window, len(FEATURE_INDEX)), dtype=np.float32)
    st = np.zeros((6,), dtype=np.float32)
    dec = meta_agent.decide(win, st, resolve_pair_constraints("BTC/USDT"))
    assert dec.direction in (-1, 0, 1)
    assert 0.0 <= dec.size_pct <= 1.0


def test_sqlite_experiment_tracker_crud_and_diff(tmp_path: Path) -> None:
    tracker = ExperimentTracker(tmp_path / "experiments.db")
    r1 = tracker.record_run(
        name="run_low_mut",
        mode="headless_turbo",
        symbol="BTC/USDT",
        steps_executed=200,
        mean_equity=102.5,
        max_equity=115.0,
        config={"seed": 42, "ecology": {"small_mutation_rate": 0.40}},
    )
    r2 = tracker.record_run(
        name="run_high_mut",
        mode="headless_turbo",
        symbol="BTC/USDT",
        steps_executed=200,
        mean_equity=105.1,
        max_equity=122.4,
        config={"seed": 42, "ecology": {"small_mutation_rate": 0.85}},
    )

    runs = tracker.list_runs()
    assert len(runs) == 2

    comp = tracker.compare_runs([r1["run_id"], r2["run_id"]])
    assert len(comp["runs"]) == 2
    diff_params = {d["param"] for d in comp["config_diffs"]}
    assert "ecology.small_mutation_rate" in diff_params
    assert "seed" not in diff_params

    assert tracker.delete_run(r1["run_id"]) is True
    assert len(tracker.list_runs()) == 1


def test_webhook_notifier_formats_and_local_history() -> None:
    notifier = WebhookNotifier()
    discord_payload = notifier._build_payload(
        "https://discord.com/api/webhooks/123/abc", "", "validation", "Titolo", "Msg"
    )
    assert "content" in discord_payload
    tg_payload = notifier._build_payload(
        "https://api.telegram.org/bot123/sendMessage", "-100999", "kill_switch", "Titolo", "Msg"
    )
    assert tg_payload["chat_id"] == "-100999" and "text" in tg_payload

    res = notifier.send("test", "Local Test", "No URL configured", blocking=True, force=True)
    assert res["status"] == "recorded_local"
    assert len(notifier.get_history()) == 1


def test_dashboard_api_meta_portfolio_experiments_paper_and_alerts(tmp_path: Path) -> None:
    cfg = ArenaConfig.model_validate(
        {
            "seed": 55,
            "data": {"mode": "synthetic_only", "offline_fallback": True},
            "ecology": {"total_population": 12, "initial_per_breed": 2},
            "server": {"device": "cpu", "checkpoint_dir": str(tmp_path / "ckpts")},
        }
    )
    exp_dir = tmp_path / "exports"
    reg = BreedRegistry(cfg.breeds)
    for idx, br in enumerate((BreedType.LINEAR_LOGISTIC, BreedType.RULE_SPECIALIST)):
        ag = reg.random_agent(br, f"fin_bot_{idx}", seed=300 + idx)
        export_finalist_bundle(
            agent=ag,
            validation_report={
                "passed": True,
                "dsr": 0.92 + 0.03 * idx,
                "stage2": {"bootstrap_p95_dd": 0.14},
            },
            config=cfg,
            output_dir=exp_dir,
        )

    app = create_app(
        config=cfg,
        offline=True,
        export_dir=exp_dir,
        checkpoint_dir=tmp_path / "ckpts",
        experiments_db=tmp_path / "exp.db",
        auto_step=False,
    )
    with TestClient(app) as client:
        # 1. Meta-Portfolio build & fetch
        r_build = client.post("/api/finalists/meta-portfolio", json={"weighting": "risk_parity"})
        assert r_build.status_code == 200
        assert r_build.json()["meta_portfolio"]["member_count"] == 2
        assert client.get("/api/finalists/meta-portfolio").json()["exists"] is True

        # 2. Experiment tracker snapshot & compare
        r_e1 = client.post("/api/experiments/snapshot", json={"name": "snap_1", "notes": "first"})
        r_e2 = client.post("/api/experiments/snapshot", json={"name": "snap_2", "notes": "second"})
        assert r_e1.status_code == 200 and r_e2.status_code == 200
        id1 = r_e1.json()["experiment"]["run_id"]
        id2 = r_e2.json()["experiment"]["run_id"]
        assert len(client.get("/api/experiments").json()) == 2
        r_cmp = client.post("/api/experiments/compare", json={"run_ids": [id1, id2]})
        assert r_cmp.status_code == 200 and len(r_cmp.json()["runs"]) == 2

        # 3. Live Paper Trading on Meta-Portfolio (offline dry_run)
        r_start = client.post(
            "/api/paper/start",
            json={
                "bundle_name": "_meta_portfolio",
                "mode": "dry_run",
                "offline": True,
                "poll_interval_sec": 0.1,
                "max_drawdown_pct": 0.25,
                "max_daily_loss_pct": 0.15,
            },
        )
        assert r_start.status_code == 200
        assert r_start.json()["status"] == "running"
        time.sleep(0.35)
        st = client.get("/api/paper/status").json()
        assert st["bars_processed"] >= 1
        r_stop = client.post("/api/paper/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["status"] in ("stopped", "killed")

        # 4. Alerts config & local test
        assert client.post("/api/alerts/config", json={"enabled": True}).status_code == 200
        r_test = client.post("/api/alerts/test")
        assert r_test.status_code == 200
        assert len(client.get("/api/alerts/status").json()["history"]) >= 1


def test_real_historical_preset_and_download_history_resumable(tmp_path: Path) -> None:
    from scripts.download_history import download_symbol_history

    from evotrade.core.config import load_config
    from evotrade.data.feed_manager import MarketDataFeed

    cfg = load_config("configs/real_historical.yaml")
    assert cfg.data.mode == "historical_only"
    assert cfg.data.exhaustion_policy == "stop"
    assert cfg.data.curriculum_symbols == ["BTC/USDT", "ETH/USDT", "SOL/USDT"]

    feed = MarketDataFeed.from_config(cfg, seed=42)
    s0 = feed.next_step()
    assert s0.source_mode == "historical"
    assert s0.regime_tag is not None

    # Mock CCXT exchange for incremental chunked download + cache resume
    now_ms = 1_736_917_200_000 + 2 * 86_400_000

    class _FakeExchange:
        def __init__(self) -> None:
            self.calls = 0

        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1m",
            since: int = 0,
            limit: int = 1000,
        ) -> list[list[float]]:
            _ = (symbol, timeframe)
            self.calls += 1
            rows: list[list[float]] = []
            for k in range(min(limit, 720)):
                ts = since + k * 60_000
                if ts + 60_000 > now_ms:
                    break
                px = 100.0 + 0.01 * k
                rows.append([float(ts), px, px + 0.2, px - 0.2, px + 0.05, 25.0])
            return rows

        def fetch_funding_rate_history(
            self,
            symbol: str,
            since: int = 0,
            limit: int = 1000,
        ) -> list[dict[str, float]]:
            _ = (symbol, limit)
            boundary = ((since // 28_800_000) + 1) * 28_800_000
            return [{"timestamp": float(boundary), "fundingRate": 0.00015}]

    fake_ex = _FakeExchange()
    res1 = download_symbol_history(
        symbol="BTC/USDT",
        days=2,
        chunk_days=1,
        cache_dir=tmp_path,
        now_ms=now_ms,
        exchange_client=fake_ex,
        quiet=True,
    )
    assert res1["total_bars"] > 1000
    assert res1["funding_points_applied"] >= 1
    assert Path(res1["cache_path"]).is_file()
    calls_after_first = fake_ex.calls

    # Second run with same range skips already-cached chunks cleanly
    res2 = download_symbol_history(
        symbol="BTC/USDT",
        days=2,
        chunk_days=1,
        cache_dir=tmp_path,
        now_ms=now_ms,
        exchange_client=fake_ex,
        quiet=True,
    )
    assert res2["fetched_bars"] == 0
    assert fake_ex.calls == calls_after_first
