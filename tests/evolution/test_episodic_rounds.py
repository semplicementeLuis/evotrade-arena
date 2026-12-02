"""Tests for Infinite Episodic Rounds, universal timeframe resampling, and Rounds API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from evotrade.core.config import ArenaConfig
from evotrade.core.types import BreedType, Candle1m, MarketStepView, RegimeTag
from evotrade.dashboard.app import create_app
from evotrade.data.timeframe_utils import (
    estimate_round_duration,
    parse_timeframe_ms,
    resample_ohlcv_df,
    resolve_native_ccxt_timeframe,
)
from evotrade.ecology.rounds import EpisodicRoundEngine, HistoricalWindowSampler
from evotrade.ecology.runner import ArenaRunner
from evotrade.features.indicators import CausalIndicatorEngine
from evotrade.sim.timeframe import TimeframeAligner


def _make_1m_df(n_bars: int = 360, start_ms: int = 1_700_002_800_000) -> pd.DataFrame:
    rows = []
    price = 30_000.0
    for i in range(n_bars):
        ts = start_ms + i * 60_000
        open_p = price
        close_p = price * (1.0 + (0.0005 if (i % 3 != 0) else -0.0003))
        high_p = max(open_p, close_p) * 1.0008
        low_p = min(open_p, close_p) * 0.9992
        funding = 0.0001 if (i % 60 == 0) else 0.0
        rows.append(
            {
                "ts_ms": ts,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": 10.0 + (i % 5),
                "spread_bps": 2.0,
                "funding_rate": funding,
            }
        )
        price = close_p
    return pd.DataFrame(rows)


def test_timeframe_parser_and_native_resolution() -> None:
    assert parse_timeframe_ms("1m") == 60_000
    assert parse_timeframe_ms("5m") == 300_000
    assert parse_timeframe_ms("10m") == 600_000
    assert parse_timeframe_ms("15m") == 900_000
    assert parse_timeframe_ms("1h") == 3_600_000
    assert parse_timeframe_ms("5h") == 18_000_000
    assert parse_timeframe_ms("1d") == 86_400_000
    assert parse_timeframe_ms("3h") == 10_800_000

    assert resolve_native_ccxt_timeframe("15m") == ("15m", 1)
    assert resolve_native_ccxt_timeframe("10m") == ("5m", 2)
    assert resolve_native_ccxt_timeframe("5h") == ("1h", 5)

    with pytest.raises(ValueError):
        parse_timeframe_ms("invalid_tf")


def test_causal_ohlcv_resampling_preserves_extremes_and_funding() -> None:
    df_1m = _make_1m_df(n_bars=120)
    df_10m = resample_ohlcv_df(df_1m, "10m")
    assert len(df_10m) == 12

    first_10 = df_1m.iloc[:10]
    row0 = df_10m.iloc[0]
    assert row0["open"] == pytest.approx(first_10.iloc[0]["open"])
    assert row0["close"] == pytest.approx(first_10.iloc[-1]["close"])
    assert row0["high"] == pytest.approx(first_10["high"].max())
    assert row0["low"] == pytest.approx(first_10["low"].min())
    assert row0["volume"] == pytest.approx(first_10["volume"].sum())
    assert row0["funding_rate"] == pytest.approx(first_10["funding_rate"].sum())

    # 1h bars should sum funding accurately across the 60 underlying 1m bars
    df_1h = resample_ohlcv_df(df_1m, "1h")
    assert len(df_1h) == 2
    assert df_1h["funding_rate"].sum() == pytest.approx(df_1m["funding_rate"].sum())


def test_duration_estimator_warnings() -> None:
    long_est = estimate_round_duration(period_days=90.0, timeframe="1m", turbo=True)
    assert long_est["bars_per_round"] == 129_600
    assert len(long_est["warnings"]) >= 1

    short_est = estimate_round_duration(period_days=3.0, timeframe="1d", turbo=True)
    assert short_est["bars_per_round"] == 10 or short_est["bars_per_round"] < 80
    assert len(short_est["warnings"]) >= 1

    good_est = estimate_round_duration(period_days=30.0, timeframe="15m", turbo=True)
    assert good_est["bars_per_round"] == 2880
    assert good_est["warnings"] == []


def test_aligner_and_indicators_scale_to_higher_timeframes() -> None:
    interval_ms = 3_600_000  # 1h base bars
    aligner = TimeframeAligner(base_interval_ms=interval_ms)
    engine = CausalIndicatorEngine()
    base_ts = 1_700_000_000_000 - (1_700_000_000_000 % (interval_ms * 5))

    closed_5x = 0
    for i in range(40):
        bar = Candle1m(
            ts_ms=base_ts + i * interval_ms,
            open=100.0 + i * 0.5,
            high=101.0 + i * 0.5,
            low=99.5 + i * 0.5,
            close=100.4 + i * 0.5,
            volume=50.0,
            spread_bps=2.0,
            funding_rate=0.0,
            interval_ms=interval_ms,
        )
        assert bar.close_ts_ms == bar.ts_ms + interval_ms
        last_5x, partial_5x = aligner.push(bar)
        if partial_5x.is_5m_close:
            closed_5x += 1
        step_view = MarketStepView(
            step_idx=i,
            symbol="BTC/USDT",
            candle_1m=bar,
            last_closed_5m=last_5x,
            partial_5m=partial_5x,
            is_funding_step=False,
            source_mode="historical",
            regime_tag=RegimeTag.BULL_TREND,
        )
        vec = engine.update(step_view)
        assert vec.shape[0] > 0
        assert all(float(v) == float(v) for v in vec)  # finite / no NaN

    assert closed_5x == 8


def test_episodic_round_engine_infinite_multi_round_lifecycle(tmp_path: Path) -> None:
    cfg = ArenaConfig.model_validate(
        {
            "seed": 42,
            "data": {"mode": "historical_only", "offline_fallback": True},
            "ecology": {
                "total_population": 24,
                "initial_per_breed": 4,
                "breed_floor_pct": 0.10,
            },
            "rounds": {
                "enabled": True,
                "timeframe": "15m",
                "period_days": 1.0,
                "symbols": ["BTC/USDT"],
                "holdout_oos_days": 0.25,
                "warmup_bars": 20,
                "turbo_round": True,
                "infinite_rounds": True,
                "auto_checkpoint_every_rounds": 0,
            },
            "server": {"checkpoint_dir": str(tmp_path / "ckpts")},
        }
    )
    runner = ArenaRunner(config=cfg, seed=42)
    engine = EpisodicRoundEngine(runner, cfg.rounds)

    assert engine.round_number == 1
    assert engine.current_window is not None
    assert len(engine.current_window.round_bars) >= 10
    # Verify all bots started cleanly at 100 USDT
    for b in runner.population.bots:
        assert b.account.equity == pytest.approx(cfg.sim.initial_capital)

    # Complete 3 consecutive rounds in infinite loop mode
    for expected_done in range(1, 4):
        status = engine.complete_current_round_turbo()
        assert len(status["history"]) == expected_done
        assert status["round_number"] == expected_done + 1
        assert len(runner.population.bots) == 24
        # Breed floor preserved after every round's reproduction
        counts = runner.population.breed_counts()
        min_floor = max(1, int(24 * 0.10))
        for br in BreedType:
            assert counts[br] >= min_floor

    # Career tracking populated across rounds
    careers = engine.get_top_careers(limit=10)
    assert len(careers) > 0
    assert careers[0]["rounds_played"] >= 1


def test_window_sampler_adapts_to_real_available_days() -> None:
    cfg = ArenaConfig.model_validate(
        {
            "seed": 7,
            "data": {"mode": "historical_only", "offline_fallback": True},
            "rounds": {
                "enabled": True,
                "timeframe": "15m",
                "period_days": 90.0,  # deliberately longer than offline fixture
                "symbols": ["BTC/USDT"],
                "holdout_oos_days": 1.0,
                "warmup_bars": 20,
            },
        }
    )
    sampler = HistoricalWindowSampler(config=cfg, rounds_cfg=cfg.rounds, seed=7)
    win = sampler.sample_window(1)
    assert win.effective_days < 90.0
    assert len(win.round_bars) >= 10
    assert "BTC/USDT" in sampler.availability


def test_profitable_bots_protected_from_cryobank_displacement() -> None:
    cfg = ArenaConfig.model_validate(
        {
            "seed": 11,
            "data": {"mode": "synthetic_only", "offline_fallback": True},
            "ecology": {
                "total_population": 12,
                "initial_per_breed": 2,
                "breed_floor_pct": 0.10,
            },
        }
    )
    runner = ArenaRunner(config=cfg, seed=11)
    # Give every bot a profit above initial_capital (100 USDT)
    for idx, b in enumerate(runner.population.bots):
        runner.sim.equity[idx] = 125.0
        runner.sim.wallet_balance[idx] = 125.0
        b.account.equity = 125.0
        b.account.wallet_balance = 125.0

    # Seed Cryobank with an entry for HIGH_VOL_CRASH and trigger regime transition
    donor = runner.population.bots[0]
    runner.cryobank.archive(
        regime=RegimeTag.HIGH_VOL_CRASH,
        breed=donor.breed,
        genome=donor.agent.export_genome(),
        fitness=2.0,
        bot_id="cryo_donor",
        generation=2,
        step_idx=0,
    )
    stats = runner.population.process_deaths_and_respawns(
        sim=runner.sim,
        cryobank=runner.cryobank,
        regime_tag=RegimeTag.HIGH_VOL_CRASH,
        prev_regime=RegimeTag.BULL_TREND,
        step_idx=100,
        ts_ms=1_700_000_000_000,
    )
    # Profitable bots must NOT be displaced mid-run
    assert stats["displacements"] == 0


def test_rounds_fastapi_endpoints(tmp_path: Path) -> None:
    cfg = ArenaConfig.model_validate(
        {
            "seed": 99,
            "data": {"mode": "historical_only", "offline_fallback": True},
            "ecology": {
                "total_population": 18,
                "initial_per_breed": 3,
                "breed_floor_pct": 0.10,
            },
            "rounds": {
                "enabled": False,
                "timeframe": "15m",
                "period_days": 1.0,
                "symbols": ["BTC/USDT"],
                "holdout_oos_days": 0.25,
                "warmup_bars": 20,
            },
            "server": {"checkpoint_dir": str(tmp_path / "ckpts")},
        }
    )
    app = create_app(
        config=cfg,
        offline=True,
        auto_step=False,
        export_dir=tmp_path / "exports",
        checkpoint_dir=tmp_path / "ckpts",
        experiments_db=tmp_path / "exp.db",
    )
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["rounds_enabled"] is False

        r_est = client.get("/api/rounds/estimate?period_days=30&timeframe=15m&turbo=true")
        assert r_est.status_code == 200
        assert r_est.json()["bars_per_round"] == 2880

        # Enable rounds live with 10m timeframe (resampled from 1m fixture)
        r_cfg = client.post(
            "/api/rounds/configure",
            json={
                "enabled": True,
                "timeframe": "10m",
                "period_days": 1.0,
                "symbols": ["BTC/USDT"],
                "turbo_round": True,
                "infinite_rounds": True,
                "restart_now": True,
            },
        )
        assert r_cfg.status_code == 200
        cfg_data = r_cfg.json()
        assert cfg_data["enabled"] is True
        assert cfg_data["timeframe"] == "10m"
        assert cfg_data["round_number"] == 1

        # Complete Round #1 in Turbo -> advances automatically to Round #2
        r_turbo = client.post("/api/rounds/complete-turbo")
        assert r_turbo.status_code == 200
        turbo_data = r_turbo.json()
        assert turbo_data["round_number"] == 2
        assert len(turbo_data["history"]) == 1

        r_status = client.get("/api/rounds/status")
        assert r_status.status_code == 200
        assert r_status.json()["round_number"] == 2


def test_download_history_clamps_to_earliest_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "download_history.py"
    spec = importlib.util.spec_from_file_location("download_history_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    earliest_ms = 1_700_002_800_000
    called_ranges: list[tuple[int, int]] = []

    class FakeLoader:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def fetch_earliest_timestamp(self, symbol: str, timeframe: str = "15m") -> int | None:
            return earliest_ms

        def fetch_ohlcv_range(
            self,
            symbol: str,
            start_ms: int,
            end_ms: int,
            timeframe: str = "1m",
            **_kwargs: Any,
        ) -> pd.DataFrame:
            called_ranges.append((start_ms, end_ms))
            # Return 15m-spaced bars matching timeframe
            df = _make_1m_df(n_bars=15, start_ms=start_ms)
            df["ts_ms"] = [start_ms + i * 900_000 for i in range(15)]
            return df

        def fetch_funding_rates(
            self, symbol: str, start_ms: int, end_ms: int, **_kwargs: Any
        ) -> dict[int, float]:
            return {}

    monkeypatch.setattr(mod, "CCXTHistoricalLoader", FakeLoader)
    # Request 5000 days (~13 years), which goes far before earliest_ms -> must clamp to earliest_ms!
    summary: dict[str, Any] = mod.download_symbol_history(
        symbol="SOL/USDT",
        days=5000,
        timeframe="15m",
        exchange_id="binanceusdm",
        cache_dir=tmp_path,
        chunk_days=30,
        now_ms=earliest_ms + 40 * 86_400_000,
        quiet=True,
    )
    assert summary["total_bars"] > 0
    assert called_ranges
    assert called_ranges[0][0] >= earliest_ms
