"""Tests for high-priority features: regime detector, multi-asset, checkpoints, bot inspector."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evotrade.breeds.explain import explain_genome
from evotrade.breeds.registry import BreedRegistry
from evotrade.core.config import ArenaConfig, load_config
from evotrade.core.types import BreedType, Candle1m, RegimeTag
from evotrade.dashboard.app import create_app
from evotrade.data.feed_manager import MarketDataFeed
from evotrade.data.regime_detector import CausalOnlineRegimeDetector
from evotrade.ecology.checkpoint import list_checkpoints
from evotrade.ecology.runner import ArenaRunner


def _make_candle(
    ts_ms: int,
    close: float,
    high: float | None = None,
    low: float | None = None,
) -> Candle1m:
    hi = close * 1.001 if high is None else high
    lo = close * 0.999 if low is None else low
    return Candle1m(
        ts_ms=ts_ms,
        open=close,
        high=max(hi, close),
        low=min(lo, close),
        close=close,
        volume=25.0,
    )


def test_causal_online_regime_detector_classifies_trends_and_crash() -> None:
    det = CausalOnlineRegimeDetector(min_persistence=4)
    ts = 1_700_000_000_000
    price = 100.0

    # Sustained bull trend
    bull_seen = False
    for _ in range(60):
        price *= 1.0025
        reg = det.update(_make_candle(ts, price))
        ts += 60_000
        if reg == RegimeTag.BULL_TREND:
            bull_seen = True
    assert bull_seen

    # Sharp crash with elevated volatility
    crash_seen = False
    for _ in range(8):
        price *= 0.985
        reg = det.update(_make_candle(ts, price, high=price * 1.02, low=price * 0.98))
        ts += 60_000
        if reg == RegimeTag.HIGH_VOL_CRASH:
            crash_seen = True
    assert crash_seen

    # Sustained bear trend (steady moderate decline)
    det_bear = CausalOnlineRegimeDetector(min_persistence=4)
    p2 = 100.0
    bear_seen = False
    for _ in range(70):
        p2 *= 0.9975
        reg = det_bear.update(_make_candle(ts, p2))
        ts += 60_000
        if reg == RegimeTag.BEAR_TREND:
            bear_seen = True
    assert bear_seen

    # Checkpoint state round-trip
    saved = det.get_state()
    det_copy = CausalOnlineRegimeDetector(min_persistence=4)
    det_copy.set_state(saved)
    for _ in range(15):
        price *= 1.001
        c = _make_candle(ts, price)
        ts += 60_000
        assert det.update(c) == det_copy.update(c)


def test_multi_asset_curriculum_rotates_symbols_and_runner_switches_cleanly() -> None:
    cfg = load_config("configs/multi_asset.yaml")
    assert cfg.data.curriculum_symbols == ["BTC/USDT", "ETH/USDT", "SOL/USDT"]

    small_cfg = load_config(
        "configs/multi_asset.yaml",
        overrides={
            "ecology.total_population": 12,
            "ecology.initial_per_breed": 2,
            "data.symbol_rotation_candles": 60,
            "data.offline_fallback": True,
            "server.auto_checkpoint_steps": 0,
        },
    )
    feed = MarketDataFeed.from_config(small_cfg, seed=42)
    assert feed.curriculum_symbols == ("BTC/USDT", "ETH/USDT", "SOL/USDT")

    runner = ArenaRunner(config=small_cfg, seed=42, device="cpu", feed=feed)
    seen_symbols: list[str] = []
    prev_ts = -1
    seen_regimes: set[str] = set()

    for _ in range(135):
        tel = runner.step()
        ts = int(tel["ts_ms"])
        assert ts > prev_ts, "Timestamps must remain strictly monotonic across asset switches"
        prev_ts = ts
        sym = str(tel["symbol"])
        if not seen_symbols or seen_symbols[-1] != sym:
            seen_symbols.append(sym)
        seen_regimes.add(str(tel["regime"]))

    assert seen_symbols[:3] == ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    assert runner._asset_switches_total >= 2
    assert len(seen_regimes) >= 1
    # Verify no fake crash liquidated the population across BTC ($90k) -> ETH ($3k) -> SOL ($150)
    alive_equities = [b.account.equity for b in runner.population.bots]
    assert sum(eq > 50.0 for eq in alive_equities) == len(alive_equities)


def test_arena_checkpoint_save_resume_and_schema_guard(tmp_path: Path) -> None:
    cfg = ArenaConfig.model_validate(
        {
            "seed": 77,
            "data": {"mode": "synthetic_only", "offline_fallback": True},
            "ecology": {"total_population": 12, "initial_per_breed": 2},
            "server": {"device": "cpu", "checkpoint_dir": str(tmp_path)},
        }
    )
    runner = ArenaRunner(config=cfg, seed=77, device="cpu")
    runner.run_steps(30)
    runner.cryobank.archive(
        regime=RegimeTag.BULL_TREND,
        breed=runner.population.bots[0].breed,
        genome=runner.population.bots[0].agent.export_genome(),
        fitness=1.2345,
        bot_id=runner.population.bots[0].bot_id,
        generation=3,
        step_idx=30,
        closed_trades=30,
    )

    ckpt_file = tmp_path / "snap_30.json.gz"
    meta = runner.save_checkpoint(ckpt_file, name="snap_30")
    assert ckpt_file.is_file()
    assert meta["steps_executed"] == 30
    assert meta["cryobank_archived"] >= 1

    listed = list_checkpoints(tmp_path)
    assert len(listed) == 1
    assert listed[0]["filename"] == "snap_30.json.gz"
    assert listed[0]["schema_compatible"] is True

    # Restore into a brand-new runner
    runner2 = ArenaRunner(config=cfg, seed=999, device="cpu")
    assert runner2._steps_executed == 0
    restored = runner2.load_checkpoint(ckpt_file)
    assert restored["steps_executed"] == 30
    assert runner2._steps_executed == 30
    assert runner2.cryobank.total_archived() == runner.cryobank.total_archived()
    assert [b.bot_id for b in runner2.population.bots] == [b.bot_id for b in runner.population.bots]
    assert [b.genome_hash for b in runner2.population.bots] == [
        b.genome_hash for b in runner.population.bots
    ]

    # Resumed runner continues stepping cleanly
    tel_next = runner2.step()
    assert tel_next["steps_executed"] == 31

    # Tampered schema hash must be rejected
    with gzip.open(ckpt_file, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    raw["feature_schema_hash"] = "0000000000000000deadbeef"
    bad_ckpt = tmp_path / "bad_schema.json.gz"
    with gzip.open(bad_ckpt, "wt", encoding="utf-8") as fh:
        json.dump(raw, fh)
    with pytest.raises(ValueError, match="Feature schema hash mismatch"):
        runner2.load_checkpoint(bad_ckpt)


def test_genome_explainability_all_six_breeds() -> None:
    registry = BreedRegistry()
    for idx, breed in enumerate(BreedType):
        agent = registry.random_agent(breed=breed, bot_id=f"test_{breed.value}", seed=100 + idx)
        expl = explain_genome(breed, agent.export_genome())
        assert expl["breed"] == breed.value
        assert isinstance(expl["summary"], str) and len(expl["summary"]) > 10
        assert isinstance(expl["timing"], dict)
        assert expl["timing"]["max_hold_candles"] >= expl["timing"]["min_hold_candles"]
        assert isinstance(expl["expressions"], list) and len(expl["expressions"]) >= 1
        assert isinstance(expl["top_features"], list)


def test_dashboard_api_bot_inspector_and_checkpoints(tmp_path: Path) -> None:
    cfg = ArenaConfig.model_validate(
        {
            "seed": 123,
            "data": {"mode": "synthetic_only", "offline_fallback": True},
            "ecology": {"total_population": 12, "initial_per_breed": 2},
            "server": {"device": "cpu", "checkpoint_dir": str(tmp_path)},
        }
    )
    app = create_app(
        config=cfg,
        offline=True,
        export_dir=tmp_path / "exports",
        checkpoint_dir=tmp_path / "checkpoints",
        auto_step=False,
    )
    with TestClient(app) as client:
        controller = app.state.controller
        for _ in range(15):
            controller.step_once()

        state = client.get("/api/state").json()
        first_bot_id = state["bots"][0]["bot_id"]

        # Bot Inspector endpoint
        r_bot = client.get(f"/api/bots/{first_bot_id}")
        assert r_bot.status_code == 200
        detail = r_bot.json()
        assert detail["bot_id"] == first_bot_id
        assert "fitness_breakdown" in detail
        assert "trade_stats" in detail
        assert "explanation" in detail
        assert isinstance(detail["equity_history"], list)
        assert isinstance(detail["recent_trades"], list)

        assert client.get("/api/bots/nonexistent_bot_999").status_code == 404

        # Checkpoints save / list / load
        r_save = client.post("/api/checkpoints/save", json={"name": "api_test_snap"})
        assert r_save.status_code == 200
        saved_meta = r_save.json()["checkpoint"]
        assert saved_meta["steps_executed"] == 15

        r_list = client.get("/api/checkpoints")
        assert r_list.status_code == 200
        ckpts = r_list.json()
        assert len(ckpts) == 1
        assert ckpts[0]["filename"] == saved_meta["filename"]

        # Advance a few steps, then restore back to step 15
        for _ in range(5):
            controller.step_once()
        assert client.get("/api/health").json()["steps_executed"] == 20

        r_load = client.post("/api/checkpoints/load", json={"filename": saved_meta["filename"]})
        assert r_load.status_code == 200
        assert client.get("/api/health").json()["steps_executed"] == 15

        # Path traversal attempt must fail with 400
        r_bad = client.post("/api/checkpoints/load", json={"filename": "../escape.json.gz"})
        assert r_bad.status_code == 400
