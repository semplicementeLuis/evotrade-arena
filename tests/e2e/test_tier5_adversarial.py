"""Tier 5 E2E Tests: White-Box Adversarial Coverage Hardening (T5-01 .. T5-18).

All ``evotrade.*`` and heavy numerical/web imports are strictly lazy inside test bodies.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from . import helpers


def test_t5_paper_trader_close_to_flat_and_side_flip_mirroring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T5-01: PaperTrader mirrors ->FLAT closes (reduceOnly) & LONG<->SHORT flips at 3x."""
    created = helpers.install_offline_ccxt_mocks(monkeypatch)
    types_mod = helpers.require_module("evotrade.core.types")
    pt_mod = helpers.require_module("evotrade.export.paper_trader")
    cfg_mod = helpers.require_module("evotrade.core.config")

    side_cls = types_mod.PositionSide
    order_cls = types_mod.OrderType
    dec_cls = types_mod.AgentDecision
    timing_cls = types_mod.TimingGenes
    breed_cls = types_mod.BreedType

    scripted_dirs = [
        side_cls.LONG,
        side_cls.FLAT,
        side_cls.LONG,
        side_cls.SHORT,
        side_cls.FLAT,
    ]

    class _ScriptedAgent:
        bot_id = "t5_scripted_flip"
        breed = breed_cls.LINEAR_LOGISTIC
        timing_genes = timing_cls(cooldown_candles=0, min_hold_candles=1, max_hold_candles=20)
        required_window = 16

        def __init__(self) -> None:
            self._idx = 0

        def decide(self, market_window: Any, agent_state: Any, constraints: Any) -> Any:
            _ = (market_window, agent_state, constraints)
            d = scripted_dirs[min(self._idx, len(scripted_dirs) - 1)]
            self._idx += 1
            return dec_cls(
                direction=d,
                size_pct=1.0 if d != side_cls.FLAT else 0.0,
                order_type=order_cls.MARKET,
                sl_atr_mult=6.0,
                tp_atr_mult=10.0,
            )

        def export_genome(self) -> dict[str, Any]:
            return {"breed": self.breed.value}

        @classmethod
        def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int = 0) -> Any:
            _ = (bot_id, genome, seed)
            return cls()

    bars = [
        [helpers.DEFAULT_START_TS_MS + i * 60_000, 2000.0, 2002.0, 1998.0, 2000.0, 50.0]
        for i in range(6)
    ]
    cfg = cfg_mod.ArenaConfig()
    trader = pt_mod.PaperTrader(
        agent=_ScriptedAgent(),
        mode="binance_testnet",
        symbol="ETH/USDT",
        initial_capital=100.0,
        api_key="k",
        api_secret="s",
        config=cfg,
    )
    summary = trader.run(steps=5, ohlcv_bars=bars)

    ex = created["binanceusdm"]
    orders = ex.orders_placed
    # Expected chronological sequence:
    # 0: open LONG (~0.148 at 3x)
    # 1: -> FLAT: close LONG (sell reduceOnly=True)
    # 2: open LONG (~0.148)
    # 3: LONG -> SHORT flip: close LONG (sell reduceOnly=True) + open SHORT (~0.148)
    # 4: -> FLAT: close SHORT (buy reduceOnly=True)
    assert len(orders) == 6
    assert summary.orders_submitted == 6
    assert [o["side"] for o in orders] == ["buy", "sell", "buy", "sell", "sell", "buy"]
    assert orders[0]["params"] == {}
    assert orders[1]["params"].get("reduceOnly") is True
    assert orders[2]["params"] == {}
    assert orders[3]["params"].get("reduceOnly") is True
    assert orders[4]["params"] == {}
    assert orders[5]["params"].get("reduceOnly") is True
    # All quantities must reflect 3x leverage (~0.148 ETH), not 1x (~0.05 ETH)
    assert all(0.10 <= float(o["amount"]) <= 0.16 for o in orders)
    assert math.isclose(orders[1]["amount"], orders[0]["amount"], rel_tol=1e-9)
    assert math.isclose(orders[3]["amount"], orders[2]["amount"], rel_tol=1e-9)
    assert math.isclose(orders[5]["amount"], orders[4]["amount"], rel_tol=1e-9)

    net_pos = sum(
        float(o["amount"]) if o["side"] == "buy" else -float(o["amount"]) for o in orders
    )
    assert math.isclose(net_pos, 0.0, abs_tol=1e-9)
    assert trader.engine.state.position_side == side_cls.FLAT
    assert trader.engine.state.position_qty == 0.0


def test_t5_paper_trader_timing_genes_sl_tp_max_hold_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T5-02: PaperTrader syncs intra-bar SL/TP, cooldown silence, & max_hold closes."""
    created = helpers.install_offline_ccxt_mocks(monkeypatch)
    types_mod = helpers.require_module("evotrade.core.types")
    pt_mod = helpers.require_module("evotrade.export.paper_trader")
    cfg_mod = helpers.require_module("evotrade.core.config")

    side_cls = types_mod.PositionSide
    order_cls = types_mod.OrderType
    dec_cls = types_mod.AgentDecision
    timing_cls = types_mod.TimingGenes
    breed_cls = types_mod.BreedType

    class _AlwaysLongAgent:
        bot_id = "t5_timing_sync"
        breed = breed_cls.RULE_SPECIALIST
        timing_genes = timing_cls(cooldown_candles=2, min_hold_candles=1, max_hold_candles=3)
        required_window = 16

        def decide(self, market_window: Any, agent_state: Any, constraints: Any) -> Any:
            _ = (market_window, agent_state, constraints)
            return dec_cls(
                direction=side_cls.LONG,
                size_pct=1.0,
                order_type=order_cls.MARKET,
                sl_atr_mult=1.0,
                tp_atr_mult=3.0,
            )

        def export_genome(self) -> dict[str, Any]:
            return {"breed": self.breed.value}

        @classmethod
        def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int = 0) -> Any:
            _ = (bot_id, genome, seed)
            return cls()

    ts0 = helpers.DEFAULT_START_TS_MS
    bars = [
        [ts0 + 0 * 60_000, 2000.0, 2010.0, 1990.0, 2000.0, 50.0],  # seed ATR=20
        [ts0 + 1 * 60_000, 2000.0, 2002.0, 1998.0, 2000.0, 50.0],  # step 1: open LONG, sl~1980
        [ts0 + 2 * 60_000, 2000.0, 2001.0, 1950.0, 1960.0, 50.0],  # step 2: SL hit -> cd=2
        [ts0 + 3 * 60_000, 1960.0, 1962.0, 1958.0, 1960.0, 50.0],  # step 3: cooldown blocked
        [ts0 + 4 * 60_000, 1960.0, 1962.0, 1958.0, 1960.0, 50.0],  # step 4: cooldown blocked
        [ts0 + 5 * 60_000, 1960.0, 1962.0, 1958.0, 1960.0, 50.0],  # step 5: re-open LONG (hold=1)
        [ts0 + 6 * 60_000, 1960.0, 1962.0, 1958.0, 1960.0, 50.0],  # step 6: hold=2
        [ts0 + 7 * 60_000, 1960.0, 1962.0, 1958.0, 1960.0, 50.0],  # step 7: hold=3
        [ts0 + 8 * 60_000, 1960.0, 1962.0, 1958.0, 1960.0, 50.0],  # step 8: max_hold=3 close
    ]
    cfg = cfg_mod.ArenaConfig()
    trader = pt_mod.PaperTrader(
        agent=_AlwaysLongAgent(),
        mode="binance_testnet",
        symbol="ETH/USDT",
        initial_capital=100.0,
        api_key="k",
        api_secret="s",
        config=cfg,
    )
    summary = trader.run(steps=8, ohlcv_bars=bars)

    orders = created["binanceusdm"].orders_placed
    # Expected orders:
    # 0: open LONG (step 1)
    # 1: SL close sell reduceOnly (step 2) -- NO phantom orders on steps 3-4!
    # 2: re-open LONG (step 5)
    # 3: max_hold forced close sell reduceOnly (step 8)
    assert len(orders) == 4
    assert summary.orders_submitted == 4
    assert [o["side"] for o in orders] == ["buy", "sell", "buy", "sell"]
    assert orders[0]["params"] == {}
    assert orders[1]["params"].get("reduceOnly") is True
    assert orders[2]["params"] == {}
    assert orders[3]["params"].get("reduceOnly") is True
    net_pos = sum(
        float(o["amount"]) if o["side"] == "buy" else -float(o["amount"]) for o in orders
    )
    assert math.isclose(net_pos, 0.0, abs_tol=1e-9)
    assert trader.engine.state.position_side == side_cls.FLAT

    # Also verify intra-bar TP exit emits reduceOnly=True closing order
    tp_bars = [
        [ts0 + 0 * 60_000, 2000.0, 2010.0, 1990.0, 2000.0, 50.0],
        [ts0 + 1 * 60_000, 2000.0, 2002.0, 1998.0, 2000.0, 50.0],  # open LONG, tp~2060
        [ts0 + 2 * 60_000, 2000.0, 2120.0, 1999.0, 2110.0, 50.0],  # TP hit intra-bar
    ]
    trader_tp = pt_mod.PaperTrader(
        agent=_AlwaysLongAgent(),
        mode="bybit_testnet",
        symbol="ETH/USDT",
        initial_capital=100.0,
        api_key="k",
        api_secret="s",
        config=cfg,
    )
    trader_tp.run(steps=2, ohlcv_bars=tp_bars)
    tp_orders = created["bybit"].orders_placed
    assert len(tp_orders) == 2
    assert tp_orders[0]["side"] == "buy" and tp_orders[0]["params"] == {}
    assert tp_orders[1]["side"] == "sell" and tp_orders[1]["params"].get("reduceOnly") is True
    assert math.isclose(tp_orders[0]["amount"], tp_orders[1]["amount"], rel_tol=1e-9)

    # Also verify post-only crossing rejection & non-filling passive limit emit ZERO orders
    class _PostOnlyCrossAgent(_AlwaysLongAgent):
        bot_id = "t5_post_only_cross"

        def decide(self, market_window: Any, agent_state: Any, constraints: Any) -> Any:
            _ = (market_window, agent_state, constraints)
            return dec_cls(
                direction=side_cls.LONG,
                size_pct=1.0,
                order_type=order_cls.LIMIT,
                limit_offset_atr=0.0,
                post_only=True,
                sl_atr_mult=2.0,
                tp_atr_mult=3.0,
            )

    po_cross_bars = [
        [ts0 + 0 * 60_000, 2000.0, 2010.0, 1990.0, 2000.0, 50.0],
        [ts0 + 1 * 60_000, 1995.0, 1996.0, 1994.0, 1995.0, 50.0],  # limit=2000 >= ask_open
        [ts0 + 2 * 60_000, 1990.0, 1991.0, 1989.0, 1990.0, 50.0],  # limit=1995 >= ask_open
    ]
    trader_po = pt_mod.PaperTrader(
        agent=_PostOnlyCrossAgent(),
        mode="binance_demo",
        symbol="ETH/USDT",
        initial_capital=100.0,
        api_key="k",
        api_secret="s",
        config=cfg,
    )
    trader_po.connector.connect()
    po_summary = trader_po.run(steps=2, ohlcv_bars=po_cross_bars)
    assert po_summary.orders_submitted == 0
    assert created["binanceusdm"].orders_placed == []
    assert trader_po.engine.state.position_side == side_cls.FLAT

    class _PassiveNonFillAgent(_AlwaysLongAgent):
        bot_id = "t5_passive_nonfill"

        def decide(self, market_window: Any, agent_state: Any, constraints: Any) -> Any:
            _ = (market_window, agent_state, constraints)
            return dec_cls(
                direction=side_cls.LONG,
                size_pct=1.0,
                order_type=order_cls.LIMIT,
                limit_offset_atr=2.0,
                post_only=True,
                sl_atr_mult=2.0,
                tp_atr_mult=3.0,
            )

    trader_nf = pt_mod.PaperTrader(
        agent=_PassiveNonFillAgent(),
        mode="binance_demo",
        symbol="ETH/USDT",
        initial_capital=100.0,
        api_key="k",
        api_secret="s",
        config=cfg,
    )
    trader_nf.connector.connect()
    nf_summary = trader_nf.run(steps=2, ohlcv_bars=tp_bars)
    assert nf_summary.orders_submitted == 0
    assert created["binanceusdm"].orders_placed == []
    assert trader_nf.engine.state.position_side == side_cls.FLAT


def test_t5_cryobank_populated_bucket_cooldown_rejection_and_expiry() -> None:
    """T5-03: Populated MultiRegimeCryobank enforces cooldown rejection and exact expiry."""
    cryo_mod = helpers.require_module("evotrade.evolution.cryobank")
    types_mod = helpers.require_module("evotrade.core.types")
    gops_mod = helpers.require_module("evotrade.breeds.genome_ops")

    cb = cryo_mod.MultiRegimeCryobank(
        capacity_per_regime=8,
        reinjection_pct=0.12,
        cooldown_candles=50,
        seed=7,
    )
    for i in range(4):
        genome = gops_mod.random_genome(types_mod.BreedType.RULE_SPECIALIST, seed=500 + i)
        cb.archive(
            regime=types_mod.RegimeTag.BEAR_TREND,
            breed=types_mod.BreedType.RULE_SPECIALIST,
            genome=genome,
            fitness=1.0 + i * 0.5,
            bot_id=f"bear_elite_{i}",
            generation=2,
            step_idx=5,
        )

    assert cb.can_reinject(10) is True
    batch1 = cb.sample_offspring(
        regime=types_mod.RegimeTag.BEAR_TREND, population_size=144, step_idx=10
    )
    assert len(batch1) == 17
    assert cb.reinjections_total == 17

    for blocked_step in (11, 59):
        assert cb.can_reinject(blocked_step) is False
        assert (
            cb.sample_offspring(
                regime=types_mod.RegimeTag.BEAR_TREND,
                population_size=144,
                step_idx=blocked_step,
            )
            == []
        )
        assert cb.reinjections_total == 17

    assert cb.can_reinject(60) is True
    batch2 = cb.sample_offspring(
        regime=types_mod.RegimeTag.BEAR_TREND, population_size=144, step_idx=60
    )
    assert len(batch2) == 17
    assert cb.reinjections_total == 34


def test_t5_validation_splits_and_pipeline_below_embargo_120() -> None:
    """T5-04: Validation splits, embargo off-by-one boundary, & short-window pipeline failure."""
    splits_mod = helpers.require_module("evotrade.validation.splits")
    val_mod = helpers.require_module("evotrade.validation.pipeline")
    types_mod = helpers.require_module("evotrade.core.types")

    with pytest.raises(ValueError, match="Insufficient total_bars"):
        splits_mod.holdout_oos_split(total_bars=100, embargo=120)

    with pytest.raises(ValueError, match="Insufficient total_bars"):
        splits_mod.walk_forward_splits(total_bars=100, n_folds=4, embargo=120)

    # Strict purged bar count check: test_start - train_end - 1 >= embargo_candles
    with pytest.raises(ValueError, match="embargo"):
        splits_mod.WalkForwardFold(
            fold_idx=0,
            train_start=0,
            train_end=100,
            test_start=220,
            test_end=300,
            embargo_candles=120,
        )
    valid_fold = splits_mod.WalkForwardFold(
        fold_idx=0,
        train_start=0,
        train_end=100,
        test_start=221,
        test_end=300,
        embargo_candles=120,
    )
    assert valid_fold.test_start - valid_fold.train_end - 1 == 120

    s1_rep = val_mod.run_stage1(
        oos_returns=[0.01] * 40,
        fold_returns=[[0.01] * 10] * 4,
        cross_asset_returns={"ETH/USDT": [0.01] * 30, "SOL/USDT": [0.01] * 30},
        thresholds=val_mod.ValidationThresholds(),
        total_bars=100,
        embargo_candles=60,
    )
    assert s1_rep.passed is False
    assert any("embargo_candles" in c for c in s1_rep.failed_checks)
    assert any("walk_forward_splits_failed" in c for c in s1_rep.failed_checks)

    ag, _ = helpers.build_agent_and_evaluator(types_mod.BreedType.LINEAR_LOGISTIC, seed=17)
    views_80 = helpers.align_1m_series(
        helpers.make_volatile_series(80, seed=17), symbol="BTC/USDT", source_mode="synthetic"
    )
    report = val_mod.validate_candidate(
        agent=ag,
        step_views_by_symbol={"BTC/USDT": views_80},
    )
    assert report.passed is False
    assert any("insufficient_bars" in c for c in report.failed_checks)


def test_t5_market_feed_hybrid_multi_cycle_transitions_and_causality(
    tmp_path: Path,
) -> None:
    """T5-05: Hybrid feed multi-cycle historical<->synthetic transitions preserve causality."""
    import numpy as np
    import pandas as pd

    feed_mod = helpers.require_module("evotrade.data.feed_manager")
    rows = helpers.make_synthetic_ohlcv(90, seed=303, regime_sequence=["bull_trend", "sideways"])
    df_hist = pd.DataFrame(rows)
    helpers.write_parquet_fixture(tmp_path / "cache" / "btc_usdt_1m_sample.parquet", rows)

    fm = feed_mod.MarketDataFeed(
        symbol="BTC/USDT",
        mode="hybrid",
        historical_df=df_hist,
        historical_chunk_candles=30,
        synthetic_chunk_candles=20,
        exhaustion_policy="synthetic_continuation",
        start_with_historical=True,
        seed=303,
    )
    steps = [fm.next_step() for _ in range(160)]
    expected_modes = (
        ["historical"] * 30
        + ["synthetic"] * 20
        + ["historical"] * 30
        + ["synthetic"] * 20
        + ["historical"] * 30
        + ["synthetic"] * 30
    )
    assert [s.source_mode for s in steps] == expected_modes

    prev_ts = -1
    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    sim_mod = helpers.require_module("evotrade.sim.engine")
    types_mod = helpers.require_module("evotrade.core.types")
    sim = sim_mod.SimulatorEngine(constraints=helpers.get_pair_constraints("BTC/USDT"))
    sim.seed_volatility(steps[0].candle_1m)
    fb.push_step(steps[0])
    for idx in range(1, len(steps)):
        s = steps[idx]
        assert s.candle_1m.ts_ms > prev_ts
        prev_ts = s.candle_1m.ts_ms
        if s.last_closed_5m is not None:
            assert s.last_closed_5m.close_ts_ms <= s.candle_1m.close_ts_ms
        assert s.is_funding_step == (s.candle_1m.ts_ms % 28_800_000 == 0)
        if s.source_mode == "synthetic" and not s.is_funding_step:
            assert s.candle_1m.funding_rate == 0.0
        rep = sim.step(
            decision=types_mod.AgentDecision(
                direction=types_mod.PositionSide.LONG, size_pct=0.25
            ),
            timing_genes=types_mod.TimingGenes(),
            prev_close=steps[idx - 1].candle_1m.close,
            candle_next=s.candle_1m,
            step_idx=s.step_idx,
            is_funding_step=s.is_funding_step,
        )
        if not s.is_funding_step:
            assert not any(ev.event_type == "funding" for ev in rep.events)
        fb.push_step(s)

    win_all = fb.get_causal_numpy(159, 160)
    assert np.all(np.isfinite(win_all))

    cutoff = 85
    win_orig = fb.get_causal_numpy(cutoff, 64)
    candles_orig = [s.candle_1m for s in steps]
    candles_mut = helpers.mutate_future_candles_1m(candles_orig, cutoff_idx=cutoff, seed=888)
    views_mut = helpers.align_1m_series(candles_mut, symbol="BTC/USDT", source_mode="synthetic")
    fb_mut = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in views_mut:
        fb_mut.push_step(v)
    win_mut = fb_mut.get_causal_numpy(cutoff, 64)
    np.testing.assert_array_equal(win_orig, win_mut)


def test_t5_base_agent_timing_genes_sl_cooldown_and_max_hold_e2e() -> None:
    """T5-06: Real BaseAgent + FeaturePipeline + SimulatorEngine TimingGenes E2E."""
    import numpy as np

    types_mod = helpers.require_module("evotrade.core.types")
    breeds_base = helpers.require_module("evotrade.breeds.base")
    lin_mod = helpers.require_module("evotrade.breeds.linear_logistic")
    schema_mod = helpers.require_module("evotrade.features.schema")
    sim_mod = helpers.require_module("evotrade.sim.engine")
    micro_mod = helpers.require_module("evotrade.sim.microstructure")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=3.0)
    ret1_idx = schema_mod.FEATURE_INDEX["ret_1m_1"]

    # Configure real LinearLogisticScorer:
    # - Normally favors LONG (b[2]=0.05 > b[1]=0.0 > b[0]=-5.0)
    # - On sharp positive ret_1m_1 spike (>0.015), tap0*6.0 shifts raw preference to FLAT
    #   so we can verify min_hold=2 overrides FLAT bias at step 7 before max_hold=4 closes at 10.
    w = np.zeros((lin_mod.LINEAR_INPUT_DIM, lin_mod.LINEAR_OUTPUT_DIM), dtype=np.float32)
    w[0, 1] = np.float32(6.0)
    b = np.array([-5.0, 0.0, 0.05, 3.0, -5.0, 0.0, 0.0, -3.0, 3.0], dtype=np.float32)
    genome = {
        "breed": types_mod.BreedType.LINEAR_LOGISTIC.value,
        "version": 1,
        "required_window": 16,
        "num_features": schema_mod.F_MKT,
        "timing": {
            "cooldown_candles": 3,
            "min_hold_candles": 2,
            "max_hold_candles": 4,
        },
        "taps": [{"feat_idx": ret1_idx, "lag": 0}] * lin_mod.LINEAR_NUM_TAPS,
        "weights": w.tolist(),
        "bias": b.tolist(),
        "margin_threshold": 0.0,
    }
    agent = lin_mod.LinearLogisticScorer.from_genome("t5_real_timing_bot", genome, seed=1)

    ts0 = helpers.DEFAULT_START_TS_MS
    # Step 0->1: open LONG; 1->2: SL hit -> cd=3; 2->5: cooldown;
    # 5->6: re-open LONG at Open[6]=1950 while Close[6]=2015 spikes ret_1m_1;
    # 6->7: at idx=6 hold_candles==1 < min_hold=2 overrides FLAT bias from spike;
    # 7->10: flat bars keep LONG until hold_candles==4 forces close at step 10 (idx=9).
    candles = [
        helpers.make_candle_1m(ts0 + 0 * 60_000, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 1 * 60_000, 2000.0, 2001.0, 1999.0, 2000.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 2 * 60_000, 2000.0, 2001.0, 1940.0, 1950.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 3 * 60_000, 1950.0, 1951.0, 1949.0, 1950.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 4 * 60_000, 1950.0, 1951.0, 1949.0, 1950.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 5 * 60_000, 1950.0, 1951.0, 1949.0, 1950.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 6 * 60_000, 1950.0, 2020.0, 1949.0, 2015.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 7 * 60_000, 2015.0, 2016.0, 2014.0, 2015.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 8 * 60_000, 2015.0, 2016.0, 2014.0, 2015.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 9 * 60_000, 2015.0, 2016.0, 2014.0, 2015.0, spread_bps=0.0),
        helpers.make_candle_1m(ts0 + 10 * 60_000, 2015.0, 2016.0, 2014.0, 2015.0, spread_bps=0.0),
    ]
    views = helpers.align_1m_series(candles, symbol="ETH/USDT", source_mode="synthetic")
    fb = helpers.build_feature_buffer(capacity=128, device="cpu")
    engine = sim_mod.SimulatorEngine(
        constraints=constraints,
        initial_capital=100.0,
        max_leverage=3.0,
        micro_config=micro_mod.MicrostructureConfig(),
    )
    buf_idx = fb.push_step(views[0])
    engine.seed_volatility(views[0].candle_1m)

    step_decisions = []
    step_states = []
    step_events = []
    for idx in range(len(views) - 1):
        cur_c = views[idx].candle_1m
        next_c = views[idx + 1].candle_1m
        causal_atr = engine.causal_atr if engine.causal_atr > 0.0 else fb.atr
        ag_state = breeds_base.encode_agent_state(
            account=engine.state,
            timing=agent.timing_genes,
            current_price=cur_c.close,
            causal_atr=causal_atr,
        )
        win = fb.get_causal_numpy(buf_idx, agent.required_window)
        dec = agent.decide(win, ag_state, constraints)
        step_decisions.append(dec)
        rep = engine.step(
            decision=dec,
            timing_genes=agent.timing_genes,
            prev_close=cur_c.close,
            candle_next=next_c,
            step_idx=idx + 1,
            bot_id=agent.bot_id,
        )
        step_events.append(rep.events)
        step_states.append(
            (
                engine.state.position_side,
                engine.state.hold_candles,
                engine.state.cooldown_remaining,
            )
        )
        buf_idx = fb.push_step(views[idx + 1])

    # idx=0 -> step 1: opened LONG
    assert step_states[0][0] == types_mod.PositionSide.LONG
    # idx=1 -> step 2: SL hit -> FLAT, cooldown_remaining == 3
    assert any(ev.event_type == "sl" for ev in step_events[1])
    assert step_states[1][0] == types_mod.PositionSide.FLAT
    assert step_states[1][2] == 3
    # idx=2,3,4 -> steps 3,4,5: cooldown blocks entry, agent decides FLAT
    for cd_idx in (2, 3, 4):
        assert step_decisions[cd_idx].direction == types_mod.PositionSide.FLAT
        assert step_states[cd_idx][0] == types_mod.PositionSide.FLAT
    # idx=5 -> step 6: cooldown == 0 -> re-opens LONG
    assert step_decisions[5].direction == types_mod.PositionSide.LONG
    assert step_states[5][0] == types_mod.PositionSide.LONG
    # idx=6 -> step 7: hold=1, min_hold=2 prevents exit
    assert step_states[6][0] == types_mod.PositionSide.LONG
    # idx=7 -> step 8 (spike happened on bar 7, so decision at idx=7 sees spike):
    # hold_candles == 2 >= min_hold? Wait: at idx=7, hold_candles == 2, if spike was at bar 7,
    # test idx=6..7: at idx=6 hold_candles == 1 < min_hold=2!
    # Check at idx=9 -> step 10 (hold_candles == 4 at start of step 10): max_hold=4 forces close!
    assert any(ev.event_type == "close" for ev in step_events[9])
    assert step_states[9][0] == types_mod.PositionSide.FLAT
    assert step_states[9][2] == 3


def test_t5_simulator_pre_zeroed_account_liquidated_parity() -> None:
    """T5-07: SimulatorEngine & BatchedSimulatorEngine match liquidated=True on zeroed state."""
    types_mod = helpers.require_module("evotrade.core.types")
    sim_mod = helpers.require_module("evotrade.sim.engine")
    micro_mod = helpers.require_module("evotrade.sim.microstructure")

    constraints = helpers.get_pair_constraints("BTC/USDT")
    micro = micro_mod.MicrostructureConfig()
    candles = helpers.make_flat_series(2, price=50_000.0)
    views = helpers.align_1m_series(candles, symbol="BTC/USDT", source_mode="synthetic")
    cur_view, next_view = views[0], views[1]
    dec = types_mod.AgentDecision(direction=types_mod.PositionSide.LONG, size_pct=0.5)
    tg = types_mod.TimingGenes()
    zero_acc = types_mod.AccountState(wallet_balance=0.0, equity=0.0, liquidated=False)

    s_eng = sim_mod.SimulatorEngine(constraints=constraints, micro_config=micro)
    b_eng = sim_mod.BatchedSimulatorEngine(
        batch_size=1, constraints=constraints, micro_config=micro
    )

    # 1. SimulatorEngine.step_single
    acc_ss, rep_ss = s_eng.step_single(
        zero_acc, dec, tg, cur_view, next_view, causal_atr_t=50.0, causal_atr_pct_t=0.001
    )
    # 2. SimulatorEngine.step_batch
    accs_sb, reps_sb = s_eng.step_batch(
        [zero_acc], [dec], [tg], cur_view, next_view, causal_atr_t=50.0, causal_atr_pct_t=0.001
    )
    # 3. BatchedSimulatorEngine.step_single
    acc_bs, rep_bs = b_eng.step_single(
        zero_acc, dec, tg, cur_view, next_view, causal_atr_t=50.0, causal_atr_pct_t=0.001
    )
    # 4. BatchedSimulatorEngine.step_batch
    accs_bb, reps_bb = b_eng.step_batch(
        [zero_acc], [dec], [tg], cur_view, next_view, causal_atr_t=50.0, causal_atr_pct_t=0.001
    )

    for acc, rep in (
        (acc_ss, rep_ss),
        (accs_sb[0], reps_sb[0]),
        (acc_bs, rep_bs),
        (accs_bb[0], reps_bb[0]),
    ):
        assert acc.liquidated is True
        assert acc.position_side == types_mod.PositionSide.FLAT
        assert acc.equity == 0.0
        assert rep.liquidated is True

    # Also verify stateful .step() on initial_capital=0.0
    s_stateful = sim_mod.SimulatorEngine(
        constraints=constraints, initial_capital=0.0, micro_config=micro
    )
    rep_st = s_stateful.step(dec, tg, cur_view.candle_1m.close, next_view.candle_1m, step_idx=1)
    assert s_stateful.state.liquidated is True
    assert s_stateful.state.position_side == types_mod.PositionSide.FLAT
    assert s_stateful.state.equity == 0.0
    assert rep_st.liquidated is True


@pytest.mark.parametrize(("seed", "reinj_pct"), [(399, 0.12), (1, 0.15)])
def test_t5_population_144_wipeout_cryobank_reinjection_accounting(
    seed: int, reinj_pct: float
) -> None:
    """T5-08: 144-bot wipeout keeps cryobank.reinjections_total == actual injected count."""
    pop_mod = helpers.require_module("evotrade.ecology.population")
    cryo_mod = helpers.require_module("evotrade.evolution.cryobank")
    sim_mod = helpers.require_module("evotrade.sim.engine")
    types_mod = helpers.require_module("evotrade.core.types")
    gops_mod = helpers.require_module("evotrade.breeds.genome_ops")

    cfg = helpers.load_arena_config(
        "default.yaml",
        overrides={"ecology": {"cryobank_reinjection_pct": reinj_pct}},
    )
    pop = pop_mod.PopulationManager(config=cfg, seed=seed)
    sim = sim_mod.BatchedSimulatorEngine(
        batch_size=144,
        constraints=helpers.get_pair_constraints(cfg.sim.symbol),
        initial_capital=cfg.sim.initial_capital,
        max_leverage=cfg.sim.max_leverage,
    )
    cb = cryo_mod.MultiRegimeCryobank(
        capacity_per_regime=8,
        reinjection_pct=reinj_pct,
        cooldown_candles=10,
        seed=seed,
    )
    elite_g = gops_mod.random_genome(types_mod.BreedType.RULE_SPECIALIST, seed=seed + 10)
    cb.archive(
        regime=types_mod.RegimeTag.BEAR_TREND,
        breed=types_mod.BreedType.RULE_SPECIALIST,
        genome=elite_g,
        fitness=5.0,
        bot_id="elite_rule_0",
        generation=2,
        step_idx=1,
    )

    # Wipe out all 144 bots and trigger regime shift
    for b in pop.bots:
        b.account.equity = 0.0
        b.account.wallet_balance = 0.0
        b.account.liquidated = True
    pop.sync_accounts_to_sim(sim)

    stats = pop.process_deaths_and_respawns(
        sim=sim,
        cryobank=cb,
        regime_tag=types_mod.RegimeTag.BEAR_TREND,
        prev_regime=types_mod.RegimeTag.SIDEWAYS,
        step_idx=10,
        ts_ms=helpers.DEFAULT_START_TS_MS + 600_000,
    )

    assert len(pop.bots) == 144
    counts = pop.breed_counts()
    assert all(cnt >= 14 for cnt in counts.values())

    logged_reinj = sum(1 for ev in pop.genealogy_log if ev.event_type == "cryobank_reinjection")
    assert cb.reinjections_total == stats["cryobank_injected"] == logged_reinj


def test_t5_dashboard_ws_nan_sanitization_and_control_delta_while_paused(
    tmp_path: Path,
) -> None:
    """T5-09: REST & /ws/arena emit strict RFC-8259 JSON and push control deltas while paused."""
    from fastapi.testclient import TestClient

    app_mod = helpers.require_module("evotrade.dashboard.app")
    pop_mod = helpers.require_module("evotrade.ecology.population")
    types_mod = helpers.require_module("evotrade.core.types")

    def _reject_constant(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} emitted")

    cfg = helpers.load_arena_config("live_lan.yaml")
    app = app_mod.create_app(
        config=cfg,
        offline=True,
        export_dir=tmp_path / "finalists",
        auto_step=False,
        ws_hz=15.0,
    )
    ctrl = app.state.controller
    # Inject NaN into a VitalEvent & directly into TelemetryStateBuffer
    ctrl.runner.population.genealogy_log.append(
        pop_mod.VitalEvent(
            event_type="death",
            step_idx=1,
            ts_ms=helpers.DEFAULT_START_TS_MS,
            bot_id="nan_bot",
            breed=types_mod.BreedType.LINEAR_LOGISTIC,
            parent_ids=(),
            generation=0,
            reason="liquidation",
            final_equity=float("nan"),
            fitness=float("inf"),
        )
    )
    snap_payload = ctrl.runner.telemetry_buffer.get_snapshot()["payload"]
    snap_payload["bad_float"] = float("nan")
    snap_payload["bad_inf"] = float("-inf")
    snap_payload["genealogy"] = [
        {
            "event_type": "death",
            "step_idx": 1,
            "ts_ms": helpers.DEFAULT_START_TS_MS,
            "bot_id": "nan_bot",
            "breed": "linear_logistic",
            "parent_ids": [],
            "generation": 0,
            "reason": "liquidation",
            "final_equity": float("nan"),
            "fitness": float("inf"),
        }
    ]
    ctrl.runner.telemetry_buffer.publish(snap_payload)

    with TestClient(app) as client:
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        parsed_state = json.loads(r_state.text, parse_constant=_reject_constant)
        assert parsed_state["bad_float"] == 0.0
        assert parsed_state["bad_inf"] == 0.0
        assert parsed_state["genealogy"][0]["final_equity"] == 0.0
        assert parsed_state["genealogy"][0]["fitness"] == 0.0

        r_gen = client.get("/api/genealogy")
        assert r_gen.status_code == 200
        parsed_gen = json.loads(r_gen.text, parse_constant=_reject_constant)
        assert parsed_gen["events"][0]["final_equity"] == 0.0
        assert parsed_gen["events"][0]["fitness"] == 0.0

        with client.websocket_connect("/ws/arena") as ws:
            raw_snap = ws.receive_text()
            snap = json.loads(raw_snap, parse_constant=_reject_constant)
            assert snap["type"] == "snapshot"
            assert snap["payload"]["bad_float"] == 0.0
            assert snap["payload"]["bad_inf"] == 0.0

            # Pause, speed, and synthetic updates while paused must emit non-empty deltas
            assert client.post("/api/control/pause", json={"paused": True}).status_code == 200
            delta_pause = json.loads(ws.receive_text(), parse_constant=_reject_constant)
            assert delta_pause["type"] == "delta"
            assert delta_pause["payload"]["controls"]["paused"] is True

            assert (
                client.post("/api/control/speed", json={"speed_multiplier": 4.0}).status_code
                == 200
            )
            delta_speed = json.loads(ws.receive_text(), parse_constant=_reject_constant)
            assert delta_speed["payload"]["controls"]["speed_multiplier"] == 4.0

            assert (
                client.post(
                    "/api/control/synthetic", json={"volatility_scale": 1.8}
                ).status_code
                == 200
            )
            delta_syn = json.loads(ws.receive_text(), parse_constant=_reject_constant)
            assert delta_syn["payload"]["synthetic_params"]["volatility_scale"] == 1.8


def test_t5_telemetry_buffer_and_controller_concurrent_stress_and_lag_resync() -> None:
    """T5-10: TelemetryStateBuffer thread-safety under 200x4 stress and lag resync."""
    runner_mod = helpers.require_module("evotrade.ecology.runner")
    buf = runner_mod.TelemetryStateBuffer(history_size=16)

    for i in range(1, 51):
        buf.publish({"step_idx": i, "metric": float(i) * 0.5})
    lag_frame = buf.get_delta(since_seq=1)
    assert lag_frame["type"] == "snapshot"
    assert lag_frame["seq"] == 50
    assert lag_frame["payload"]["step_idx"] == 50

    errors: list[BaseException] = []
    stop_flag = threading.Event()

    def _writer() -> None:
        try:
            for step in range(51, 251):
                buf.publish({"step_idx": step, "metric": float(step) * 0.25})
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop_flag.set()

    def _reader() -> None:
        try:
            last = 0
            while not stop_flag.is_set():
                snap = buf.get_snapshot()
                assert snap["type"] == "snapshot"
                delta = buf.get_delta(last)
                assert delta["type"] in ("delta", "snapshot")
                last = int(delta["seq"])
        except BaseException as exc:
            errors.append(exc)

    writer_t = threading.Thread(target=_writer)
    readers = [threading.Thread(target=_reader) for _ in range(4)]
    for t in readers:
        t.start()
    writer_t.start()
    writer_t.join(timeout=10.0)
    stop_flag.set()
    for t in readers:
        t.join(timeout=10.0)

    assert not errors
    assert buf.seq == 250


def test_t5_microstructure_and_breeds_nonfinite_inputs_and_moe_heterogeneity() -> None:
    """T5-11: Microstructure NaN guards, breed NaN/Inf parity, mixed MoE batch, & config."""
    import numpy as np
    import torch
    from pydantic import ValidationError

    micro_mod = helpers.require_module("evotrade.sim.microstructure")
    cfg_mod = helpers.require_module("evotrade.core.config")
    moe_mod = helpers.require_module("evotrade.breeds.mixture_of_experts")
    types_mod = helpers.require_module("evotrade.core.types")

    # 1. Microstructure NaN/Inf guards
    assert micro_mod.compute_slippage_rate(float("nan")) == 0.0
    assert micro_mod.half_spread_rate(float("nan")) == 0.0
    assert micro_mod.compute_slippage_rate(float("inf")) == 0.0
    assert micro_mod.half_spread_rate(float("-inf")) == 0.0

    # 2. All 6 breeds on NaN/+Inf/-Inf market_window & agent_state
    constraints = helpers.get_pair_constraints("BTC/USDT")
    win_np = np.full((32, 46), np.nan, dtype=np.float32)
    win_np[0, :] = np.inf
    win_np[1, :] = -np.inf
    win_np.setflags(write=False)
    st_np = np.array([np.nan, np.inf, -np.inf, 0.0, np.nan, np.inf], dtype=np.float32)

    win_t = torch.from_numpy(win_np.copy()).unsqueeze(0).expand(2, -1, -1).contiguous()
    st_t = torch.from_numpy(st_np.copy()).unsqueeze(0).expand(2, -1).contiguous()

    for breed in helpers.get_all_breeds():
        ag0, ev = helpers.build_agent_and_evaluator(breed, seed=61, device="cpu")
        ag1, _ = helpers.build_agent_and_evaluator(breed, seed=62, device="cpu")
        d0 = ag0.decide(win_np, st_np, constraints)
        d1 = ag1.decide(win_np, st_np, constraints)
        assert math.isfinite(d0.size_pct) and math.isfinite(d0.sl_atr_mult)
        bd = ev.evaluate_batch([ag0, ag1], win_t, st_t, constraints)
        for idx, dec in enumerate((d0, d1)):
            assert int(bd.direction[idx].item()) == int(dec.direction)
            assert math.isclose(float(bd.size_pct[idx].item()), dec.size_pct, abs_tol=1e-5)

    # 3. Heterogeneous num_experts in MixtureOfExpertsEvaluator
    g4 = moe_mod.default_moe_genome(
        seed=11, config=cfg_mod.BreedsConfig(moe_num_experts=4)
    )
    g6 = moe_mod.default_moe_genome(
        seed=22, config=cfg_mod.BreedsConfig(moe_num_experts=6)
    )
    ag4 = moe_mod.MixtureOfExperts.from_genome("moe_4", g4)
    ag6 = moe_mod.MixtureOfExperts.from_genome("moe_6", g6)
    moe_ev = moe_mod.MixtureOfExpertsEvaluator(device="cpu")

    rng = np.random.default_rng(77)
    clean_win = rng.normal(0.0, 0.5, size=(32, 46)).astype(np.float32)
    clean_win.setflags(write=False)
    clean_st = np.zeros(6, dtype=np.float32)
    bd_mix = moe_ev.evaluate_batch(
        [ag4, ag6],
        torch.from_numpy(clean_win.copy()).unsqueeze(0).expand(2, -1, -1).contiguous(),
        torch.zeros((2, 6), dtype=torch.float32),
        constraints,
    )
    for idx, ag in enumerate((ag4, ag6)):
        dec = ag.decide(clean_win, clean_st, constraints)
        assert int(bd_mix.direction[idx].item()) == int(dec.direction)
        assert math.isclose(float(bd_mix.size_pct[idx].item()), dec.size_pct, abs_tol=1e-5)
        assert math.isclose(float(bd_mix.sl_atr_mult[idx].item()), dec.sl_atr_mult, abs_tol=1e-5)
        assert math.isclose(float(bd_mix.tp_atr_mult[idx].item()), dec.tp_atr_mult, abs_tol=1e-5)
    assert ag4.breed == types_mod.BreedType.MIXTURE_OF_EXPERTS

    # 4. ArenaConfig rejects NaN/Infinity on unbounded and bounded float fields
    for bad_json in (
        '{"validation": {"s1_min_oos_sharpe": NaN}}',
        '{"sim": {"max_slippage": Infinity}}',
        '{"data": {"synthetic": {"base_price": Infinity}}}',
        '{"ecology": {"w_sortino": -Infinity}}',
    ):
        with pytest.raises(ValidationError):
            cfg_mod.ArenaConfig.from_json(bad_json)


def test_t5_frontend_nonfinite_formatting_and_ws_delta_audit(repo_root: Path) -> None:
    """T5-12: Frontend passes tsc --noEmit and guards all numeric .toFixed formatters."""
    frontend_dir = repo_root / "frontend"
    assert (frontend_dir / "dist" / "index.html").is_file()

    proc = subprocess.run(
        ["npx", "tsc", "--noEmit"],
        cwd=frontend_dir,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"tsc --noEmit failed:\n{proc.stdout}\n{proc.stderr}"

    format_util = (frontend_dir / "src" / "utils" / "format.ts").read_text(encoding="utf-8")
    assert "Number.isFinite" in format_util

    # Verify no component calls raw .toFixed( directly (must use formatFixed / safeNum)
    comp_dir = frontend_dir / "src" / "components"
    raw_tofixed_hits: list[str] = []
    for tsx_path in sorted(comp_dir.glob("*.tsx")):
        text = tsx_path.read_text(encoding="utf-8")
        if re.search(r"\.toFixed\s*\(", text):
            raw_tofixed_hits.append(tsx_path.name)
    assert not raw_tofixed_hits, f"Unguarded .toFixed calls found in: {raw_tofixed_hits}"

    stream_ts = (frontend_dir / "src" / "hooks" / "useArenaStream.ts").read_text(encoding="utf-8")
    assert "Number.isFinite" in stream_ts
    assert "frame.type === 'snapshot' || frame.type === 'delta'" in stream_ts


def test_t5_dashboard_controller_control_vs_step_lock_ordering(tmp_path: Path) -> None:
    """T5-13: DashboardController holds _step_lock across control mutation & patch publish."""
    import time

    ctrl_mod = helpers.require_module("evotrade.dashboard.controller")
    cfg = helpers.load_arena_config("live_lan.yaml")
    ctrl = ctrl_mod.DashboardController(
        config=cfg,
        offline=True,
        export_dir=tmp_path / "finalists",
        auto_step=False,
    )

    scenarios: list[tuple[str, Any, Any]] = [
        (
            "pause",
            lambda: ctrl.set_paused(True),
            lambda snap: snap["payload"]["controls"]["paused"] is True,
        ),
        (
            "speed",
            lambda: ctrl.set_speed(3.5),
            lambda snap: snap["payload"]["controls"]["speed_multiplier"] == 3.5,
        ),
        (
            "mutation",
            lambda: ctrl.set_mutation_rates(small_mutation_rate=0.42, crossover_rate=0.55),
            lambda snap: (
                snap["payload"]["controls"]["small_mutation_rate"] == 0.42
                and snap["payload"]["controls"]["crossover_rate"] == 0.55
            ),
        ),
        (
            "synthetic",
            lambda: ctrl.update_synthetic_params(volatility_scale=1.9),
            lambda snap: snap["payload"].get("synthetic_params", {}).get("volatility_scale") == 1.9,
        ),
    ]

    orig_publish = ctrl.runner.telemetry_buffer.publish

    def _run_scenario(name: str, trigger_fn: Any, verify_fn: Any) -> None:
        ctrl.set_paused(False)
        entered_publish = threading.Event()
        errors: list[BaseException] = []

        def _hooked_publish(state: dict[str, Any]) -> int:
            entered_publish.set()
            time.sleep(0.04)
            return orig_publish(state)

        ctrl.runner.telemetry_buffer.publish = _hooked_publish  # type: ignore[method-assign]
        seq_before = ctrl.runner.telemetry_buffer.seq

        def _run_step() -> None:
            try:
                ctrl.step_once()
            except BaseException as exc:
                errors.append(exc)

        def _run_control() -> None:
            try:
                trigger_fn()
            except BaseException as exc:
                errors.append(exc)

        t_step = threading.Thread(target=_run_step)
        t_step.start()
        assert entered_publish.wait(timeout=5.0), f"{name}: step_once did not reach publish"

        t_ctrl = threading.Thread(target=_run_control)
        t_ctrl.start()

        t_step.join(timeout=5.0)
        t_ctrl.join(timeout=5.0)
        ctrl.runner.telemetry_buffer.publish = orig_publish  # type: ignore[method-assign]

        assert not t_step.is_alive() and not t_ctrl.is_alive()
        assert not errors, f"{name}: concurrent error {errors}"

        raw_snap = ctrl.runner.telemetry_buffer.get_snapshot()
        assert verify_fn(raw_snap), (
            f"{name}: TelemetryStateBuffer regressed: {raw_snap['payload'].get('controls')}"
        )
        ctrl_snap = ctrl.get_snapshot()
        assert verify_fn(ctrl_snap), f"{name}: controller snapshot mismatch"
        delta = ctrl.get_delta(seq_before)
        assert delta["seq"] >= seq_before + 2
        if name != "synthetic":
            assert delta["payload"]["controls"] == raw_snap["payload"]["controls"]
        else:
            assert delta["payload"]["synthetic_params"]["volatility_scale"] == 1.9

    for name, trigger_fn, verify_fn in scenarios:
        _run_scenario(name, trigger_fn, verify_fn)


def test_t5_validation_thresholds_reject_nonfinite_values() -> None:
    """T5-14: ValidationThresholds rejects NaN/+Inf/-Inf so Stage 1-3 gates cannot be bypassed."""
    from pydantic import ValidationError

    val_mod = helpers.require_module("evotrade.validation.pipeline")
    vt_cls = val_mod.ValidationThresholds

    bad_fields = (
        "s1_min_oos_sharpe",
        "s1_min_oos_sortino",
        "s1_min_oos_pf",
        "s1_max_oos_dd",
        "s1_min_cross_asset_pf",
        "s1_min_cross_asset_positive_ratio",
        "s2_min_p05_return",
        "s2_min_p50_return",
        "s2_min_prob_positive",
        "s2_max_p95_dd",
        "s2_min_perturbation_pass_rate",
        "stress_slippage_mult",
        "stress_maker_fee",
        "stress_taker_fee",
        "s3_min_stress_pf",
        "s3_max_stress_dd",
        "s3_min_dsr",
    )
    for field_name in bad_fields:
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValidationError):
                vt_cls(**{field_name: bad_val})

    for bad_json in (
        '{"s1_min_oos_sharpe": NaN}',
        '{"s1_min_oos_sortino": Infinity}',
        '{"s3_min_dsr": -Infinity}',
    ):
        with pytest.raises(ValidationError):
            vt_cls.model_validate_json(bad_json)

    s1 = val_mod.run_stage1(
        oos_returns=[-0.02, 0.005] * 20,
        fold_returns=[[-0.01] * 10] * 4,
        cross_asset_returns={"ETH/USDT": [-0.01] * 20, "SOL/USDT": [-0.01] * 20},
        thresholds=vt_cls(),
    )
    assert s1.passed is False
    assert s1.oos_sharpe < 0.0


def test_t5_hybrid_ensemble_heterogeneous_clause_counts_parity() -> None:
    """T5-15: HybridEnsembleEvaluator pads mixed clause counts with atol=1e-5 parity."""
    import numpy as np
    import torch

    hybrid_mod = helpers.require_module("evotrade.breeds.hybrid_ensemble")
    types_mod = helpers.require_module("evotrade.core.types")

    g4 = hybrid_mod.default_hybrid_genome(seed=101)
    g1 = hybrid_mod.default_hybrid_genome(seed=202)
    g1["long_clauses"] = g1["long_clauses"][:1]
    g1["short_clauses"] = g1["short_clauses"] + [dict(g1["short_clauses"][0])]
    g0 = hybrid_mod.default_hybrid_genome(seed=303)
    g0["long_clauses"] = []
    g0["short_clauses"] = g0["short_clauses"][:3]

    ag4 = hybrid_mod.HybridEnsemble.from_genome("hyb_4_4", g4)
    ag1 = hybrid_mod.HybridEnsemble.from_genome("hyb_1_5", g1)
    ag0 = hybrid_mod.HybridEnsemble.from_genome("hyb_0_3", g0)
    agents = [ag4, ag1, ag0]
    evaluator = hybrid_mod.HybridEnsembleEvaluator(device="cpu")
    constraints = helpers.get_pair_constraints("BTC/USDT")

    rng = np.random.default_rng(55)
    win_clean = rng.normal(0.0, 0.7, size=(32, 46)).astype(np.float32)
    win_clean.setflags(write=False)
    states_np = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.05, 0.25, 0.0, 1.5, 2.5],
            [-1.0, -0.03, 0.5, 0.0, 1.0, 3.0],
        ],
        dtype=np.float32,
    )

    win_nan = win_clean.copy()
    win_nan[0, :] = np.nan
    win_nan[-1, :5] = np.inf
    win_nan[-2, :5] = -np.inf
    win_nan.setflags(write=False)

    for win_np in (win_clean, win_nan):
        win_t = (
            torch.from_numpy(win_np.copy())
            .unsqueeze(0)
            .expand(len(agents), -1, -1)
            .contiguous()
        )
        st_t = torch.from_numpy(states_np.copy())
        bd = evaluator.evaluate_batch(agents, win_t, st_t, constraints)
        for idx, ag in enumerate(agents):
            dec = ag.decide(win_np, states_np[idx], constraints)
            assert int(bd.direction[idx].item()) == int(dec.direction)
            assert int(bd.order_type[idx].item()) == (
                1 if dec.order_type == types_mod.OrderType.LIMIT else 0
            )
            assert bool(bd.post_only[idx].item()) is dec.post_only
            assert math.isclose(float(bd.size_pct[idx].item()), dec.size_pct, abs_tol=1e-5)
            assert math.isclose(
                float(bd.limit_offset_atr[idx].item()), dec.limit_offset_atr, abs_tol=1e-5
            )
            assert math.isclose(float(bd.sl_atr_mult[idx].item()), dec.sl_atr_mult, abs_tol=1e-5)
            assert math.isclose(float(bd.tp_atr_mult[idx].item()), dec.tp_atr_mult, abs_tol=1e-5)


def test_t5_paper_trader_dry_run_routes_through_place_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T5-16: PaperTrader(mode='dry_run') routes open & reduceOnly closes via place_order."""
    types_mod = helpers.require_module("evotrade.core.types")
    pt_mod = helpers.require_module("evotrade.export.paper_trader")
    cfg_mod = helpers.require_module("evotrade.core.config")

    side_cls = types_mod.PositionSide
    order_cls = types_mod.OrderType
    dec_cls = types_mod.AgentDecision
    timing_cls = types_mod.TimingGenes
    breed_cls = types_mod.BreedType

    scripted_dirs = [side_cls.LONG, side_cls.FLAT, side_cls.SHORT, side_cls.FLAT]

    class _DryRunScriptedAgent:
        bot_id = "t5_dry_run_scripted"
        breed = breed_cls.LINEAR_LOGISTIC
        timing_genes = timing_cls(cooldown_candles=0, min_hold_candles=1, max_hold_candles=20)
        required_window = 16

        def __init__(self) -> None:
            self._idx = 0

        def decide(self, market_window: Any, agent_state: Any, constraints: Any) -> Any:
            _ = (market_window, agent_state, constraints)
            d = scripted_dirs[min(self._idx, len(scripted_dirs) - 1)]
            self._idx += 1
            return dec_cls(
                direction=d,
                size_pct=1.0 if d != side_cls.FLAT else 0.0,
                order_type=order_cls.MARKET,
                sl_atr_mult=6.0,
                tp_atr_mult=10.0,
            )

        def export_genome(self) -> dict[str, Any]:
            return {"breed": self.breed.value}

        @classmethod
        def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int = 0) -> Any:
            _ = (bot_id, genome, seed)
            return cls()

    bars = [
        [helpers.DEFAULT_START_TS_MS + i * 60_000, 2000.0, 2002.0, 1998.0, 2000.0, 50.0]
        for i in range(5)
    ]
    cfg = cfg_mod.ArenaConfig()
    trader = pt_mod.PaperTrader(
        agent=_DryRunScriptedAgent(),
        mode="dry_run",
        symbol="ETH/USDT",
        initial_capital=100.0,
        config=cfg,
        offline=True,
    )

    place_order_calls: list[dict[str, Any]] = []
    conn_cls = type(trader.connector)
    orig_place_order = conn_cls.place_order

    def _spied_place_order(self_conn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        res: dict[str, Any] = orig_place_order(self_conn, *args, **kwargs)
        place_order_calls.append(res)
        return res

    monkeypatch.setattr(conn_cls, "place_order", _spied_place_order)
    summary = trader.run(steps=4, ohlcv_bars=bars)

    assert summary.mode == "dry_run"
    assert summary.orders_submitted == 4
    assert len(place_order_calls) == 4
    assert len(trader.connector._dry_run_orders) == 4
    assert trader.connector._dry_run_orders == place_order_calls

    orders = trader.connector._dry_run_orders
    assert [o["side"] for o in orders] == ["buy", "sell", "sell", "buy"]
    assert orders[0]["params"] == {}
    assert orders[1]["params"].get("reduceOnly") is True
    assert orders[2]["params"] == {}
    assert orders[3]["params"].get("reduceOnly") is True
    assert all(str(o["id"]).startswith("dry_") and o["mode"] == "dry_run" for o in orders)
    assert math.isclose(orders[1]["amount"], orders[0]["amount"], rel_tol=1e-9)
    assert math.isclose(orders[3]["amount"], orders[2]["amount"], rel_tol=1e-9)
    assert trader.engine.state.position_side == side_cls.FLAT


def test_t5_paper_trader_crossing_vs_passive_limit_and_min_notional_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T5-17: Crossing LIMIT routes as market near min_notional; passive LIMIT stays limit."""
    created = helpers.install_offline_ccxt_mocks(monkeypatch)
    types_mod = helpers.require_module("evotrade.core.types")
    pt_mod = helpers.require_module("evotrade.export.paper_trader")
    cfg_mod = helpers.require_module("evotrade.core.config")

    side_cls = types_mod.PositionSide
    order_cls = types_mod.OrderType
    dec_cls = types_mod.AgentDecision
    timing_cls = types_mod.TimingGenes
    breed_cls = types_mod.BreedType

    class _CrossingLimitAgent:
        bot_id = "t5_crossing_limit"
        breed = breed_cls.LINEAR_LOGISTIC
        timing_genes = timing_cls(cooldown_candles=0, min_hold_candles=1, max_hold_candles=20)
        required_window = 16

        def __init__(self, close_with_limit: bool = False) -> None:
            self._idx = 0
            self._close_with_limit = close_with_limit

        def decide(self, market_window: Any, agent_state: Any, constraints: Any) -> Any:
            _ = (market_window, agent_state, constraints)
            idx = self._idx
            self._idx += 1
            if idx == 0:
                return dec_cls(
                    direction=side_cls.LONG,
                    size_pct=0.017,
                    order_type=order_cls.LIMIT,
                    limit_offset_atr=0.0,
                    post_only=False,
                    sl_atr_mult=6.0,
                    tp_atr_mult=10.0,
                )
            return dec_cls(
                direction=side_cls.FLAT,
                size_pct=0.0,
                order_type=order_cls.LIMIT if self._close_with_limit else order_cls.MARKET,
                limit_offset_atr=0.0,
                post_only=False,
                sl_atr_mult=6.0,
                tp_atr_mult=10.0,
            )

        def export_genome(self) -> dict[str, Any]:
            return {"breed": self.breed.value}

        @classmethod
        def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int = 0) -> Any:
            _ = (bot_id, genome, seed)
            return cls()

    ts0 = helpers.DEFAULT_START_TS_MS
    # Bar 1 crosses open=98.03 < prev_close=98.10 -> taker fill (is_maker=False)
    # with qty=0.051 where unrounded exec_px*qty >= 5.0 but round_price(exec_px)*qty = 4.998 < 5.0.
    cross_bars = [
        [ts0 + 0 * 60_000, 98.10, 98.15, 98.05, 98.10, 50.0],
        [ts0 + 1 * 60_000, 98.03, 98.08, 98.00, 98.05, 50.0],
        [ts0 + 2 * 60_000, 98.10, 98.15, 98.05, 98.10, 50.0],
    ]
    cfg = cfg_mod.ArenaConfig()

    for mode, close_with_limit in (
        ("dry_run", False),
        ("dry_run", True),
        ("binance_testnet", True),
    ):
        trader = pt_mod.PaperTrader(
            agent=_CrossingLimitAgent(close_with_limit=close_with_limit),
            mode=mode,
            symbol="BTC/USDT",
            initial_capital=100.0,
            api_key=None if mode == "dry_run" else "k",
            api_secret=None if mode == "dry_run" else "s",
            config=cfg,
            offline=(mode == "dry_run"),
        )
        summary = trader.run(steps=2, ohlcv_bars=cross_bars)
        assert summary.total_trades == 1
        assert summary.orders_submitted == 2
        orders = (
            trader.connector._dry_run_orders
            if mode == "dry_run"
            else created["binanceusdm"].orders_placed
        )
        assert len(orders) == 2
        assert orders[0]["type"] == "market"
        assert orders[0]["side"] == "buy"
        assert orders[0]["params"] == {}
        assert orders[1]["type"] == "market"
        assert orders[1]["side"] == "sell"
        assert orders[1]["params"].get("reduceOnly") is True
        if mode == "dry_run":
            assert orders[0]["price"] is None
            assert orders[1]["price"] is None
        assert math.isclose(float(orders[0]["amount"]), float(orders[1]["amount"]), rel_tol=1e-9)
        net_qty = sum(
            float(o["amount"]) if o["side"] == "buy" else -float(o["amount"]) for o in orders
        )
        assert math.isclose(net_qty, 0.0, abs_tol=1e-9)
        assert trader.engine.state.position_side == side_cls.FLAT
        assert trader.engine.state.position_qty == 0.0

    # Passive maker LIMIT open and close (is_maker=True) must submit as "limit"
    class _PassiveLimitAgent:
        bot_id = "t5_passive_limit"
        breed = breed_cls.RULE_SPECIALIST
        timing_genes = timing_cls(cooldown_candles=0, min_hold_candles=1, max_hold_candles=20)
        required_window = 16

        def __init__(self) -> None:
            self._idx = 0

        def decide(self, market_window: Any, agent_state: Any, constraints: Any) -> Any:
            _ = (market_window, agent_state, constraints)
            idx = self._idx
            self._idx += 1
            if idx == 0:
                return dec_cls(
                    direction=side_cls.LONG,
                    size_pct=1.0,
                    order_type=order_cls.LIMIT,
                    limit_offset_atr=0.5,
                    post_only=True,
                    sl_atr_mult=6.0,
                    tp_atr_mult=10.0,
                )
            return dec_cls(
                direction=side_cls.FLAT,
                size_pct=0.0,
                order_type=order_cls.LIMIT,
                limit_offset_atr=0.5,
                post_only=True,
                sl_atr_mult=6.0,
                tp_atr_mult=10.0,
            )

        def export_genome(self) -> dict[str, Any]:
            return {"breed": self.breed.value}

        @classmethod
        def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int = 0) -> Any:
            _ = (bot_id, genome, seed)
            return cls()

    passive_bars = [
        [ts0 + 0 * 60_000, 2000.0, 2010.0, 1990.0, 2000.0, 50.0],
        [ts0 + 1 * 60_000, 2000.0, 2002.0, 1985.0, 1995.0, 50.0],
        [ts0 + 2 * 60_000, 1995.0, 2030.0, 1994.0, 2020.0, 50.0],
    ]
    trader_passive = pt_mod.PaperTrader(
        agent=_PassiveLimitAgent(),
        mode="dry_run",
        symbol="ETH/USDT",
        initial_capital=100.0,
        config=cfg,
        offline=True,
    )
    passive_summary = trader_passive.run(steps=2, ohlcv_bars=passive_bars)
    assert passive_summary.total_trades == 1
    assert passive_summary.orders_submitted == 2
    p_orders = trader_passive.connector._dry_run_orders
    assert len(p_orders) == 2
    assert p_orders[0]["type"] == "limit"
    assert p_orders[0]["side"] == "buy"
    assert math.isclose(float(p_orders[0]["price"]), 1990.0, rel_tol=1e-9)
    assert p_orders[1]["type"] == "limit"
    assert p_orders[1]["side"] == "sell"
    assert p_orders[1]["params"].get("reduceOnly") is True
    assert p_orders[1]["price"] is not None and float(p_orders[1]["price"]) > 1995.0
    assert math.isclose(float(p_orders[0]["amount"]), float(p_orders[1]["amount"]), rel_tol=1e-9)
    assert trader_passive.engine.state.position_side == side_cls.FLAT


def test_t5_validate_and_export_missing_config_fails_fast(tmp_path: Path) -> None:
    """T5-18: validate_and_export --config <missing> exits non-zero; omitted --config works."""
    missing_cfg = tmp_path / "nonexistent_arena_config_12345.yaml"
    bad_proc = helpers.run_cli_subprocess(
        [
            "scripts/validate_and_export.py",
            "--config",
            str(missing_cfg),
            "--output-dir",
            str(tmp_path / "out_missing"),
            "--steps",
            "0",
            "--candidate-limit",
            "1",
            "--validation-bars",
            "2400",
            "--offline",
            "--json",
        ],
        timeout=30,
    )
    assert bad_proc.returncode != 0
    assert "not found" in bad_proc.stderr.lower() or missing_cfg.name in bad_proc.stderr

    ok_proc = helpers.run_cli_subprocess(
        [
            "scripts/validate_and_export.py",
            "--output-dir",
            str(tmp_path / "out_default"),
            "--steps",
            "1",
            "--candidate-limit",
            "1",
            "--validation-bars",
            "2400",
            "--offline",
            "--json",
        ],
        timeout=60,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    payload = json.loads(ok_proc.stdout)
    assert payload["candidates_evaluated"] == 1
    assert "schema_hash" in payload
