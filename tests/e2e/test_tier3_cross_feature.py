"""Tier 3 E2E Tests: Cross-Feature Pairwise Combination Suites (T3-01 .. T3-11).

All ``evotrade.*`` and heavy numerical/web imports are strictly lazy inside test bodies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from . import helpers


@pytest.mark.parametrize("feed_mode", ["hybrid", "historical_only", "synthetic_only"])
def test_t3_feeds_x_all_6_breeds_causality_and_parity(feed_mode: str, tmp_path: Path) -> None:
    """T3-01: Dual feeds x FeatureRingBuffer x all 6 breeds causality & single/batch parity."""
    import numpy as np
    import pandas as pd
    import torch

    rows = helpers.make_synthetic_ohlcv(180, seed=101, regime_sequence=["bull_trend", "sideways"])
    df_hist = pd.DataFrame(rows)
    parquet_path = helpers.write_parquet_fixture(
        tmp_path / "cache" / "btc_usdt_1m_sample.parquet", rows
    )

    feed_mod = helpers.require_module("evotrade.data.feed_manager")
    fm_cls = helpers.resolve_attr(
        feed_mod, "MarketDataFeed", "FeedManager", "DualDataFeed", "MarketFeedManager"
    )
    cfg = helpers.load_arena_config(
        "default.yaml",
        overrides={
            "data": {
                "mode": feed_mode,
                "cache_dir": str(tmp_path / "cache"),
                "fixture_path": str(parquet_path),
                "offline_fallback": True,
            }
        },
    )
    fm = fm_cls.from_config(cfg, historical_df=df_hist, seed=101)
    assert fm.mode == feed_mode

    steps = [fm.next_step() for _ in range(160)]
    if feed_mode == "historical_only":
        assert all(s.source_mode == "historical" for s in steps)
    elif feed_mode == "synthetic_only":
        assert all(s.source_mode == "synthetic" and s.regime_tag is not None for s in steps)
    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    for s in steps:
        assert s.last_closed_5m is None or s.last_closed_5m.close_ts_ms <= s.candle_1m.close_ts_ms
        fb.push_step(s)

    cutoff = 130
    win_np = fb.get_causal_numpy(cutoff, 64)
    assert win_np.flags.writeable is False
    assert np.all(np.isfinite(win_np))

    # Mutate steps > cutoff and assert causal slice + breed decisions remain bit-identical
    candles_orig = [s.candle_1m for s in steps]
    candles_mut = helpers.mutate_future_candles_1m(candles_orig, cutoff_idx=cutoff, seed=777)
    views_mut = helpers.align_1m_series(candles_mut, symbol="BTC/USDT", source_mode="synthetic")
    fb_mut = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in views_mut:
        fb_mut.push_step(v)
    win_mut = fb_mut.get_causal_numpy(cutoff, 64)
    np.testing.assert_array_equal(win_np, win_mut)

    constraints = helpers.get_pair_constraints("BTC/USDT")
    state_np = np.zeros(6, dtype=np.float32)
    win_t = fb.get_causal_tensor(cutoff, 64).unsqueeze(0).expand(4, -1, -1).contiguous()
    states_t = torch.zeros((4, 6), dtype=torch.float32)

    for breed in helpers.get_all_breeds():
        agents = []
        evaluator = None
        for idx in range(4):
            ag, ev = helpers.build_agent_and_evaluator(breed, seed=400 + idx, device="cpu")
            agents.append(ag)
            evaluator = ev
            assert ag.decide(win_np, state_np, constraints) == ag.decide(
                win_mut, state_np, constraints
            )

        batch = evaluator.evaluate_batch(agents, win_t, states_t, constraints)
        dirs = helpers.resolve_attr(batch, "direction", "directions").tolist()
        sizes = helpers.resolve_attr(batch, "size_pct", "size_pcts").tolist()
        for idx, ag in enumerate(agents):
            dec = ag.decide(win_np, state_np, constraints)
            assert int(dirs[idx]) == int(dec.direction)
            assert math.isclose(float(sizes[idx]), float(dec.size_pct), rel_tol=1e-4, abs_tol=1e-5)


@pytest.mark.parametrize("order_mode", ["market", "limit_passive", "limit_post_only_cross"])
def test_t3_breeds_x_order_types_x_timing_genes(order_mode: str) -> None:
    """T3-02: Order types (Market / Limit / Post-Only) x SL-before-TP x TimingGenes."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")
    timing_cls = helpers.resolve_attr(types_mod, "TimingGenes")

    tg = timing_cls(cooldown_candles=3, min_hold_candles=4, max_hold_candles=10)
    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=3.0)

    # Bar 0: range [1990, 2010] (ATR=20); Bar 1: dips to 1985 for passive limit;
    # Bar 2..5: steady; Bar 6: wide overlap bar [1850, 2200] touching BOTH SL and TP
    candles = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2002.0, 1985.0, 2000.0, spread_bps=0.0
        ),
    ]
    for i in range(2, 14):
        if i == 6:
            candles.append(
                helpers.make_candle_1m(
                    helpers.DEFAULT_START_TS_MS + i * 60_000,
                    2000.0,
                    2200.0,
                    1850.0,
                    2050.0,
                    spread_bps=0.0,
                )
            )
        else:
            candles.append(
                helpers.make_candle_1m(
                    helpers.DEFAULT_START_TS_MS + i * 60_000,
                    2000.0,
                    2003.0,
                    1997.0,
                    2000.0,
                    spread_bps=0.0,
                )
            )

    def _dec(idx: int, _v: Any, acct: Any) -> Any:
        # Attempt premature exit at idx=2 (blocked by min_hold=4)
        want_dir = side_cls.FLAT if idx == 2 else side_cls.LONG
        if order_mode == "market":
            ot = order_cls.MARKET
            off = 0.0
            po = False
        elif order_mode == "limit_passive":
            ot = order_cls.LIMIT
            off = 0.5
            po = True
        else:
            ot = order_cls.LIMIT
            off = 0.0
            po = True
        return dec_cls(
            direction=want_dir,
            size_pct=0.5,
            order_type=ot,
            limit_offset_atr=off,
            post_only=po,
            sl_atr_mult=2.0,
            tp_atr_mult=2.0,
        )

    acct, history, events = helpers.run_causal_sim_episode(
        candles, _dec, constraints, initial_capital=100.0, timing_genes=tg, symbol="ETH/USDT"
    )
    if order_mode == "limit_post_only_cross":
        assert all(h.position_qty == 0.0 for h in history)
    else:
        assert history[1].position_side == side_cls.LONG
        # Min hold=4 blocks voluntary FLAT request at idx=2
        assert history[2].position_side == side_cls.LONG
        # Overlap bar at idx=6 triggers SL before TP
        assert history[6].position_side == side_cls.FLAT
        assert history[6].equity < 100.0


@pytest.mark.parametrize("symbol", ["BTC/USDT", "ETH/USDT", "SOL/USDT"])
@pytest.mark.parametrize("leverage", [1.0, 3.0])
def test_t3_pair_constraints_x_microstructure_x_liquidation(symbol: str, leverage: float) -> None:
    """T3-03: PairConstraints x leverage x 8h UTC funding x hard liquidation."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints(symbol, max_leverage=leverage)
    base_p = 105_000.0 if symbol == "BTC/USDT" else (2000.0 if symbol == "ETH/USDT" else 150.0)
    candles = helpers.make_funding_crossing_series(
        n_pre=4, n_post=4, base_price=base_p, funding_rate=0.001
    )
    # Append catastrophic drop on final candle to test hard liquidation
    candles[-1] = helpers.make_candle_1m(
        candles[-1].ts_ms, base_p, base_p, base_p * 0.25, base_p * 0.30, funding_rate=0.0
    )

    def _dec(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=1.0,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=100.0,
            tp_atr_mult=100.0,
        )

    acct, history, _ = helpers.run_causal_sim_episode(
        candles, _dec, constraints, initial_capital=100.0, symbol=symbol
    )
    if symbol == "BTC/USDT" and leverage == 1.0:
        # 100 USDT / 105k = 0.00095 < 0.001 step_size -> skipped cleanly
        assert all(h.position_qty == 0.0 for h in history)
    else:
        assert history[3].position_qty > 0.0
        # Verify step_size compliance
        rem = history[3].position_qty % constraints.step_size
        assert min(rem, abs(constraints.step_size - rem)) < 1e-8
        assert history[3].position_qty * base_p >= constraints.min_notional
        # At 3x leverage, 75% crash liquidates position and clamps equity >= 0
        if leverage == 3.0:
            assert acct.liquidated is True
            assert acct.position_side == side_cls.FLAT
            assert acct.equity >= 0.0


def test_t3_ecology_144_pop_x_6_breeds_immutability_and_maturity(tmp_path: Path) -> None:
    """T3-04: 144-bot ecology x 6 breeds x living immutability x maturity >=25 trades."""
    runner_mod = helpers.require_module("evotrade.ecology.runner")
    cfg = helpers.load_arena_config(
        "default.yaml",
        overrides={
            "ecology": {
                "min_age_candles": 80,
                "min_closed_trades": 25,
                "newborn_grace_candles": 40,
                "inactivity_grace_hours": 1.0,
            }
        }
        if hasattr(helpers.load_arena_config("default.yaml"), "ecology")
        else None,
    )
    runner_cls = helpers.resolve_attr(runner_mod, "ArenaRunner", "EcologyRunner", "HeadlessRunner")
    runner = helpers.call_with_supported_kwargs(runner_cls, config=cfg, seed=505, device="cpu")

    rows = helpers.make_synthetic_ohlcv(
        350, seed=505, regime_sequence=["bull_trend", "high_vol_crash", "sideways"]
    )
    views = helpers.align_1m_series(helpers.candles_from_ohlcv_dicts(rows), symbol="ETH/USDT")
    breeds = helpers.get_all_breeds()
    hash_map: dict[str, str] = {}

    for v in views:
        runner.step(v)
        pop = runner.population
        cur_bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
        assert len(cur_bots) == 144
        for br in breeds:
            assert sum(1 for b in cur_bots if b.breed == br) >= 14
        for b in cur_bots:
            if b.bot_id in hash_map:
                assert b.genome_hash == hash_map[b.bot_id]
            else:
                hash_map[b.bot_id] = b.genome_hash

    # Verify mature leaderboard enforces closed_trades >= 25
    pop = runner.population
    if hasattr(pop, "get_leaderboard"):
        lb = helpers.call_with_supported_kwargs(pop.get_leaderboard, mature_only=True)
        for entry in lb:
            trades = getattr(entry, "closed_trades", None)
            if trades is None and isinstance(entry, dict):
                trades = entry.get("closed_trades")
            if trades is not None:
                assert int(trades) >= 25


def test_t3_cryobank_x_regime_shift_and_mortality_spike_x_genealogy() -> None:
    """T3-05: Cryobank regime archiving + 10-15% re-injection + acyclic genealogy tracking."""
    types_mod = helpers.require_module("evotrade.core.types")
    regime_enum = helpers.resolve_attr(types_mod, "RegimeTag")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    cryo_mod = helpers.require_module("evotrade.evolution.cryobank")
    runner_mod = helpers.require_module("evotrade.ecology.runner")

    cryo_cls = helpers.resolve_attr(cryo_mod, "MultiRegimeCryobank", "Cryobank")
    cb = helpers.call_with_supported_kwargs(
        cryo_cls,
        capacity_per_regime=24,
        reinjection_pct=0.12,
        cryobank_reinjection_pct=0.12,
        cooldown_candles=10,
        regime_shift_cooldown_candles=10,
    )
    archive_fn = helpers.resolve_attr(cb, "archive", "record", "add", "insert", "push", "store")
    sample_fn = helpers.resolve_attr(
        cb,
        "sample_offspring",
        "sample_for_injection",
        "get_reinjection_genomes",
        "reinject",
        "sample",
    )
    for r_i, reg in enumerate(regime_enum):
        ag, _ = helpers.build_agent_and_evaluator(breed_enum.RULE_SPECIALIST, seed=70 + r_i)
        helpers.call_with_supported_kwargs(
            archive_fn,
            regime=reg,
            regime_tag=reg,
            breed=breed_enum.RULE_SPECIALIST,
            genome=ag.export_genome(),
            fitness=2.0 + r_i * 0.2,
            bot_id=f"cb_{r_i}",
            generation=1,
            step_idx=r_i,
        )
    reinjected = list(
        helpers.call_with_supported_kwargs(
            sample_fn,
            regime=regime_enum.HIGH_VOL_CRASH,
            regime_tag=regime_enum.HIGH_VOL_CRASH,
            n=17,
            count=17,
            population_size=144,
            step_idx=30,
        )
    )
    assert 14 <= len(reinjected) <= 22

    cfg = helpers.load_arena_config(
        "default.yaml",
        overrides={
            "ecology": {
                "min_age_candles": 40,
                "min_closed_trades": 1,
                "regime_shift_cooldown_candles": 20,
            }
        },
    )
    runner_cls = helpers.resolve_attr(runner_mod, "ArenaRunner", "EcologyRunner", "HeadlessRunner")
    runner = helpers.call_with_supported_kwargs(runner_cls, config=cfg, seed=606, device="cpu")

    regimes = [
        regime_enum.BULL_TREND,
        regime_enum.HIGH_VOL_CRASH,
        regime_enum.SIDEWAYS,
        regime_enum.BEAR_TREND,
    ]
    rows = helpers.make_synthetic_ohlcv(240, seed=606, regime_sequence=[r.value for r in regimes])
    views = helpers.align_1m_series(helpers.candles_from_ohlcv_dicts(rows), symbol="ETH/USDT")
    for i, v in enumerate(views):
        if i == 100:
            pop = runner.population
            bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
            for b in bots[:24]:
                b.account.equity = 0.0
                b.account.wallet_balance = 0.0
                b.account.liquidated = True
        helpers.call_with_supported_kwargs(runner.step, v, regime_tag=regimes[min(3, i // 60)])

    cur_bots = list(
        runner.population.bots.values()
        if isinstance(runner.population.bots, dict)
        else runner.population.bots
    )
    assert len(cur_bots) == 144
    for br in helpers.get_all_breeds():
        assert sum(1 for b in cur_bots if b.breed == br) >= 14

    for b in cur_bots:
        assert isinstance(b.bot_id, str) and len(b.bot_id) > 0
        assert isinstance(b.parent_ids, (list, tuple))
        assert int(b.generation) >= 0
        assert b.bot_id not in b.parent_ids

    assert any(int(b.generation) >= 1 and len(b.parent_ids) >= 1 for b in cur_bots)
    tel = runner.get_telemetry() if hasattr(runner, "get_telemetry") else runner.snapshot()
    tel_dict = tel.model_dump() if hasattr(tel, "model_dump") else (
        tel if isinstance(tel, dict) else vars(tel)
    )
    tel_keys = {str(k).lower() for k in tel_dict}
    assert any(tok in k for k in tel_keys for tok in ("birth", "death", "mortality", "vital"))
    assert any(tok in k for k in tel_keys for tok in ("indicator", "genealogy", "lineage", "cryo"))


def test_t3_fitness_lcb_anti_gambling_x_maturity_x_validation_stage1() -> None:
    """T3-06: LCB anti-gambling fitness ranking aligns with Stage 1 OOS/WF/Cross-Asset gate."""
    fit_mod = helpers.require_module("evotrade.evolution.fitness")
    sel_mod = helpers.require_module("evotrade.evolution.selection")
    val_mod = helpers.require_module("evotrade.validation.pipeline")

    score_fn = helpers.resolve_attr(fit_mod, "compute_fitness", "score_fitness", "rolling_fitness")
    maturity_fn = helpers.resolve_attr(sel_mod, "is_mature", "check_maturity")
    stage1_fn = helpers.resolve_attr(val_mod, "run_stage1", "evaluate_stage1")
    thresh = helpers.resolve_attr(val_mod, "ValidationThresholds")()

    gambler_rets = [0.06, -0.05, 0.08, -0.06, 0.05] * 5  # 25 trades, huge DD
    consistent_rets = [0.007, 0.005, -0.001, 0.006] * 12  # 48 trades, low DD

    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=200,
            closed_trades=10,
            min_age_candles=120,
            min_closed_trades=25,
        )
        is False
    )
    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=200,
            closed_trades=48,
            min_age_candles=120,
            min_closed_trades=25,
        )
        is True
    )

    f_gambler = float(
        helpers.call_with_supported_kwargs(
            score_fn, trade_returns=gambler_rets, max_drawdown=0.45, closed_trades=25
        )
    )
    f_consistent = float(
        helpers.call_with_supported_kwargs(
            score_fn, trade_returns=consistent_rets, max_drawdown=0.06, closed_trades=48
        )
    )
    assert f_consistent > f_gambler

    s1_good = helpers.call_with_supported_kwargs(
        stage1_fn,
        oos_returns=consistent_rets,
        fold_returns=[consistent_rets[:12]] * 4,
        cross_asset_returns={"ETH/USDT": consistent_rets[:30], "SOL/USDT": consistent_rets[:30]},
        thresholds=thresh,
    )
    s1_bad = helpers.call_with_supported_kwargs(
        stage1_fn,
        oos_returns=gambler_rets,
        fold_returns=[gambler_rets[:6]] * 4,
        cross_asset_returns={"ETH/USDT": [-0.02] * 30, "SOL/USDT": [-0.02] * 30},
        thresholds=thresh,
    )
    assert s1_good.passed is True
    assert s1_bad.passed is False


def test_t3_validation_stage1_stage2_stage3_filtering_matrix() -> None:
    """T3-07: 3-Stage validation passes winner & rejects Cross-Asset, Latency, DSR defects."""
    val_mod = helpers.require_module("evotrade.validation.pipeline")
    thresh = helpers.resolve_attr(val_mod, "ValidationThresholds")()
    full_fn = helpers.resolve_attr(
        val_mod, "validate_candidate", "run_validation_pipeline", "evaluate_candidate"
    )

    good_rets = [0.009, 0.007, -0.002, 0.008, 0.006] * 24  # 120 trades
    weak_ca = [-0.015, 0.003, -0.012, 0.002] * 15
    bad_stress = [-0.008, 0.002, -0.007, 0.001] * 25

    # 1. Genuine winner
    r_win = helpers.call_with_supported_kwargs(
        full_fn,
        oos_returns=good_rets,
        fold_returns=[good_rets[:30]] * 4,
        cross_asset_returns={"ETH/USDT": good_rets[:40], "SOL/USDT": good_rets[:40]},
        stress_returns={
            "slippage_2x": good_rets,
            "fees_2x": good_rets,
            "latency_plus_1": good_rets,
        },
        n_trials=10,
        n_trials_effective=10,
        thresholds=thresh,
        seed=42,
    )
    assert r_win.passed is True

    # 2. Cross-asset overfit
    r_ca = helpers.call_with_supported_kwargs(
        full_fn,
        oos_returns=good_rets,
        fold_returns=[good_rets[:30]] * 4,
        cross_asset_returns={"ETH/USDT": weak_ca, "SOL/USDT": weak_ca},
        stress_returns={
            "slippage_2x": good_rets,
            "fees_2x": good_rets,
            "latency_plus_1": good_rets,
        },
        n_trials=10,
        n_trials_effective=10,
        thresholds=thresh,
        seed=42,
    )
    assert r_ca.passed is False

    # 3. Latency/slippage-fragile scalper
    r_stress = helpers.call_with_supported_kwargs(
        full_fn,
        oos_returns=good_rets,
        fold_returns=[good_rets[:30]] * 4,
        cross_asset_returns={"ETH/USDT": good_rets[:40], "SOL/USDT": good_rets[:40]},
        stress_returns={
            "slippage_2x": bad_stress,
            "fees_2x": bad_stress,
            "latency_plus_1": bad_stress,
        },
        n_trials=10,
        n_trials_effective=10,
        thresholds=thresh,
        seed=42,
    )
    assert r_stress.passed is False

    # 4. High-trial lucky DSR failure (marginal Sharpe with 10_000 trials)
    marginal_rets = [0.004, -0.0028, 0.0042, -0.0027] * 30
    r_dsr = helpers.call_with_supported_kwargs(
        full_fn,
        oos_returns=marginal_rets,
        fold_returns=[marginal_rets[:30]] * 4,
        cross_asset_returns={"ETH/USDT": marginal_rets[:40], "SOL/USDT": marginal_rets[:40]},
        stress_returns={
            "slippage_2x": marginal_rets,
            "fees_2x": marginal_rets,
            "latency_plus_1": marginal_rets,
        },
        n_trials=10_000,
        n_trials_effective=10_000,
        thresholds=thresh,
        seed=42,
    )
    assert r_dsr.passed is False


def test_t3_cross_asset_execution_stress_pair_constraints() -> None:
    """T3-08: 2x fees/slippage reduces equity & +1 latency delays fill across BTC/ETH/SOL."""
    types_mod = helpers.require_module("evotrade.core.types")
    micro_mod = helpers.require_module("evotrade.sim.microstructure")
    cfg_mod = helpers.require_module("evotrade.core.config")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")
    micro_cls = helpers.resolve_attr(micro_mod, "MicrostructureConfig")
    sim_cfg_cls = helpers.resolve_attr(cfg_mod, "SimConfig")

    # Verify SimConfig accepts latency_candles=1
    stress_sim_cfg = sim_cfg_cls(latency_candles=1)
    assert stress_sim_cfg.latency_candles == 1

    for sym, price in (("BTC/USDT", 50_000.0), ("ETH/USDT", 2000.0), ("SOL/USDT", 150.0)):
        candles = helpers.make_trending_series(
            20, start_price=price, step_ret=0.002, spread_bps=4.0
        )
        pc_base = helpers.get_pair_constraints(sym, max_leverage=2.0)
        pc_2x_fee = helpers.get_pair_constraints(
            sym,
            max_leverage=2.0,
            maker_fee=pc_base.maker_fee * 2.0,
            taker_fee=pc_base.taker_fee * 2.0,
        )

        def _dec(idx: int, _v: Any, _a: Any) -> Any:
            return dec_cls(
                direction=side_cls.LONG if idx < 12 else side_cls.FLAT,
                size_pct=0.5,
                order_type=order_cls.MARKET,
                limit_offset_atr=0.0,
                post_only=False,
                sl_atr_mult=20.0,
                tp_atr_mult=20.0,
            )

        acct_base, hist_base, _ = helpers.run_causal_sim_episode(
            candles, _dec, pc_base, symbol=sym
        )
        acct_2x_fee, _, _ = helpers.run_causal_sim_episode(
            candles, _dec, pc_2x_fee, symbol=sym
        )
        acct_2x_slip, hist_2x_slip, _ = helpers.run_causal_sim_episode(
            candles,
            _dec,
            pc_base,
            symbol=sym,
            micro_config=micro_cls(slippage_multiplier=2.0),
        )
        _, hist_lat1, _ = helpers.run_causal_sim_episode(
            candles,
            _dec,
            pc_base,
            symbol=sym,
            latency_candles=1,
        )
        assert acct_2x_fee.equity < acct_base.equity, f"2x fees should reduce equity for {sym}"
        assert hist_2x_slip[1].entry_price > hist_base[1].entry_price, (
            f"2x slippage should worsen entry fill price for {sym}"
        )
        assert acct_2x_slip.equity < acct_base.equity, (
            f"2x slippage should reduce equity for {sym}"
        )
        assert hist_base[1].position_qty > 0.0 and hist_lat1[1].position_qty == 0.0, (
            f"+1 candle latency must delay entry fill from bar 1 to bar 2 for {sym}"
        )
        assert hist_lat1[2].position_qty > 0.0
        assert hist_lat1[2].entry_price > hist_base[1].entry_price


@pytest.mark.parametrize(
    "paper_mode",
    ["dry_run", "binance_testnet", "binance_demo", "bybit_demo", "bybit_testnet"],
)
@pytest.mark.parametrize("breed_key", ["neural_neat", "rule_specialist"])
def test_t3_finalist_export_x_schema_hash_x_connectors(
    paper_mode: str,
    breed_key: str,
    tmp_exports_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3-09: Finalist bundle export x feature_schema_hash parity x 5 paper trading modes."""
    created = helpers.install_offline_ccxt_mocks(monkeypatch)
    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    breed = breed_enum(breed_key)

    fb = helpers.build_feature_buffer(capacity=256, device="cpu")
    cfg = helpers.load_arena_config("default.yaml")
    agent, _ = helpers.build_agent_and_evaluator(breed, seed=19)

    exp_mod = helpers.require_module("evotrade.export.exporter")
    export_fn = helpers.resolve_attr(exp_mod, "export_finalist", "export_finalist_bundle")
    bundle_dir = Path(
        helpers.call_with_supported_kwargs(
            export_fn,
            agent=agent,
            config=cfg,
            validation_report={"passed": True},
            output_dir=tmp_exports_dir,
            export_dir=tmp_exports_dir,
            schema_hash=fb.schema_hash,
        )
    )
    helpers.assert_valid_finalist_bundle(bundle_dir, expected_schema_hash=fb.schema_hash)

    # Verify tampered schema hash fails fast
    manifest_p = bundle_dir / "manifest.json"
    bad_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    bad_manifest["feature_schema_hash"] = "BROKEN_HASH"
    tampered_dir = tmp_exports_dir / f"tampered_{breed_key}_{paper_mode}"
    tampered_dir.mkdir(parents=True, exist_ok=True)
    for item in bundle_dir.iterdir():
        (tampered_dir / item.name).write_bytes(item.read_bytes())
    (tampered_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    res_bad = helpers.run_cli_subprocess(
        [str(tampered_dir / "agent_runner.py"), "--mode", "dry_run", "--steps", "1"],
        timeout=20,
    )
    assert res_bad.returncode != 0

    # Verify connector wiring for requested paper_mode
    if paper_mode == "dry_run":
        pt_mod = helpers.require_module("evotrade.export.paper_trader")
        pt_cls = helpers.resolve_attr(pt_mod, "PaperTrader", "FinalistPaperTrader")
        trader = helpers.call_with_supported_kwargs(
            pt_cls,
            agent=agent,
            mode="dry_run",
            symbol="ETH/USDT",
            constraints=helpers.get_pair_constraints("ETH/USDT"),
            initial_capital=100.0,
        )
        assert trader is not None
    else:
        conn_mod = helpers.require_module("evotrade.export.connectors")
        factory = helpers.resolve_attr(
            conn_mod, "create_connector", "build_connector", "CCXTConnector"
        )
        conn = helpers.call_with_supported_kwargs(
            factory, mode=paper_mode, symbol="ETH/USDT", api_key="k", api_secret="s"
        )
        conn.connect() if hasattr(conn, "connect") else None
        ex_key = "binanceusdm" if paper_mode.startswith("binance") else "bybit"
        ex = created[ex_key]
        if paper_mode.endswith("testnet"):
            assert ex.sandbox_mode_enabled is True and ex.demo_trading_enabled is False
        else:
            assert ex.demo_trading_enabled is True and ex.sandbox_mode_enabled is False


def test_t3_live_stream_controls_x_ecology_invariants() -> None:
    """T3-10: Live controls preserve living genome immutability & reject bad payloads."""
    from fastapi.testclient import TestClient

    dash_mod = helpers.require_module("evotrade.dashboard.app")
    create_app = helpers.resolve_attr(dash_mod, "create_app", "build_app")
    cfg = helpers.load_arena_config("live_lan.yaml")
    app = helpers.call_with_supported_kwargs(create_app, config=cfg, offline=True)

    def _extract_bot_hashes(state_json: dict[str, Any]) -> dict[str, str]:
        bots = state_json.get("bots") or state_json.get("leaderboard") or []
        if isinstance(bots, dict):
            bots = list(bots.values())
        return {
            str(b["bot_id"]): str(b["genome_hash"])
            for b in bots
            if isinstance(b, dict) and "bot_id" in b and "genome_hash" in b
        }

    with TestClient(app) as client:
        st_before = client.get("/api/state").json()
        assert isinstance(st_before, dict)
        hashes_before = _extract_bot_hashes(st_before)
        assert len(hashes_before) > 0, "Expected living bot genome hashes in /api/state"

        r_mut = client.post(
            "/api/control/mutation",
            json={"small_mutation_rate": 0.25, "large_mutation_rate": 0.08},
        )
        assert r_mut.status_code == 200
        r_syn = client.post("/api/control/synthetic", json={"volatility_scale": 1.3})
        assert r_syn.status_code == 200
        r_spd = client.post("/api/control/speed", json={"speed_multiplier": 2.0})
        assert r_spd.status_code == 200

        st_after = client.get("/api/state").json()
        assert isinstance(st_after, dict)
        hashes_after = _extract_bot_hashes(st_after)
        assert len(hashes_after) > 0
        for bot_id, g_hash in hashes_after.items():
            if bot_id in hashes_before:
                assert g_hash == hashes_before[bot_id], (
                    f"Living bot {bot_id} mutated genome_hash across /api/control/mutation!"
                )

        # Invalid control payloads must be rejected with 400/422
        assert client.post("/api/control/speed", json={"speed_multiplier": -1.0}).status_code in (
            400,
            422,
        )
        assert client.post(
            "/api/control/mutation", json={"small_mutation_rate": 2.5}
        ).status_code in (400, 422)
        assert client.post(
            "/api/control/synthetic", json={"volatility_scale": -0.5}
        ).status_code in (400, 422)


@pytest.mark.parametrize(
    "preset",
    ["default.yaml", "turbo_gpu.yaml", "live_lan.yaml", "synthetic_stress.yaml"],
)
def test_t3_config_yaml_json_overrides_x_feed_presets(preset: str, tmp_path: Path) -> None:
    """T3-11: All 4 YAML presets accept valid overrides into temp files safely."""
    from pydantic import ValidationError

    tmp_cfg_path = helpers.write_temp_config(
        tmp_path,
        preset,
        overrides={"seed": 12345} if "seed" in helpers.load_yaml_dict(preset) else {},
    )
    cfg = helpers.load_arena_config(tmp_cfg_path)
    assert cfg is not None

    cfg_mod = helpers.require_module("evotrade.core.config")
    arena_cfg_cls = helpers.resolve_attr(cfg_mod, "ArenaConfig")
    bad = helpers.load_yaml_dict(preset)
    if "sim" in bad and isinstance(bad["sim"], dict):
        bad["sim"]["max_leverage"] = 5.0
    else:
        bad["max_leverage"] = 5.0
    with pytest.raises((ValidationError, ValueError)):
        arena_cfg_cls.model_validate(bad)
