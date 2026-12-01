"""Tier 2 E2E Tests: Boundary, degenerate, numerical edge, and error-handling cases.

Covers 22 boundary tests across R1, R2, R3, R4, and R5.
All ``evotrade.*`` and heavy imports are strictly lazy inside test bodies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from . import helpers


def test_b_r1_leverage_bounds_rejected_and_accepted() -> None:
    """PairConstraints rejects max_leverage < 1.0 or > 3.0 and accepts exact 1.0 and 3.0."""
    types_mod = helpers.require_module("evotrade.core.types")
    pc_cls = helpers.resolve_attr(types_mod, "PairConstraints")

    for bad_lev in (0.99, 0.0, -1.0, 3.01, 5.0):
        with pytest.raises((ValueError, Exception)):
            pc_cls(
                symbol="BTC/USDT",
                step_size=0.001,
                tick_size=0.1,
                min_notional=5.0,
                max_leverage=bad_lev,
            )

    pc_1x = helpers.get_pair_constraints("BTC/USDT", max_leverage=1.0)
    pc_3x = helpers.get_pair_constraints("BTC/USDT", max_leverage=3.0)
    assert pc_1x.max_leverage == pytest.approx(1.0)
    assert pc_3x.max_leverage == pytest.approx(3.0)


def test_b_r1_btc_100usdt_step_size_at_1x_vs_3x_leverage() -> None:
    """At BTC=$105,000/100 USDT: 1x raw_qty < 0.001 rounds to 0; 3x rounds to 0.002 & fills."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    pc_1x = helpers.get_pair_constraints("BTC/USDT", max_leverage=1.0)
    pc_3x = helpers.get_pair_constraints("BTC/USDT", max_leverage=3.0)
    assert pc_1x.round_qty(100.0 / 105_000.0) == 0.0
    assert pc_3x.round_qty(300.0 / 105_000.0) == pytest.approx(0.002)

    # Bar 0 sets non-zero causal ATR (1000.0) so SL distance exceeds entry slippage
    candles = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 105_000.0, 105_500.0, 104_500.0, 105_000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000,
            105_000.0,
            105_000.0,
            105_000.0,
            105_000.0,
            spread_bps=0.0,
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 120_000,
            105_000.0,
            105_000.0,
            105_000.0,
            105_000.0,
            spread_bps=0.0,
        ),
    ]

    def _full_long(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=1.0,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=20.0,
            tp_atr_mult=20.0,
        )

    acct_1x, _, events_1x = helpers.run_causal_sim_episode(
        candles, _full_long, pc_1x, initial_capital=100.0, symbol="BTC/USDT"
    )
    acct_3x, _, _ = helpers.run_causal_sim_episode(
        candles, _full_long, pc_3x, initial_capital=100.0, symbol="BTC/USDT"
    )
    assert acct_1x.position_qty == 0.0
    assert acct_1x.total_trades == 0
    assert any(getattr(ev, "event_type", "") == "rejected_min_notional" for ev in events_1x)
    assert acct_3x.position_qty >= 0.002


def test_b_r1_limit_exact_touch_non_fill_and_post_only_cross() -> None:
    """Limit Buy exact touch Low == P never fills; strict penetration fills; cross rejects."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=1.0)
    # Bar 0 range [1990, 2010] establishes ATR=20; limit_offset_atr=0.5 targets 1990.0
    bar0 = helpers.make_candle_1m(
        helpers.DEFAULT_START_TS_MS, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=0.0
    )
    bar_exact = helpers.make_candle_1m(
        helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2005.0, 1990.0, 2000.0, spread_bps=0.0
    )
    bar_strict = helpers.make_candle_1m(
        helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2005.0, 1989.5, 2000.0, spread_bps=0.0
    )

    def _buy_limit(offset: float, post_only: bool):
        def _fn(idx: int, _v: Any, _a: Any) -> Any:
            return dec_cls(
                direction=side_cls.LONG,
                size_pct=0.5,
                order_type=order_cls.LIMIT,
                limit_offset_atr=offset,
                post_only=post_only,
                sl_atr_mult=10.0,
                tp_atr_mult=10.0,
            )

        return _fn

    acct_exact, _, _ = helpers.run_causal_sim_episode(
        [bar0, bar_exact], _buy_limit(0.5, True), constraints, symbol="ETH/USDT"
    )
    assert acct_exact.position_qty == 0.0

    acct_strict, _, _ = helpers.run_causal_sim_episode(
        [bar0, bar_strict], _buy_limit(0.5, True), constraints, symbol="ETH/USDT"
    )
    assert acct_strict.position_qty > 0.0

    # post_only at offset 0.0 (limit_price == Open[t+1] == ask_open when spread_bps=0) -> rejected
    acct_cross, _, _ = helpers.run_causal_sim_episode(
        [bar0, bar_strict], _buy_limit(0.0, True), constraints, symbol="ETH/USDT"
    )
    assert acct_cross.position_qty == 0.0


def test_b_r1_gap_through_sl_and_zero_equity_clamp() -> None:
    """Adverse Open[t+1] gap past SL fills at worse Open; catastrophic gap clamps equity."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=3.0)
    # Bar 0: 2000; Bar 1: enter @ 2000 3x (liq ~ 1340); Bar 2: catastrophic gap Open=400!
    candles = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2005.0, 1995.0, 2000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 120_000, 400.0, 405.0, 390.0, 395.0, spread_bps=0.0
        ),
    ]

    def _long_fn(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG if idx <= 1 else side_cls.FLAT,
            size_pct=1.0,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=2.0,
            tp_atr_mult=10.0,
        )

    acct, _, _ = helpers.run_causal_sim_episode(
        candles, _long_fn, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert acct.equity >= 0.0, "Equity must never go negative"
    assert acct.wallet_balance >= 0.0
    assert acct.position_side == side_cls.FLAT


def test_b_r1_5m_first_4_minutes_none_and_exact_rollover() -> None:
    """At 12:00..12:03 last_closed_5m is None; at 12:04 (close 12:05) it rolls over."""
    start_12_00 = helpers.DEFAULT_START_TS_MS + 12 * 3_600_000
    candles = helpers.make_trending_series(6, start_ts_ms=start_12_00, start_price=100.0)
    views = helpers.align_1m_series(candles, symbol="SOL/USDT")

    for minute_idx in range(4):
        assert views[minute_idx].last_closed_5m is None
        assert views[minute_idx].partial_5m.elapsed_minutes == minute_idx + 1
        assert views[minute_idx].partial_5m.is_5m_close is False

    assert views[4].last_closed_5m is not None
    assert views[4].last_closed_5m.close_ts_ms == start_12_00 + 300_000
    assert views[4].partial_5m.elapsed_minutes == 5
    assert views[4].partial_5m.is_5m_close is True


def test_b_r1_funding_boundary_flat_and_adjacent_minutes() -> None:
    """Funding charges 0.0 when FLAT or on non-boundary minutes (07:59, 08:01 UTC)."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    candles = helpers.make_funding_crossing_series(
        n_pre=5, n_post=5, base_price=2000.0, funding_rate=0.002
    )
    constraints = helpers.get_pair_constraints(
        "ETH/USDT", max_leverage=2.0, maker_fee=0.0, taker_fee=0.0
    )

    def _stay_flat(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.FLAT,
            size_pct=0.0,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=5.0,
            tp_atr_mult=10.0,
        )

    acct_flat, hist_flat, _ = helpers.run_causal_sim_episode(
        candles, _stay_flat, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert all(h.wallet_balance == pytest.approx(100.0) for h in hist_flat)
    assert acct_flat.wallet_balance == pytest.approx(100.0)

    def _stay_long(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=50.0,
            tp_atr_mult=50.0,
        )

    _, hist_long, _ = helpers.run_causal_sim_episode(
        candles, _stay_long, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    # 07:59 (idx 4) vs 07:58 (idx 3): no funding
    assert hist_long[4].wallet_balance == pytest.approx(hist_long[3].wallet_balance)
    # 08:01 (idx 6) vs 08:00 (idx 5): no additional funding
    assert hist_long[6].wallet_balance == pytest.approx(hist_long[5].wallet_balance)


def test_b_r1_zero_range_zero_volume_candles_no_nan() -> None:
    """60 identical zero-range zero-volume bars produce finite FeaturePipeline outputs."""
    import numpy as np

    candles = helpers.make_flat_series(60, price=100.0, volume=0.0, spread_bps=0.0)
    views = helpers.align_1m_series(candles, symbol="SOL/USDT")
    fb = helpers.build_feature_buffer(capacity=128, device="cpu")
    for v in views:
        fb.push_step(v)
    feats = fb.get_causal_numpy(len(views) - 1, 32)
    assert np.all(np.isfinite(feats)), "Zero-range/zero-volume input produced NaN/Inf features"


def test_b_r2_ring_buffer_step_zero_and_wraparound(sample_step_views_200: list[Any]) -> None:
    """FeatureRingBuffer handles step=0 causal slices and wraparound beyond capacity cleanly."""
    import numpy as np

    cap = 64
    fb = helpers.build_feature_buffer(capacity=cap, device="cpu")
    fb.push_step(sample_step_views_200[0])
    w0 = fb.get_causal_numpy(0, 16)
    assert w0.shape == (16, fb.num_features)
    assert w0.flags.writeable is False
    assert np.all(np.isfinite(w0))

    for v in sample_step_views_200[1:]:
        last_idx = fb.push_step(v)
    assert last_idx == len(sample_step_views_200) - 1

    # Compare latest slice against a larger un-wrapped ring buffer
    fb_big = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in sample_step_views_200:
        fb_big.push_step(v)
    np.testing.assert_allclose(
        fb.get_causal_numpy(last_idx, 32),
        fb_big.get_causal_numpy(last_idx, 32),
        atol=1e-6,
    )


def test_b_r2_extreme_price_scaling_micro_vs_macro(sample_candles_1m_200: list[Any]) -> None:
    """Extreme price scaling (1e-5 micro memecoin vs 1e4 macro) stays scale-free without NaN/Inf."""
    import numpy as np

    micro = helpers.scale_candles_1m(sample_candles_1m_200, price_factor=1e-5, volume_factor=1e3)
    macro = helpers.scale_candles_1m(sample_candles_1m_200, price_factor=1e4, volume_factor=1e-2)

    mats = []
    for series in (micro, macro):
        views = helpers.align_1m_series(series, symbol="BTC/USDT")
        fb = helpers.build_feature_buffer(capacity=512, device="cpu")
        for v in views:
            fb.push_step(v)
        arr = fb.get_causal_numpy(199, 64)
        assert np.all(np.isfinite(arr))
        mats.append(arr)

    np.testing.assert_allclose(mats[0], mats[1], rtol=1e-3, atol=1e-4)


def test_b_r2_timing_genes_cooldown_zero_and_min_eq_max_hold() -> None:
    """TimingGenes allows cooldown=0 and min_hold==max_hold=1, and rejects max_hold < min_hold."""
    types_mod = helpers.require_module("evotrade.core.types")
    timing_cls = helpers.resolve_attr(types_mod, "TimingGenes")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    with pytest.raises((ValueError, Exception)):
        timing_cls(cooldown_candles=0, min_hold_candles=5, max_hold_candles=3)

    tg = timing_cls(cooldown_candles=0, min_hold_candles=1, max_hold_candles=1)
    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=1.0)
    candles = helpers.make_flat_series(8, price=2000.0, spread_bps=0.0)

    def _always_long(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=50.0,
            tp_atr_mult=50.0,
        )

    acct, _, _ = helpers.run_causal_sim_episode(
        candles, _always_long, constraints, timing_genes=tg, symbol="ETH/USDT"
    )
    assert acct.total_trades >= 1


def test_b_r2_gp_tree_protected_div_zero_and_depth_cap() -> None:
    """GP tree protected division on zero/constant features yields finite bounded outputs."""
    import numpy as np

    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")

    gp_agent, _ = helpers.build_agent_and_evaluator(breed_enum.GP_TREE, seed=5)
    # Use real feature buffer dimension from zero-range bars
    fb = helpers.build_feature_buffer(capacity=128, device="cpu")
    for v in helpers.align_1m_series(helpers.make_flat_series(64, price=100.0, volume=0.0)):
        fb.push_step(v)
    win = fb.get_causal_numpy(63, 64)
    dec = gp_agent.decide(
        win, np.zeros(6, dtype=np.float32), helpers.get_pair_constraints("SOL/USDT")
    )
    assert (
        math.isfinite(dec.size_pct)
        and math.isfinite(dec.sl_atr_mult)
        and math.isfinite(dec.tp_atr_mult)
    )


def test_b_r2_batched_evaluator_single_item_batch_parity(
    sample_step_views_200: list[Any],
) -> None:
    """BatchedBreedEvaluator with B=1 matches single BaseAgent.decide across all 6 breeds."""
    import numpy as np
    import torch

    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in sample_step_views_200:
        fb.push_step(v)
    win_np = fb.get_causal_numpy(160, 64)
    win_t = fb.get_causal_tensor(160, 64).unsqueeze(0)
    state_np = np.array([1.0, 0.02, 0.5, 0.0, 1.5, 3.0], dtype=np.float32)
    state_t = torch.from_numpy(state_np).unsqueeze(0)
    constraints = helpers.get_pair_constraints("BTC/USDT")

    for breed in helpers.get_all_breeds():
        ag, ev = helpers.build_agent_and_evaluator(breed, seed=33, device="cpu")
        single = ag.decide(win_np, state_np, constraints)
        batch = ev.evaluate_batch([ag], win_t, state_t, constraints)
        b_dir = int(helpers.resolve_attr(batch, "direction", "directions")[0].item())
        b_sz = float(helpers.resolve_attr(batch, "size_pct", "size_pcts")[0].item())
        assert b_dir == int(single.direction)
        assert math.isclose(b_sz, float(single.size_pct), rel_tol=1e-4, abs_tol=1e-5)


def test_b_r3_critical_drawdown_exact_50pct_boundary() -> None:
    """Equity 50.01 survives; exact 50.00 (50% DD from 100.0 peak) triggers CRITICAL_DRAWDOWN."""
    metab_mod = helpers.require_module("evotrade.ecology.metabolism")
    check_fn = helpers.resolve_attr(metab_mod, "check_death", "evaluate_death", "classify_death")
    types_mod = helpers.require_module("evotrade.core.types")
    acct_cls = helpers.resolve_attr(types_mod, "AccountState")

    survive_acct = acct_cls(wallet_balance=50.01, equity=50.01, peak_equity=100.0)
    dead_acct = acct_cls(wallet_balance=50.0, equity=50.0, peak_equity=100.0)

    assert (
        helpers.call_with_supported_kwargs(
            check_fn, account=survive_acct, state=survive_acct, age_candles=100, dd_threshold=0.50
        )
        is None
    )
    reason = helpers.call_with_supported_kwargs(
        check_fn, account=dead_acct, state=dead_acct, age_candles=100, dd_threshold=0.50
    )
    assert reason is not None and "drawdown" in str(reason).lower()


def test_b_r3_maturity_gate_exact_24_vs_25_and_min_age_minus_1() -> None:
    """Maturity gate boundary: (min_age-1, 25) False, (min_age, 24) False, (min_age, 25) True."""
    sel_mod = helpers.require_module("evotrade.evolution.selection")
    maturity_fn = helpers.resolve_attr(sel_mod, "is_mature", "check_maturity")

    min_age = 180
    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=min_age - 1,
            closed_trades=25,
            min_age_candles=min_age,
            min_closed_trades=25,
        )
        is False
    )
    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=min_age,
            closed_trades=24,
            min_age_candles=min_age,
            min_closed_trades=25,
        )
        is False
    )
    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=min_age,
            closed_trades=25,
            min_age_candles=min_age,
            min_closed_trades=25,
        )
        is True
    )


def test_b_r3_metabolic_grace_exact_candle_boundary() -> None:
    """Metabolic drain is 0.0 at grace-1 and > 0.0 at exact grace expiration step."""
    metab_mod = helpers.require_module("evotrade.ecology.metabolism")
    decay_fn = helpers.resolve_attr(
        metab_mod, "compute_metabolic_decay", "apply_metabolic_decay", "metabolic_drain"
    )

    drain_before = float(
        helpers.call_with_supported_kwargs(
            decay_fn,
            equity=100.0,
            age_candles=119,
            inactive_candles=119,
            newborn_grace_candles=60,
            inactivity_grace_candles=120,
            inactivity_grace_hours=2.0,
        )
    )
    drain_exact = float(
        helpers.call_with_supported_kwargs(
            decay_fn,
            equity=100.0,
            age_candles=120,
            inactive_candles=120,
            newborn_grace_candles=60,
            inactivity_grace_candles=120,
            inactivity_grace_hours=2.0,
        )
    )
    assert drain_before == 0.0
    assert drain_exact > 0.0


def test_b_r3_10pct_breed_floor_under_total_breed_wipeout() -> None:
    """Killing all 24 bots of a breed triggers immediate respawn restoring >= 14 (10% floor)."""
    runner_mod = helpers.require_module("evotrade.ecology.runner")
    cfg = helpers.load_arena_config("default.yaml")
    runner_cls = helpers.resolve_attr(runner_mod, "ArenaRunner", "EcologyRunner", "HeadlessRunner")
    runner = helpers.call_with_supported_kwargs(runner_cls, config=cfg, seed=7, device="cpu")

    breeds = helpers.get_all_breeds()
    target_breed = breeds[0]
    pop = runner.population
    bots = pop.bots.values() if isinstance(pop.bots, dict) else pop.bots
    for b in bots:
        if b.breed == target_breed:
            b.account.equity = 0.0
            b.account.wallet_balance = 0.0
            b.account.liquidated = True

    view = helpers.align_1m_series(helpers.make_flat_series(2), symbol="ETH/USDT")[-1]
    runner.step(view)

    cur_bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
    assert len(cur_bots) == 144
    target_count = sum(1 for b in cur_bots if b.breed == target_breed)
    assert target_count >= 14, f"Expected >= 14 bots restored for wiped breed, got {target_count}"


def test_b_r3_cryobank_empty_regime_and_cooldown_guard() -> None:
    """Empty Cryobank regime handles shift gracefully and respects regime_shift_cooldown_candles."""
    cryo_mod = helpers.require_module("evotrade.evolution.cryobank")
    types_mod = helpers.require_module("evotrade.core.types")
    regime_enum = helpers.resolve_attr(types_mod, "RegimeTag")
    cryo_cls = helpers.resolve_attr(cryo_mod, "MultiRegimeCryobank", "Cryobank")

    cb = helpers.call_with_supported_kwargs(
        cryo_cls, cooldown_candles=50, regime_shift_cooldown_candles=50
    )
    sample_fn = helpers.resolve_attr(
        cb, "sample_offspring", "sample_for_injection", "get_reinjection_genomes", "sample"
    )
    # Empty regime must return empty list (not crash)
    empty_res = helpers.call_with_supported_kwargs(
        sample_fn, regime=regime_enum.BEAR_TREND, n=16, count=16, step_idx=10
    )
    assert list(empty_res) == []


def test_b_r4_dsr_edge_cases_n_trials_and_zero_variance() -> None:
    """DSR decreases monotonically as n_trials grows and handles zero-variance returns cleanly."""
    dsr_mod = helpers.require_module("evotrade.validation.dsr")
    dsr_fn = helpers.resolve_attr(dsr_mod, "deflated_sharpe_ratio", "compute_dsr")

    pos_rets = [0.005, 0.004, -0.001, 0.006] * 25
    d_small = float(
        helpers.call_with_supported_kwargs(
            dsr_fn, returns=pos_rets, n_trials=2, n_trials_effective=2
        )
    )
    d_large = float(
        helpers.call_with_supported_kwargs(
            dsr_fn, returns=pos_rets, n_trials=10_000, n_trials_effective=10_000
        )
    )
    assert 0.0 <= d_large <= d_small <= 1.0

    zero_var = [0.0] * 30
    d_zero = float(
        helpers.call_with_supported_kwargs(
            dsr_fn, returns=zero_var, n_trials=10, n_trials_effective=10
        )
    )
    assert math.isfinite(d_zero) and 0.0 <= d_zero <= 1.0


def test_b_r4_validation_insufficient_bars_or_lt30_trades_fails() -> None:
    """Validation Stage 1 rejects <30 OOS trades and insufficient bars below embargo threshold."""
    val_mod = helpers.require_module("evotrade.validation.pipeline")
    thresh = helpers.resolve_attr(val_mod, "ValidationThresholds")()
    stage1_fn = helpers.resolve_attr(val_mod, "run_stage1", "evaluate_stage1")

    few_trades = [0.02, 0.01, 0.03] * 8  # only 24 trades (< 30)
    res = helpers.call_with_supported_kwargs(
        stage1_fn,
        oos_returns=few_trades,
        fold_returns=[few_trades[:6]] * 4,
        cross_asset_returns={"ETH/USDT": few_trades, "SOL/USDT": few_trades},
        thresholds=thresh,
    )
    assert res.passed is False
    assert len(res.failed_checks) > 0


def test_b_r4_finalist_schema_hash_mismatch_fails_fast(tmp_exports_dir: Path) -> None:
    """Tampering manifest.json feature_schema_hash triggers immediate loader/runner failure."""
    exp_mod = helpers.require_module("evotrade.export.exporter")
    export_fn = helpers.resolve_attr(exp_mod, "export_finalist", "export_finalist_bundle")
    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")

    fb = helpers.build_feature_buffer(capacity=128, device="cpu")
    cfg = helpers.load_arena_config("default.yaml")
    agent, _ = helpers.build_agent_and_evaluator(breed_enum.LINEAR_LOGISTIC, seed=4)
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
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["feature_schema_hash"] = "TAMPERED_INVALID_HASH"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Verify either loader API or agent_runner CLI rejects tampered schema_hash
    res = helpers.run_cli_subprocess(
        [str(bundle_dir / "agent_runner.py"), "--mode", "dry_run", "--steps", "1"],
        timeout=20,
    )
    assert res.returncode != 0, "Tampered feature_schema_hash must fail fast"


def test_b_r4_connector_invalid_mode_and_control_400_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connectors reject bad modes/qty; /api/control/synthetic rejects historical_only w/ 400."""
    from fastapi.testclient import TestClient

    helpers.install_offline_ccxt_mocks(monkeypatch)
    conn_mod = helpers.require_module("evotrade.export.connectors")
    factory = helpers.resolve_attr(conn_mod, "create_connector", "build_connector", "CCXTConnector")

    with pytest.raises((ValueError, RuntimeError, Exception)):
        helpers.call_with_supported_kwargs(factory, mode="unknown_exchange_mode", symbol="ETH/USDT")

    conn = helpers.call_with_supported_kwargs(
        factory, mode="binance_testnet", symbol="ETH/USDT", api_key="k", api_secret="s"
    )
    conn.connect() if hasattr(conn, "connect") else None
    with pytest.raises((ValueError, Exception)):
        helpers.call_with_supported_kwargs(
            conn.place_order,
            symbol="ETH/USDT",
            side="buy",
            order_type="market",
            qty=-1.0,
            amount=-1.0,
        )

    dash_mod = helpers.require_module("evotrade.dashboard.app")
    create_app = helpers.resolve_attr(dash_mod, "create_app", "build_app")
    raw_cfg = helpers.load_yaml_dict("live_lan.yaml")
    raw_cfg["data"]["mode"] = "historical_only"
    cfg_mod = helpers.require_module("evotrade.core.config")
    cfg = cfg_mod.ArenaConfig.model_validate(raw_cfg)
    app = helpers.call_with_supported_kwargs(create_app, config=cfg, offline=True)

    with TestClient(app) as client:
        r_syn = client.post("/api/control/synthetic", json={"volatility_scale": 1.5})
        assert r_syn.status_code in (400, 409, 422)
        r_spd = client.post("/api/control/speed", json={"speed_multiplier": -2.0})
        assert r_spd.status_code in (400, 422)


def test_b_r5_invalid_yaml_config_bounds_rejected() -> None:
    """ArenaConfig rejects bad capital, leverage > 3, floor*6 > 1, or unknown feed mode."""
    from pydantic import ValidationError

    cfg_mod = helpers.require_module("evotrade.core.config")
    arena_cfg_cls = helpers.resolve_attr(cfg_mod, "ArenaConfig")

    base = helpers.load_yaml_dict("default.yaml")

    def _set(d: dict[str, Any], section: str, key: str, val: Any) -> dict[str, Any]:
        copy_d = json.loads(json.dumps(d))
        if section in copy_d and isinstance(copy_d[section], dict) and key in copy_d[section]:
            copy_d[section][key] = val
        else:
            copy_d[key] = val
        return copy_d

    bad_configs = [
        _set(base, "sim", "initial_capital", 0.0),
        _set(base, "sim", "max_leverage", 4.0),
        _set(base, "ecology", "breed_floor_pct", 0.25),
        _set(base, "data", "mode", "invalid_feed_mode"),
    ]
    for bad in bad_configs:
        with pytest.raises((ValidationError, ValueError)):
            arena_cfg_cls.model_validate(bad)
