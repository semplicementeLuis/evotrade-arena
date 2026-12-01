"""Pair constraints, leverage, 100 USDT liquidation, fees, slippage, and 8h funding tests."""

from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError
from tests.conftest import make_candle

from evotrade.core.config import ArenaConfig
from evotrade.core.types import AgentDecision, PairConstraints, PositionSide, TimingGenes
from evotrade.sim.constraints import (
    compute_liquidation_price,
    compute_order_qty,
    resolve_pair_constraints,
)
from evotrade.sim.engine import SimulatorEngine
from evotrade.sim.microstructure import (
    MicrostructureConfig,
    compute_slippage_rate,
    market_fill_price,
)


def test_pair_constraints_rounding_and_min_notional(
    btc_constraints: PairConstraints,
    eth_constraints: PairConstraints,
    sol_constraints: PairConstraints,
) -> None:
    assert btc_constraints.round_qty(0.00199) == 0.001
    assert btc_constraints.round_price(95_123.46) == 95_123.5
    assert eth_constraints.round_qty(0.0559) == 0.055
    assert eth_constraints.round_price(3_210.126) == 3_210.13
    assert sol_constraints.round_qty(1.239) == 1.23
    assert sol_constraints.round_price(190.1234) == 190.123

    assert not btc_constraints.is_valid_order(0.0, 100_000.0)
    assert not sol_constraints.is_valid_order(0.02, 100.0)  # $2 < $5 min_notional
    assert sol_constraints.is_valid_order(0.05, 100.0)  # $5 >= $5

    with pytest.raises(ValueError, match="max_leverage"):
        PairConstraints(symbol="BTC/USDT", step_size=0.001, tick_size=0.1, max_leverage=5.0)
    with pytest.raises(ValueError, match="max_leverage"):
        PairConstraints(symbol="BTC/USDT", step_size=0.001, tick_size=0.1, max_leverage=0.5)


def test_btc_100k_1x_vs_2x_step_size(btc_constraints: PairConstraints) -> None:
    """At BTC=$105,000 and 100 USDT: 1x floors below stepSize=0.001; 2x succeeds."""
    qty_1x = compute_order_qty(100.0, 1.0, 1.0, 105_000.0, 0.00055, btc_constraints)
    assert qty_1x == 0.0

    qty_2x = compute_order_qty(100.0, 2.0, 1.0, 105_000.0, 0.00055, btc_constraints)
    assert qty_2x == 0.001

    # Verify SimulatorEngine ignores 1x order cleanly without deducting fees
    c_1x = PairConstraints(
        symbol="BTC/USDT", step_size=0.001, tick_size=0.1, min_notional=5.0, max_leverage=1.0
    )
    sim = SimulatorEngine(c_1x, initial_capital=100.0, max_leverage=1.0)
    t0 = 1_736_924_400_000
    c0 = make_candle(t0, 105_000.0, 105_100.0, 104_900.0, 105_000.0)
    c1 = make_candle(t0 + 60_000, 105_000.0, 105_100.0, 104_900.0, 105_000.0)
    sim.seed_volatility(c0)
    rep = sim.step(
        AgentDecision(direction=PositionSide.LONG, size_pct=1.0),
        TimingGenes(),
        c0.close,
        c1,
        step_idx=1,
    )
    assert [e.event_type for e in rep.events] == ["rejected_min_notional"]
    assert sim.state.wallet_balance == 100.0
    assert sim.state.position_side == PositionSide.FLAT


def test_100_usdt_isolated_liquidation_math() -> None:
    """Verify closed-form liquidation prices and >= 0 clamping on gap-past-liquidation."""
    constraints = PairConstraints(
        symbol="TEST/USDT",
        step_size=0.01,
        tick_size=0.1,
        min_notional=5.0,
        max_leverage=3.0,
        maint_margin_rate=0.005,
        taker_fee=0.00055,
    )
    liq_long = compute_liquidation_price(PositionSide.LONG, 100.0, 3.0, 100.0, constraints)
    liq_short = compute_liquidation_price(PositionSide.SHORT, 100.0, 3.0, 100.0, constraints)
    assert liq_long is not None and liq_short is not None
    k = 0.005 + 0.00055
    assert abs(liq_long - (100.0 - 100.0 / 3.0) / (1.0 - k)) < 1e-12
    assert abs(liq_short - (100.0 + 100.0 / 3.0) / (1.0 + k)) < 1e-12

    # Gap-down past liquidation clamps equity and wallet_balance >= 0.0
    sim = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    t0 = 1_736_924_400_000
    c0 = make_candle(t0, 100.0, 101.0, 99.0, 100.0, spread_bps=0.0)
    sim.seed_volatility(c0)
    c1 = make_candle(t0 + 60_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    sim.step(
        AgentDecision(
            direction=PositionSide.LONG, size_pct=1.0, sl_atr_mult=40.0, tp_atr_mult=10.0
        ),
        TimingGenes(),
        c0.close,
        c1,
        step_idx=1,
    )
    # Huge gap open at 10.0 (way past ~67.0 liq_price)
    c2 = make_candle(t0 + 120_000, 10.0, 11.0, 9.0, 10.0, spread_bps=0.0)
    rep = sim.step(
        AgentDecision(direction=PositionSide.LONG, size_pct=1.0),
        TimingGenes(),
        c1.close,
        c2,
        step_idx=2,
    )
    assert rep.liquidated is True
    assert sim.state.wallet_balance == 0.0
    assert sim.state.equity == 0.0


def test_maker_taker_spread_slippage_math() -> None:
    """Verify exact Market fill price, volatility slippage, and 2x multiplier."""
    slip_1x = compute_slippage_rate(
        causal_atr_pct=0.01, base_slippage=0.0001, vol_slippage_k=0.05, multiplier=1.0
    )
    slip_2x = compute_slippage_rate(
        causal_atr_pct=0.01, base_slippage=0.0001, vol_slippage_k=0.05, multiplier=2.0
    )
    assert abs(slip_1x - 0.0006) < 1e-12
    assert abs(slip_2x - 0.0012) < 1e-12

    fill_long = market_fill_price(
        PositionSide.LONG, open_price=1000.0, spread_bps=4.0, slip_rate=slip_1x
    )
    # ask = 1000 * (1 + 0.0002) = 1000.2, then * (1 + 0.0006)
    assert abs(fill_long - 1000.2 * 1.0006) < 1e-10


def test_8h_funding_settlement_and_liq_update() -> None:
    """Long pays (-), Short receives (+) on 8h funding at 08:00:00Z, updating liq_price."""
    constraints = PairConstraints(
        symbol="TEST/USDT", step_size=0.01, tick_size=0.1, min_notional=5.0
    )
    micro = MicrostructureConfig(base_slippage=0.0, vol_slippage_k=0.0)
    t_0758 = 1_736_927_880_000  # 2025-01-15T07:58:00Z
    t_0759 = t_0758 + 60_000  # 07:59:00Z
    t_0800 = t_0759 + 60_000  # 08:00:00Z -> ts_ms % 28_800_000 == 0
    t_0801 = t_0800 + 60_000  # 08:01:00Z
    assert t_0800 % 28_800_000 == 0

    c0 = make_candle(t_0758, 100.0, 101.0, 99.0, 100.0, spread_bps=0.0)
    c1 = make_candle(t_0759, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    c2_fund = make_candle(t_0800, 100.0, 100.5, 99.5, 100.0, funding_rate=0.001, spread_bps=0.0)
    c3_nofund = make_candle(t_0801, 100.0, 100.5, 99.5, 100.0, funding_rate=0.001, spread_bps=0.0)

    sim_l = SimulatorEngine(
        constraints, initial_capital=100.0, max_leverage=3.0, micro_config=micro
    )
    sim_s = SimulatorEngine(
        constraints, initial_capital=100.0, max_leverage=3.0, micro_config=micro
    )
    sim_l.seed_volatility(c0)
    sim_s.seed_volatility(c0)

    dec_l = AgentDecision(
        direction=PositionSide.LONG, size_pct=0.5, sl_atr_mult=10.0, tp_atr_mult=10.0
    )
    dec_s = AgentDecision(
        direction=PositionSide.SHORT, size_pct=0.5, sl_atr_mult=10.0, tp_atr_mult=10.0
    )
    sim_l.step(dec_l, TimingGenes(), c0.close, c1, step_idx=1)
    sim_s.step(dec_s, TimingGenes(), c0.close, c1, step_idx=1)

    liq_l_before = sim_l.state.liq_price
    wb_l_before = sim_l.state.wallet_balance
    wb_s_before = sim_s.state.wallet_balance
    assert liq_l_before is not None

    rep_l = sim_l.step(dec_l, TimingGenes(), c1.close, c2_fund, step_idx=2)
    rep_s = sim_s.step(dec_s, TimingGenes(), c1.close, c2_fund, step_idx=2)

    expected_f = sim_l.state.position_qty * 100.0 * 0.001
    assert abs(rep_l.funding_applied + expected_f) < 1e-12
    assert abs(rep_s.funding_applied - expected_f) < 1e-12
    assert abs(sim_l.state.wallet_balance - (wb_l_before - expected_f)) < 1e-12
    assert abs(sim_s.state.wallet_balance - (wb_s_before + expected_f)) < 1e-12
    # Paying funding raises Long liquidation price
    assert sim_l.state.liq_price is not None and sim_l.state.liq_price > liq_l_before

    # 08:01:00Z does NOT settle funding even if funding_rate column is non-zero
    rep_l3 = sim_l.step(dec_l, TimingGenes(), c2_fund.close, c3_nofund, step_idx=3)
    assert rep_l3.funding_applied == 0.0


def test_agent_decision_rejects_nan_and_inf() -> None:
    """Reviewer minor fix: AgentDecision.__post_init__ rejects NaN and Inf on all floats."""
    nan = float("nan")
    inf = float("inf")
    with pytest.raises(ValueError, match="size_pct"):
        AgentDecision(direction=PositionSide.LONG, size_pct=nan)
    with pytest.raises(ValueError, match="limit_offset_atr"):
        AgentDecision(direction=PositionSide.LONG, size_pct=0.5, limit_offset_atr=nan)
    with pytest.raises(ValueError, match="limit_offset_atr"):
        AgentDecision(direction=PositionSide.LONG, size_pct=0.5, limit_offset_atr=inf)
    with pytest.raises(ValueError, match="sl_atr_mult"):
        AgentDecision(direction=PositionSide.LONG, size_pct=0.5, sl_atr_mult=nan)
    with pytest.raises(ValueError, match="sl_atr_mult"):
        AgentDecision(direction=PositionSide.LONG, size_pct=0.5, sl_atr_mult=inf)
    with pytest.raises(ValueError, match="tp_atr_mult"):
        AgentDecision(direction=PositionSide.LONG, size_pct=0.5, tp_atr_mult=nan)
    with pytest.raises(ValueError, match="tp_atr_mult"):
        AgentDecision(direction=PositionSide.LONG, size_pct=0.5, tp_atr_mult=inf)
    assert math.isfinite(AgentDecision(direction=PositionSide.FLAT, size_pct=0.0).sl_atr_mult)


def test_arena_config_from_json_and_pair_constraint_override() -> None:
    """Unchallenged area: ArenaConfig.from_json validation and PairConstraintOverride precedence."""
    payload = json.dumps(
        {
            "seed": 7,
            "sim": {
                "symbol": "BTC/USDT",
                "max_leverage": 2.5,
                "pair_overrides": {
                    "BTC/USDT": {
                        "step_size": 0.002,
                        "tick_size": 0.5,
                        "min_notional": 10.0,
                    }
                },
            },
            "data": {"symbol": "BTC/USDT"},
        }
    )
    cfg = ArenaConfig.from_json(payload)
    resolved = resolve_pair_constraints("BTC/USDT", cfg.sim)
    assert resolved.step_size == 0.002
    assert resolved.tick_size == 0.5
    assert resolved.min_notional == 10.0
    assert resolved.max_leverage == 2.5

    # Malformed JSON raises JSONDecodeError
    with pytest.raises(json.JSONDecodeError):
        ArenaConfig.from_json("{bad json")

    # Non-dict JSON root raises ValueError
    with pytest.raises(ValueError, match="JSON object"):
        ArenaConfig.from_json("[1, 2, 3]")

    # Unknown keys rejected by ConfigDict(extra="forbid")
    with pytest.raises(ValidationError):
        ArenaConfig.from_json('{"unknown_section": 1}')

    # Cross-section symbol mismatch rejected
    with pytest.raises(ValidationError, match="sim.symbol"):
        ArenaConfig.from_json('{"sim": {"symbol": "ETH/USDT"}, "data": {"symbol": "BTC/USDT"}}')
