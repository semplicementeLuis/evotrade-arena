"""Zero look-ahead, order execution, SL-before-TP, and timing gene tests (R1-01, R1-04)."""

from __future__ import annotations

import dataclasses

from tests.conftest import make_candle

from evotrade.core.types import (
    AgentDecision,
    OrderType,
    PairConstraints,
    PositionSide,
    TimingGenes,
)
from evotrade.sim.engine import SimulatorEngine
from evotrade.sim.microstructure import (
    MicrostructureConfig,
    compute_slippage_rate,
    half_spread_rate,
    market_fill_price,
)
from evotrade.sim.timeframe import TimeframeAligner


def test_future_candle_mutation_zero_lookahead(btc_constraints: PairConstraints) -> None:
    """Mutating bars > t yields bit-identical MarketStepView, ATR, and Open[t+1] execution."""
    base_ts = 1_736_924_400_000
    series_a = [
        make_candle(
            base_ts + i * 60_000,
            open_=50_000.0 + i * 5.0,
            high=50_030.0 + i * 5.0,
            low=49_970.0 + i * 5.0,
            close=50_010.0 + i * 5.0,
            volume=15.0 + i * 0.1,
        )
        for i in range(40)
    ]
    t = 15
    series_b = list(series_a)
    for k in range(t + 1, len(series_b)):
        # Wildly mutate all future bars > t
        series_b[k] = make_candle(
            series_b[k].ts_ms,
            open_=99_999.0 + k * 100.0,
            high=150_000.0 + k * 100.0,
            low=1_000.0,
            close=120_000.0,
            volume=9_999.0,
            spread_bps=50.0,
        )

    align_a = TimeframeAligner()
    align_b = TimeframeAligner()
    sim_a = SimulatorEngine(btc_constraints, initial_capital=100.0, max_leverage=3.0)
    sim_b = SimulatorEngine(btc_constraints, initial_capital=100.0, max_leverage=3.0)
    sim_a.seed_volatility(series_a[0])
    sim_b.seed_volatility(series_b[0])

    timing = TimingGenes(cooldown_candles=0, min_hold_candles=1, max_hold_candles=50)
    dec_flat = AgentDecision(direction=PositionSide.FLAT, size_pct=0.0)
    dec_long = AgentDecision(direction=PositionSide.LONG, size_pct=0.8, order_type=OrderType.MARKET)

    for step in range(t):
        view_a = align_a.push(series_a[step])
        view_b = align_b.push(series_b[step])
        assert view_a == view_b
        rep_a = sim_a.step(
            dec_flat, timing, series_a[step].close, series_a[step + 1], step_idx=step + 1
        )
        rep_b = sim_b.step(
            dec_flat, timing, series_b[step].close, series_b[step + 1], step_idx=step + 1
        )
        assert rep_a == rep_b
        assert sim_a.causal_atr == sim_b.causal_atr
        assert sim_a.causal_atr_pct == sim_b.causal_atr_pct

    # Also verify Open[t+1] execution uses ATR[t], NOT ATR[t+1]:
    # Compare series_a against series_c where bar t+1 has identical open=50_085, spread=2.0,
    # but huge high/low range at t+1 (which should NOT affect ATR[t] or Open[t+1] slippage!).
    series_c = list(series_a)
    c_t1 = series_a[t + 1]
    series_c[t + 1] = make_candle(
        c_t1.ts_ms,
        open_=c_t1.open,
        high=c_t1.open + 5_000.0,
        low=c_t1.open - 5_000.0,
        close=c_t1.close,
        volume=c_t1.volume,
        spread_bps=c_t1.spread_bps,
    )
    sim_c = SimulatorEngine(btc_constraints, initial_capital=100.0, max_leverage=3.0)
    sim_c.seed_volatility(series_c[0])
    for step in range(t):
        sim_c.step(dec_flat, timing, series_c[step].close, series_c[step + 1], step_idx=step + 1)

    atr_before = sim_a.causal_atr_pct
    assert atr_before == sim_c.causal_atr_pct

    rep_open_a = sim_a.step(dec_long, timing, series_a[t].close, series_a[t + 1], step_idx=t + 1)
    rep_open_c = sim_c.step(dec_long, timing, series_c[t].close, series_c[t + 1], step_idx=t + 1)
    open_ev_a = [e for e in rep_open_a.events if e.event_type == "open"][0]
    open_ev_c = [e for e in rep_open_c.events if e.event_type == "open"][0]
    assert open_ev_a.price == open_ev_c.price
    assert open_ev_a.qty == open_ev_c.qty
    # After t+1 closes, ATR[t+1] diverges because t+1's high/low differed
    assert sim_a.causal_atr != sim_c.causal_atr


def test_sl_beats_tp_on_same_bar_overlap_long_and_short() -> None:
    """When [Low[t+1], High[t+1]] touches both SL and TP, Stop-Loss ALWAYS wins."""
    constraints = PairConstraints(
        symbol="TEST/USDT", step_size=0.01, tick_size=0.1, min_notional=5.0
    )
    micro = MicrostructureConfig(base_slippage=0.0001, vol_slippage_k=0.05)
    timing = TimingGenes(cooldown_candles=0, min_hold_candles=1, max_hold_candles=50)
    t0 = 1_736_924_400_000

    # --- LONG case ---
    sim_long = SimulatorEngine(
        constraints, initial_capital=100.0, max_leverage=3.0, micro_config=micro
    )
    c0 = make_candle(t0, 100.0, 101.0, 99.0, 100.0, spread_bps=0.0)  # ATR = 2.0
    sim_long.seed_volatility(c0)
    # Open Long at Open[t=1] = 100.0 with SL = 1*ATR (~98.0), TP = 1*ATR (~102.0)
    c1 = make_candle(t0 + 60_000, 100.0, 100.2, 99.8, 100.0, spread_bps=0.0)
    dec_long = AgentDecision(
        direction=PositionSide.LONG,
        size_pct=0.5,
        order_type=OrderType.MARKET,
        sl_atr_mult=1.0,
        tp_atr_mult=1.0,
    )
    sim_long.step(dec_long, timing, c0.close, c1, step_idx=1)
    assert sim_long.state.position_side == PositionSide.LONG
    sl_px = sim_long.state.sl_price
    tp_px = sim_long.state.tp_price
    assert sl_px is not None and tp_px is not None

    # Bar 2 touches BOTH SL and TP
    c2 = make_candle(t0 + 120_000, 100.0, tp_px + 5.0, sl_px - 5.0, tp_px + 4.0, spread_bps=0.0)
    rep_l = sim_long.step(
        AgentDecision(direction=PositionSide.LONG, size_pct=0.5), timing, c1.close, c2, step_idx=2
    )
    assert [e.event_type for e in rep_l.events] == ["sl"]
    assert sim_long.state.position_side == PositionSide.FLAT
    assert sim_long.state.wallet_balance < 100.0

    # --- SHORT case ---
    sim_short = SimulatorEngine(
        constraints, initial_capital=100.0, max_leverage=3.0, micro_config=micro
    )
    sim_short.seed_volatility(c0)
    dec_short = AgentDecision(
        direction=PositionSide.SHORT,
        size_pct=0.5,
        order_type=OrderType.MARKET,
        sl_atr_mult=1.0,
        tp_atr_mult=1.0,
    )
    sim_short.step(dec_short, timing, c0.close, c1, step_idx=1)
    assert sim_short.state.position_side == PositionSide.SHORT
    sl_s = sim_short.state.sl_price
    tp_s = sim_short.state.tp_price
    assert sl_s is not None and tp_s is not None

    c2_s = make_candle(t0 + 120_000, 100.0, sl_s + 5.0, tp_s - 5.0, tp_s - 4.0, spread_bps=0.0)
    rep_s = sim_short.step(
        AgentDecision(direction=PositionSide.SHORT, size_pct=0.5),
        timing,
        c1.close,
        c2_s,
        step_idx=2,
    )
    assert [e.event_type for e in rep_s.events] == ["sl"]
    assert sim_short.state.position_side == PositionSide.FLAT
    assert sim_short.state.wallet_balance < 100.0


def test_liquidation_beats_sl_and_tp_on_same_bar() -> None:
    """Hard Liquidation check runs BEFORE SL and TP on same-bar overlap."""
    constraints = PairConstraints(
        symbol="TEST/USDT", step_size=0.01, tick_size=0.1, min_notional=5.0
    )
    timing = TimingGenes()
    t0 = 1_736_924_400_000

    sim = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    c0 = make_candle(t0, 100.0, 105.0, 95.0, 100.0, spread_bps=0.0)  # ATR = 10.0
    sim.seed_volatility(c0)

    # Wide SL (5.0 * ATR = 50 -> SL=50.0) well below 3x liq_price (~67.0)
    c1 = make_candle(t0 + 60_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    dec = AgentDecision(
        direction=PositionSide.LONG,
        size_pct=1.0,
        order_type=OrderType.MARKET,
        sl_atr_mult=5.0,
        tp_atr_mult=2.0,
    )
    sim.step(dec, timing, c0.close, c1, step_idx=1)
    assert sim.state.liq_price is not None and sim.state.sl_price is not None
    assert sim.state.liq_price > sim.state.sl_price

    # Bar 2 crashes through liq_price, SL, and TP simultaneously
    c2 = make_candle(t0 + 120_000, 100.0, 130.0, 40.0, 45.0, spread_bps=0.0)
    rep = sim.step(dec, timing, c1.close, c2, step_idx=2)
    assert [e.event_type for e in rep.events] == ["liquidation"]
    assert sim.state.liquidated is True
    assert sim.state.position_side == PositionSide.FLAT
    assert sim.state.equity >= 0.0
    assert sim.state.wallet_balance >= 0.0


def test_limit_strict_penetration_and_post_only() -> None:
    """Verify strict (< / >) penetration, equality non-fill, post_only rejection, and open cross."""
    constraints = PairConstraints(
        symbol="TEST/USDT", step_size=0.01, tick_size=0.1, min_notional=5.0, maker_fee=0.0002
    )
    timing = TimingGenes()
    t0 = 1_736_924_400_000
    c0 = make_candle(t0, 100.0, 101.0, 99.0, 100.0, spread_bps=2.0)  # ATR = 2.0

    # 1. Exact touch (low == limit_price) MUST NOT fill
    sim1 = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    sim1.seed_volatility(c0)
    dec_lim = AgentDecision(
        direction=PositionSide.LONG,
        size_pct=0.5,
        order_type=OrderType.LIMIT,
        limit_offset_atr=1.0,  # limit_price = 100 - 2 = 98.0
        post_only=True,
    )
    c1_touch = make_candle(t0 + 60_000, 100.0, 100.5, 98.0, 99.0, spread_bps=2.0)
    rep1 = sim1.step(dec_lim, timing, c0.close, c1_touch, step_idx=1)
    assert rep1.events == ()
    assert sim1.state.position_side == PositionSide.FLAT

    # 2. Strict penetration (low < limit_price) fills at limit_price with maker_fee
    sim1_pen = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    sim1_pen.seed_volatility(c0)
    c1_pen = make_candle(t0 + 60_000, 100.0, 100.5, 97.9, 99.0, spread_bps=2.0)
    rep2 = sim1_pen.step(dec_lim, timing, c0.close, c1_pen, step_idx=1)
    open_ev = [e for e in rep2.events if e.event_type == "open"][0]
    assert open_ev.price == 98.0
    assert open_ev.is_maker is True
    assert abs(open_ev.fee_paid - open_ev.qty * 98.0 * 0.0002) < 1e-12

    # 3. post_only=True crossing ask_open is rejected
    sim2 = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    sim2.seed_volatility(c0)
    dec_cross_po = AgentDecision(
        direction=PositionSide.LONG,
        size_pct=0.5,
        order_type=OrderType.LIMIT,
        limit_offset_atr=0.0,  # limit_price = 100.0 >= ask_open when open=99.0
        post_only=True,
    )
    c1_gap_dn = make_candle(t0 + 60_000, 99.0, 100.5, 98.5, 99.5, spread_bps=2.0)
    rep3 = sim2.step(dec_cross_po, timing, c0.close, c1_gap_dn, step_idx=1)
    assert [e.event_type for e in rep3.events] == ["rejected_limit"]
    assert sim2.state.position_side == PositionSide.FLAT

    # 4. post_only=False crossing ask_open fills immediately as Taker at Open[t+1]
    sim3 = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    sim3.seed_volatility(c0)
    dec_cross_taker = dataclasses.replace(dec_cross_po, post_only=False)
    rep4 = sim3.step(dec_cross_taker, timing, c0.close, c1_gap_dn, step_idx=1)
    open_taker = [e for e in rep4.events if e.event_type == "open"][0]
    assert open_taker.is_maker is False
    slip = compute_slippage_rate(sim3.causal_atr_pct)  # check expected fill
    _ = slip
    exp_slip = compute_slippage_rate(0.02)
    exp_px = market_fill_price(PositionSide.LONG, 99.0, 2.0, exp_slip)
    assert abs(open_taker.price - exp_px) < 1e-10
    assert abs(open_taker.fee_paid - open_taker.qty * exp_px * constraints.taker_fee) < 1e-12


def test_passive_limit_entry_skips_same_bar_tp_but_checks_sl() -> None:
    """Passive Limit entry skips same-bar TP (could precede fill), but checks SL."""
    constraints = PairConstraints(
        symbol="TEST/USDT", step_size=0.01, tick_size=0.1, min_notional=5.0
    )
    timing = TimingGenes()
    t0 = 1_736_924_400_000
    c0 = make_candle(t0, 100.0, 101.0, 99.0, 100.0, spread_bps=0.0)  # ATR = 2.0

    # Passive Long limit at 98.0, TP=1.0*ATR=100.0, SL=2.0*ATR=94.0
    # Bar 1 hits low=97.5 (fills limit) and high=103.0 (above TP=100.0), low > SL=94.0
    sim1 = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    sim1.seed_volatility(c0)
    dec = AgentDecision(
        direction=PositionSide.LONG,
        size_pct=0.5,
        order_type=OrderType.LIMIT,
        limit_offset_atr=1.0,
        post_only=True,
        sl_atr_mult=2.0,
        tp_atr_mult=1.0,
    )
    c1_tp = make_candle(t0 + 60_000, 100.0, 103.0, 97.5, 102.0, spread_bps=0.0)
    rep1 = sim1.step(dec, timing, c0.close, c1_tp, step_idx=1)
    assert [e.event_type for e in rep1.events] == ["open"]
    assert sim1.state.position_side == PositionSide.LONG

    # If same bar ALSO penetrates SL (low <= 94.0), SL MUST fire!
    sim2 = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0)
    sim2.seed_volatility(c0)
    c1_sl = make_candle(t0 + 60_000, 100.0, 103.0, 93.0, 95.0, spread_bps=0.0)
    rep2 = sim2.step(dec, timing, c0.close, c1_sl, step_idx=1)
    assert [e.event_type for e in rep2.events] == ["open", "sl"]
    assert sim2.state.position_side == PositionSide.FLAT


def test_flip_long_to_short_and_timing_genes() -> None:
    """Verify min_hold, max_hold forced exit, cooldown blocking, and direct Long->Short flip."""
    constraints = PairConstraints(
        symbol="TEST/USDT", step_size=0.01, tick_size=0.1, min_notional=5.0
    )
    timing = TimingGenes(cooldown_candles=2, min_hold_candles=2, max_hold_candles=3)
    t0 = 1_736_924_400_000
    c0 = make_candle(t0, 100.0, 101.0, 99.0, 100.0, spread_bps=0.0)

    sim = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=2.0)
    sim.seed_volatility(c0)

    dec_long = AgentDecision(
        direction=PositionSide.LONG, size_pct=0.5, sl_atr_mult=10.0, tp_atr_mult=10.0
    )
    dec_flat = AgentDecision(direction=PositionSide.FLAT, size_pct=0.0)
    dec_short = AgentDecision(
        direction=PositionSide.SHORT, size_pct=0.5, sl_atr_mult=10.0, tp_atr_mult=10.0
    )

    # Bar 1: Open Long (hold_candles becomes 1 after Mark-to-Market)
    c1 = make_candle(t0 + 60_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    sim.step(dec_long, timing, c0.close, c1, step_idx=1)
    assert sim.state.hold_candles == 1

    # Bar 2: Request FLAT, but hold_candles=1 < min_hold=2 -> stays LONG! (hold becomes 2)
    c2 = make_candle(t0 + 120_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    rep2 = sim.step(dec_flat, timing, c1.close, c2, step_idx=2)
    assert rep2.events == ()
    assert sim.state.position_side == PositionSide.LONG
    assert sim.state.hold_candles == 2

    # Bar 3: Direct flip Long -> Short allowed (hold_candles=2 >= min_hold=2)
    c3 = make_candle(t0 + 180_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    rep3 = sim.step(dec_short, timing, c2.close, c3, step_idx=3)
    assert [e.event_type for e in rep3.events] == ["close", "open"]
    assert sim.state.position_side == PositionSide.SHORT
    assert sim.state.hold_candles == 1

    # Bars 4 & 5: hold Short until hold_candles == max_hold_candles (3)
    c4 = make_candle(t0 + 240_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    sim.step(dec_short, timing, c3.close, c4, step_idx=4)
    c5 = make_candle(t0 + 300_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    sim.step(dec_short, timing, c4.close, c5, step_idx=5)
    assert sim.state.hold_candles == 3

    # Bar 6: Still requesting SHORT, but max_hold=3 forces Market close and starts cooldown=2
    c6 = make_candle(t0 + 360_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    rep6 = sim.step(dec_short, timing, c5.close, c6, step_idx=6)
    assert [e.event_type for e in rep6.events] == ["close"]
    assert sim.state.position_side == PositionSide.FLAT
    assert sim.state.cooldown_remaining == 2

    # Bar 7 & 8: Cooldown blocks new entries
    c7 = make_candle(t0 + 420_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    rep7 = sim.step(dec_long, timing, c6.close, c7, step_idx=7)
    assert rep7.events == ()
    assert sim.state.cooldown_remaining == 1

    c8 = make_candle(t0 + 480_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    rep8 = sim.step(dec_long, timing, c7.close, c8, step_idx=8)
    assert rep8.events == ()
    assert sim.state.cooldown_remaining == 0

    # Bar 9: Cooldown expired -> opens Long!
    c9 = make_candle(t0 + 540_000, 100.0, 100.5, 99.5, 100.0, spread_bps=0.0)
    rep9 = sim.step(dec_long, timing, c8.close, c9, step_idx=9)
    assert [e.event_type for e in rep9.events] == ["open"]
    assert sim.state.position_side == PositionSide.LONG
    _ = half_spread_rate(0.0)
