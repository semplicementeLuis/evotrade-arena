"""Single-vs-batched simulator parity (atol=1e-12) and SimulatorProtocol tests."""

from __future__ import annotations

import numpy as np
import torch

from evotrade.core.interfaces import SimulatorProtocol
from evotrade.core.rng import make_numpy_rng
from evotrade.core.types import (
    DEFAULT_PAIR_CONSTRAINTS,
    AccountState,
    AgentDecision,
    BatchedDecisions,
    Candle1m,
    Candle5m,
    MarketStepView,
    OrderType,
    PairConstraints,
    PartialCandle5m,
    PositionSide,
    TimingGenes,
)
from evotrade.sim.engine import BatchedSimulatorEngine, SimulatorEngine
from evotrade.sim.microstructure import MicrostructureConfig


def test_simulator_protocol_compliance(btc_constraints: PairConstraints) -> None:
    scalar = SimulatorEngine(btc_constraints)
    batched = BatchedSimulatorEngine(4, btc_constraints)
    assert isinstance(scalar, SimulatorProtocol)
    assert isinstance(batched, SimulatorProtocol)


def test_single_vs_batched_simulator_parity(
    sample_ohlcv_series: list[Candle1m],
) -> None:
    """16 diverse bots across 500 bars must match between scalar and batched at atol=1e-12."""
    constraints = PairConstraints(
        symbol="BTC/USDT",
        step_size=0.001,
        tick_size=0.1,
        min_notional=5.0,
        max_leverage=3.0,
    )
    micro = MicrostructureConfig(base_slippage=0.0001, vol_slippage_k=0.05)
    B = 16
    rng = make_numpy_rng(999, "parity")

    scalars = [
        SimulatorEngine(constraints, initial_capital=100.0, max_leverage=3.0, micro_config=micro)
        for _ in range(B)
    ]
    batched = BatchedSimulatorEngine(
        batch_size=B,
        constraints=constraints,
        initial_capital=100.0,
        max_leverage=3.0,
        micro_config=micro,
    )

    c0 = sample_ohlcv_series[0]
    for s in scalars:
        s.seed_volatility(c0)
    batched.seed_volatility(c0)

    timings = [
        TimingGenes(
            cooldown_candles=int(rng.integers(0, 4)),
            min_hold_candles=int(rng.integers(1, 5)),
            max_hold_candles=int(rng.integers(8, 35)),
        )
        for _ in range(B)
    ]

    for step in range(500):
        prev_c = sample_ohlcv_series[step]
        next_c = sample_ohlcv_series[step + 1]

        # Test M3 hooks mid-run: reset_slots and apply_metabolic_drain
        if step == 200:
            reset_ids = [2, 7]
            for idx in reset_ids:
                scalars[idx]._state = scalars[idx].initial_account()
            batched.reset_slots(reset_ids)
        if step == 300:
            drains = rng.uniform(0.0, 0.5, size=B)
            for idx in range(B):
                if not scalars[idx].state.liquidated:
                    scalars[idx].state.wallet_balance = max(
                        0.0, scalars[idx].state.wallet_balance - float(drains[idx])
                    )
                    if scalars[idx].state.position_side == PositionSide.FLAT:
                        scalars[idx].state.equity = scalars[idx].state.wallet_balance
                    else:
                        from evotrade.sim.constraints import compute_liquidation_price

                        scalars[idx].state.liq_price = compute_liquidation_price(
                            scalars[idx].state.position_side,
                            scalars[idx].state.entry_price,
                            scalars[idx].state.position_qty,
                            scalars[idx].state.wallet_balance,
                            constraints,
                        )
            batched.apply_metabolic_drain(drains)

        decs: list[AgentDecision] = []
        for _ in range(B):
            d_choice = int(rng.choice([-1, 0, 1], p=[0.35, 0.30, 0.35]))
            otype = OrderType.LIMIT if rng.random() < 0.4 else OrderType.MARKET
            decs.append(
                AgentDecision(
                    direction=PositionSide(d_choice),
                    size_pct=float(rng.uniform(0.2, 1.0)),
                    order_type=otype,
                    limit_offset_atr=float(rng.uniform(0.0, 1.2)),
                    post_only=bool(rng.random() < 0.5),
                    sl_atr_mult=float(rng.uniform(0.8, 3.0)),
                    tp_atr_mult=float(rng.uniform(1.0, 4.5)),
                )
            )

        batched_tensor_decs = BatchedDecisions(
            direction=torch.tensor([int(d.direction) for d in decs], dtype=torch.int8),
            size_pct=torch.tensor([d.size_pct for d in decs], dtype=torch.float32),
            order_type=torch.tensor(
                [1 if d.order_type == OrderType.LIMIT else 0 for d in decs], dtype=torch.int8
            ),
            limit_offset_atr=torch.tensor([d.limit_offset_atr for d in decs], dtype=torch.float32),
            post_only=torch.tensor([d.post_only for d in decs], dtype=torch.bool),
            sl_atr_mult=torch.tensor([d.sl_atr_mult for d in decs], dtype=torch.float32),
            tp_atr_mult=torch.tensor([d.tp_atr_mult for d in decs], dtype=torch.float32),
        )
        # Re-read exact float32 quantized values into scalar decisions for exact bit parity
        quant_decs = [
            AgentDecision(
                direction=PositionSide(int(batched_tensor_decs.direction[i].item())),
                size_pct=float(batched_tensor_decs.size_pct[i].item()),
                order_type=(
                    OrderType.LIMIT
                    if int(batched_tensor_decs.order_type[i].item()) == 1
                    else OrderType.MARKET
                ),
                limit_offset_atr=float(batched_tensor_decs.limit_offset_atr[i].item()),
                post_only=bool(batched_tensor_decs.post_only[i].item()),
                sl_atr_mult=float(batched_tensor_decs.sl_atr_mult[i].item()),
                tp_atr_mult=float(batched_tensor_decs.tp_atr_mult[i].item()),
            )
            for i in range(B)
        ]

        scalar_reps = [
            scalars[i].step(quant_decs[i], timings[i], prev_c.close, next_c, step_idx=step + 1)
            for i in range(B)
        ]
        batch_reps = batched.step(
            batched_tensor_decs, timings, prev_c.close, next_c, step_idx=step + 1
        )
        snaps = batched.snapshots()

        for i in range(B):
            sa = scalars[i].state
            sb = snaps[i]
            assert abs(sa.wallet_balance - sb.wallet_balance) <= 1e-12
            assert abs(sa.equity - sb.equity) <= 1e-12
            assert abs(sa.peak_equity - sb.peak_equity) <= 1e-12
            assert sa.position_side == sb.position_side
            assert abs(sa.position_qty - sb.position_qty) <= 1e-12
            assert abs(sa.entry_price - sb.entry_price) <= 1e-12
            assert sa.hold_candles == sb.hold_candles
            assert sa.cooldown_remaining == sb.cooldown_remaining
            assert sa.total_trades == sb.total_trades
            assert sa.liquidated == sb.liquidated
            if sa.liq_price is None:
                assert sb.liq_price is None
            else:
                assert sb.liq_price is not None
                assert abs(sa.liq_price - sb.liq_price) <= 1e-12
            assert len(scalar_reps[i].closed_trade_returns) == len(
                batch_reps[i].closed_trade_returns
            )
            for r1, r2 in zip(
                scalar_reps[i].closed_trade_returns,
                batch_reps[i].closed_trade_returns,
                strict=True,
            ):
                assert abs(r1 - r2) <= 1e-12
    _ = np.zeros(1)


def test_batched_metabolic_drain_open_position_equity_and_liquidation() -> None:
    """Bug 1 regression: apply_metabolic_drain updates equity on open slots and liquidates <= 0."""
    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    c0 = Candle1m(1_736_917_200_000, 50_000.0, 50_100.0, 49_900.0, 50_000.0, 100.0)
    c1 = Candle1m(1_736_917_260_000, 50_000.0, 50_050.0, 49_950.0, 50_000.0, 100.0)

    batched = BatchedSimulatorEngine(2, constraints, initial_capital=100.0, max_leverage=2.0)
    batched.seed_volatility(c0)
    decs = [
        AgentDecision(PositionSide.LONG, 1.0, sl_atr_mult=20.0, tp_atr_mult=20.0),
        AgentDecision(PositionSide.SHORT, 1.0, sl_atr_mult=20.0, tp_atr_mult=20.0),
    ]
    batched.step(decs, [TimingGenes(), TimingGenes()], c0.close, c1, step_idx=1)
    assert batched.position_side[0] == 1
    assert batched.position_side[1] == -1

    wb0, eq0, liq0 = (
        float(batched.wallet_balance[0]),
        float(batched.equity[0]),
        float(batched.liq_price[0]),
    )
    trades_1_before = int(batched.total_trades[1])

    # Slot 0: partial drain of 10.0 -> equity drops by exact 10.0, liq_price increases (Long)
    # Slot 1: lethal drain of 200.0 -> liquidated cleanly
    batched.apply_metabolic_drain(np.array([10.0, 200.0]))

    assert abs(float(batched.wallet_balance[0]) - (wb0 - 10.0)) < 1e-12
    assert abs(float(batched.equity[0]) - (eq0 - 10.0)) < 1e-12
    assert float(batched.liq_price[0]) > liq0
    assert bool(batched.liquidated[0]) is False

    assert float(batched.wallet_balance[1]) == 0.0
    assert float(batched.equity[1]) == 0.0
    assert int(batched.position_side[1]) == 0
    assert float(batched.position_qty[1]) == 0.0
    assert float(batched.entry_price[1]) == 0.0
    assert np.isnan(batched.sl_price[1])
    assert np.isnan(batched.tp_price[1])
    assert np.isnan(batched.liq_price[1])
    assert int(batched.hold_candles[1]) == 0
    assert bool(batched.liquidated[1]) is True
    assert int(batched.total_trades[1]) == trades_1_before + 1


def test_zero_funding_rate_event_parity() -> None:
    """Bug 2 regression: 8h funding boundary with funding_rate=0.0 emits no funding TradeEvent."""
    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    t_open = 1_736_927_880_000  # 07:58:00Z
    t_next = 1_736_927_940_000  # 07:59:00Z
    t_fund = 1_736_928_000_000  # 08:00:00Z (funding boundary)
    assert t_fund % constraints.funding_interval_ms == 0

    c0 = Candle1m(t_open, 50_000.0, 50_100.0, 49_900.0, 50_000.0, 100.0)
    c1 = Candle1m(t_next, 50_000.0, 50_050.0, 49_950.0, 50_000.0, 100.0)
    c2_zero_fund = Candle1m(
        t_fund, 50_000.0, 50_050.0, 49_950.0, 50_000.0, 100.0, funding_rate=0.0
    )

    scalar = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=2.0)
    batched = BatchedSimulatorEngine(1, constraints, initial_capital=100.0, max_leverage=2.0)
    scalar.seed_volatility(c0)
    batched.seed_volatility(c0)

    dec = AgentDecision(PositionSide.LONG, 1.0, sl_atr_mult=20.0, tp_atr_mult=20.0)
    tg = TimingGenes()
    scalar.step(dec, tg, c0.close, c1, step_idx=1)
    batched.step([dec], [tg], c0.close, c1, step_idx=1)

    rep_s = scalar.step(dec, tg, c1.close, c2_zero_fund, step_idx=2, is_funding_step=True)
    rep_b = batched.step([dec], [tg], c1.close, c2_zero_fund, step_idx=2, is_funding_step=True)[0]
    assert rep_s.events == ()
    assert rep_b.events == ()
    assert rep_s.funding_applied == 0.0
    assert rep_b.funding_applied == 0.0


def test_simulator_protocol_step_single_and_step_batch() -> None:
    """Verify stateless SimulatorProtocol.step_single and step_batch on both engines."""
    constraints = DEFAULT_PAIR_CONSTRAINTS["ETH/USDT"]
    t0 = 1_736_927_940_000
    t1 = t0 + 60_000  # 08:00:00Z funding boundary
    c0 = Candle1m(t0, 3_200.0, 3_210.0, 3_190.0, 3_200.0, 50.0)
    c1 = Candle1m(t1, 3_200.0, 3_220.0, 3_185.0, 3_215.0, 60.0, funding_rate=0.0001)
    p0 = PartialCandle5m(
        bucket_ts_ms=(t0 // 300_000) * 300_000,
        open=3_200.0,
        high=3_210.0,
        low=3_190.0,
        close=3_200.0,
        volume=50.0,
        elapsed_minutes=5,
        progress=1.0,
        is_5m_close=True,
    )
    p1 = PartialCandle5m(
        bucket_ts_ms=(t1 // 300_000) * 300_000,
        open=3_200.0,
        high=3_220.0,
        low=3_185.0,
        close=3_215.0,
        volume=60.0,
        elapsed_minutes=1,
        progress=0.2,
        is_5m_close=False,
    )
    closed_5m = Candle5m(
        ts_ms=p0.bucket_ts_ms,
        close_ts_ms=p0.bucket_ts_ms + 300_000,
        open=3_200.0,
        high=3_210.0,
        low=3_190.0,
        close=3_200.0,
        volume=50.0,
    )
    v0 = MarketStepView(0, "ETH/USDT", c0, closed_5m, p0, False, "synthetic")
    v1 = MarketStepView(1, "ETH/USDT", c1, closed_5m, p1, True, "synthetic")

    scalar = SimulatorEngine(constraints, initial_capital=100.0, max_leverage=2.0)
    batched = BatchedSimulatorEngine(2, constraints, initial_capital=100.0, max_leverage=2.0)
    accs = [AccountState(), AccountState()]
    decs = [
        AgentDecision(PositionSide.LONG, 0.8, sl_atr_mult=2.0, tp_atr_mult=3.0),
        AgentDecision(PositionSide.SHORT, 0.6, sl_atr_mult=2.0, tp_atr_mult=3.0),
    ]
    tgs = [TimingGenes(), TimingGenes()]

    s_acc0, s_rep0 = scalar.step_single(
        accs[0], decs[0], tgs[0], v0, v1, 20.0, 20.0 / 3200.0, "b0"
    )
    b_acc0, b_rep0 = batched.step_single(
        accs[0], decs[0], tgs[0], v0, v1, 20.0, 20.0 / 3200.0, "b0"
    )
    assert s_acc0 == b_acc0
    assert s_rep0 == b_rep0

    s_accs, s_reps = scalar.step_batch(
        accs, decs, tgs, v0, v1, 20.0, 20.0 / 3200.0, bot_ids=["b0", "b1"]
    )
    b_accs, b_reps = batched.step_batch(
        accs, decs, tgs, v0, v1, 20.0, 20.0 / 3200.0, bot_ids=["b0", "b1"]
    )
    assert len(s_accs) == len(b_accs) == 2
    assert s_accs[0] == b_accs[0] == s_acc0
    assert s_accs[1] == b_accs[1]
    assert s_reps == b_reps

    # Empty batch returns empty lists cleanly
    empty_accs, empty_reps = batched.step_batch([], [], [], v0, v1, 20.0, 20.0 / 3200.0)
    assert empty_accs == [] and empty_reps == []
