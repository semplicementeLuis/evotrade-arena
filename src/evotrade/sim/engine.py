"""Zero look-ahead scalar & vectorized float64 USDT-M perpetual futures simulator."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from evotrade.core.types import (
    AccountState,
    AgentDecision,
    BatchedDecisions,
    Candle1m,
    MarketStepView,
    OrderType,
    PairConstraints,
    PositionSide,
    StepExecutionReport,
    TimingGenes,
    TradeEvent,
)
from evotrade.sim.constraints import (
    clamp_leverage,
    compute_liquidation_price,
    compute_order_qty,
)
from evotrade.sim.microstructure import (
    CausalVolatilityEstimator,
    MicrostructureConfig,
    compute_funding_pnl,
    compute_slippage_rate,
    evaluate_limit_order,
    half_spread_rate,
    market_fill_price,
)


def _clone_account(acc: AccountState) -> AccountState:
    return AccountState(
        wallet_balance=acc.wallet_balance,
        equity=acc.equity,
        peak_equity=acc.peak_equity,
        position_side=acc.position_side,
        position_qty=acc.position_qty,
        entry_price=acc.entry_price,
        sl_price=acc.sl_price,
        tp_price=acc.tp_price,
        liq_price=acc.liq_price,
        hold_candles=acc.hold_candles,
        cooldown_remaining=acc.cooldown_remaining,
        total_trades=acc.total_trades,
        liquidated=acc.liquidated,
        inactive_candles=acc.inactive_candles,
        entry_wallet_balance=acc.entry_wallet_balance,
    )


def _resolve_fees(
    constraints: PairConstraints,
    micro: MicrostructureConfig,
) -> tuple[float, float]:
    maker = (
        micro.maker_fee_override if micro.maker_fee_override is not None else constraints.maker_fee
    )
    taker = (
        micro.taker_fee_override if micro.taker_fee_override is not None else constraints.taker_fee
    )
    return maker, taker


def _step_account_scalar(
    account: AccountState,
    decision: AgentDecision,
    timing: TimingGenes,
    prev_close: float,
    candle_next: Candle1m,
    step_idx: int,
    is_funding_step: bool,
    causal_atr_t: float,
    causal_atr_pct_t: float,
    constraints: PairConstraints,
    max_leverage: float,
    micro: MicrostructureConfig,
    bot_id: str = "",
    bot_idx: int = 0,
) -> tuple[AccountState, StepExecutionReport]:
    """Pure chronological t -> t+1 resolution for a single isolated account."""
    st = _clone_account(account)
    events: list[TradeEvent] = []
    closed_returns: list[float] = []
    funding_applied = 0.0

    maker_fee, taker_fee = _resolve_fees(constraints, micro)
    eff_lev = clamp_leverage(max_leverage, constraints)

    # Dead/liquidated bots cannot trade or accumulate equity.
    if st.liquidated or st.wallet_balance <= 0.0:
        st.wallet_balance = 0.0
        st.equity = 0.0
        st.position_side = PositionSide.FLAT
        st.position_qty = 0.0
        st.entry_price = 0.0
        st.sl_price = None
        st.tp_price = None
        st.liq_price = None
        st.liquidated = True
        report = StepExecutionReport(
            step_idx=step_idx,
            ts_ms=candle_next.ts_ms,
            funding_applied=0.0,
            events=(),
            closed_trade_returns=(),
            equity_after=0.0,
            wallet_balance_after=0.0,
            liquidated=True,
        )
        return st, report

    # ------------------------------------------------------------------
    # Phase 1: Timing Gate (read strictly from AccountState[t])
    # ------------------------------------------------------------------
    target_dir = decision.direction
    force_market_close = False

    if st.position_side != PositionSide.FLAT:
        if st.hold_candles >= timing.max_hold_candles:
            target_dir = PositionSide.FLAT
            force_market_close = True
        elif st.hold_candles < timing.min_hold_candles:
            target_dir = st.position_side
    else:
        if st.cooldown_remaining > 0:
            target_dir = PositionSide.FLAT

    # ------------------------------------------------------------------
    # Phase 2: 8h Funding at Open[t+1] BEFORE new order execution
    # ------------------------------------------------------------------
    if (
        is_funding_step
        and st.position_side != PositionSide.FLAT
        and candle_next.funding_rate != 0.0
    ):
        f_pnl = compute_funding_pnl(
            st.position_side,
            st.position_qty,
            candle_next.open,
            candle_next.funding_rate,
        )
        st.wallet_balance += f_pnl
        funding_applied = f_pnl
        events.append(
            TradeEvent(
                step_idx=step_idx,
                ts_ms=candle_next.ts_ms,
                bot_id=bot_id,
                bot_idx=bot_idx,
                event_type="funding",
                side=st.position_side,
                order_type=OrderType.MARKET,
                qty=st.position_qty,
                price=candle_next.open,
                fee_paid=0.0,
                slippage_cost=0.0,
                funding_delta=f_pnl,
                realized_pnl=f_pnl,
                return_pct=0.0,
                is_maker=False,
            )
        )
        if st.wallet_balance <= 0.0:
            ret_pct = -1.0
            closed_qty = st.position_qty
            closed_side = st.position_side
            st.wallet_balance = 0.0
            st.equity = 0.0
            st.position_side = PositionSide.FLAT
            st.position_qty = 0.0
            st.entry_price = 0.0
            st.sl_price = None
            st.tp_price = None
            st.liq_price = None
            st.hold_candles = 0
            st.liquidated = True
            st.total_trades += 1
            closed_returns.append(ret_pct)
            events.append(
                TradeEvent(
                    step_idx=step_idx,
                    ts_ms=candle_next.ts_ms,
                    bot_id=bot_id,
                    bot_idx=bot_idx,
                    event_type="liquidation",
                    side=closed_side,
                    order_type=OrderType.MARKET,
                    qty=closed_qty,
                    price=candle_next.open,
                    fee_paid=0.0,
                    slippage_cost=0.0,
                    funding_delta=0.0,
                    realized_pnl=0.0,
                    return_pct=ret_pct,
                    is_maker=False,
                )
            )
            return st, StepExecutionReport(
                step_idx=step_idx,
                ts_ms=candle_next.ts_ms,
                funding_applied=funding_applied,
                events=tuple(events),
                closed_trade_returns=tuple(closed_returns),
                equity_after=0.0,
                wallet_balance_after=0.0,
                liquidated=True,
            )
        st.liq_price = compute_liquidation_price(
            st.position_side,
            st.entry_price,
            st.position_qty,
            st.wallet_balance,
            constraints,
        )

    # ------------------------------------------------------------------
    # Phase 3: Order Execution at t+1 using strictly causal ATR[t]
    # ------------------------------------------------------------------
    slip_rate = compute_slippage_rate(
        causal_atr_pct_t,
        base_slippage=micro.base_slippage,
        vol_slippage_k=micro.vol_slippage_k,
        max_slippage=micro.max_slippage,
        multiplier=micro.slippage_multiplier,
    )
    half_spr_rate = half_spread_rate(candle_next.spread_bps)
    eff_atr = causal_atr_t if causal_atr_t > 0.0 else constraints.tick_size

    entered_passive_limit_this_bar = False
    activity_this_bar = False
    deferred_limit_close_price: float | None = None

    # 3A: Close or Flip existing position
    if st.position_side != PositionSide.FLAT and target_dir != st.position_side:
        is_flip = target_dir == PositionSide(-int(st.position_side))
        if force_market_close or is_flip or decision.order_type == OrderType.MARKET:
            close_side = PositionSide(-int(st.position_side))
            exit_px = market_fill_price(
                close_side, candle_next.open, candle_next.spread_bps, slip_rate
            )
            gross_pnl = float(int(st.position_side)) * st.position_qty * (exit_px - st.entry_price)
            fee = st.position_qty * exit_px * taker_fee
            slip_cost = st.position_qty * abs(exit_px - candle_next.open)
            st.wallet_balance = max(0.0, st.wallet_balance + gross_pnl - fee)
            ret_pct = (st.wallet_balance - st.entry_wallet_balance) / max(
                st.entry_wallet_balance, 1e-8
            )
            closed_qty = st.position_qty
            closed_side = st.position_side
            st.position_side = PositionSide.FLAT
            st.position_qty = 0.0
            st.entry_price = 0.0
            st.sl_price = None
            st.tp_price = None
            st.liq_price = None
            st.hold_candles = 0
            st.cooldown_remaining = timing.cooldown_candles
            st.total_trades += 1
            activity_this_bar = True
            closed_returns.append(ret_pct)
            events.append(
                TradeEvent(
                    step_idx=step_idx,
                    ts_ms=candle_next.ts_ms,
                    bot_id=bot_id,
                    bot_idx=bot_idx,
                    event_type="close",
                    side=closed_side,
                    order_type=OrderType.MARKET,
                    qty=closed_qty,
                    price=exit_px,
                    fee_paid=fee,
                    slippage_cost=slip_cost,
                    realized_pnl=gross_pnl - fee,
                    return_pct=ret_pct,
                    is_maker=False,
                )
            )
        else:
            # LIMIT close
            close_side = PositionSide(-int(st.position_side))
            raw_limit = (
                prev_close + float(int(st.position_side)) * decision.limit_offset_atr * eff_atr
            )
            limit_px = constraints.round_price(raw_limit)
            if limit_px <= 0.0:
                events.append(
                    TradeEvent(
                        step_idx=step_idx,
                        ts_ms=candle_next.ts_ms,
                        bot_id=bot_id,
                        bot_idx=bot_idx,
                        event_type="rejected_limit",
                        side=close_side,
                        order_type=OrderType.LIMIT,
                        qty=st.position_qty,
                        price=0.0,
                    )
                )
            else:
                filled, fill_px, is_maker, rejected_po = evaluate_limit_order(
                    close_side, limit_px, decision.post_only, candle_next, slip_rate
                )
                if rejected_po:
                    events.append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bot_id,
                            bot_idx=bot_idx,
                            event_type="rejected_limit",
                            side=close_side,
                            order_type=OrderType.LIMIT,
                            qty=st.position_qty,
                            price=limit_px,
                        )
                    )
                elif filled and not is_maker:
                    gross_pnl = (
                        float(int(st.position_side)) * st.position_qty * (fill_px - st.entry_price)
                    )
                    fee = st.position_qty * fill_px * taker_fee
                    slip_cost = st.position_qty * abs(fill_px - candle_next.open)
                    st.wallet_balance = max(0.0, st.wallet_balance + gross_pnl - fee)
                    ret_pct = (st.wallet_balance - st.entry_wallet_balance) / max(
                        st.entry_wallet_balance, 1e-8
                    )
                    closed_qty = st.position_qty
                    closed_side = st.position_side
                    st.position_side = PositionSide.FLAT
                    st.position_qty = 0.0
                    st.entry_price = 0.0
                    st.sl_price = None
                    st.tp_price = None
                    st.liq_price = None
                    st.hold_candles = 0
                    st.cooldown_remaining = timing.cooldown_candles
                    st.total_trades += 1
                    activity_this_bar = True
                    closed_returns.append(ret_pct)
                    events.append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bot_id,
                            bot_idx=bot_idx,
                            event_type="close",
                            side=closed_side,
                            order_type=OrderType.LIMIT,
                            qty=closed_qty,
                            price=fill_px,
                            fee_paid=fee,
                            slippage_cost=slip_cost,
                            realized_pnl=gross_pnl - fee,
                            return_pct=ret_pct,
                            is_maker=False,
                        )
                    )
                elif filled and is_maker:
                    # Defer passive limit close until AFTER Liq -> SL check in Phase 4.
                    deferred_limit_close_price = fill_px

    # 3B: Open new position (if now FLAT and target_dir != FLAT)
    if (
        st.position_side == PositionSide.FLAT
        and target_dir != PositionSide.FLAT
        and st.wallet_balance > 0.0
        and decision.size_pct > 0.0
    ):
        open_filled = False
        exec_px = 0.0
        fee_rate = taker_fee
        is_passive = False
        slip_cost = 0.0

        if decision.order_type == OrderType.MARKET:
            open_filled = True
            exec_px = market_fill_price(
                target_dir, candle_next.open, candle_next.spread_bps, slip_rate
            )
            fee_rate = taker_fee
            is_passive = False
            slip_cost = abs(exec_px - candle_next.open)
        else:
            raw_limit = prev_close - float(int(target_dir)) * decision.limit_offset_atr * eff_atr
            limit_px = constraints.round_price(raw_limit)
            if limit_px <= 0.0:
                events.append(
                    TradeEvent(
                        step_idx=step_idx,
                        ts_ms=candle_next.ts_ms,
                        bot_id=bot_id,
                        bot_idx=bot_idx,
                        event_type="rejected_limit",
                        side=target_dir,
                        order_type=OrderType.LIMIT,
                        qty=0.0,
                        price=0.0,
                    )
                )
            else:
                filled, fill_px, is_maker, rejected_po = evaluate_limit_order(
                    target_dir, limit_px, decision.post_only, candle_next, slip_rate
                )
                if rejected_po:
                    events.append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bot_id,
                            bot_idx=bot_idx,
                            event_type="rejected_limit",
                            side=target_dir,
                            order_type=OrderType.LIMIT,
                            qty=0.0,
                            price=limit_px,
                        )
                    )
                elif filled:
                    open_filled = True
                    exec_px = fill_px
                    fee_rate = maker_fee if is_maker else taker_fee
                    is_passive = is_maker
                    slip_cost = 0.0 if is_maker else abs(exec_px - candle_next.open)

        if open_filled:
            qty = compute_order_qty(
                st.wallet_balance, eff_lev, decision.size_pct, exec_px, fee_rate, constraints
            )
            if qty == 0.0:
                events.append(
                    TradeEvent(
                        step_idx=step_idx,
                        ts_ms=candle_next.ts_ms,
                        bot_id=bot_id,
                        bot_idx=bot_idx,
                        event_type="rejected_min_notional",
                        side=target_dir,
                        order_type=decision.order_type,
                        qty=0.0,
                        price=exec_px,
                    )
                )
            else:
                st.entry_wallet_balance = st.wallet_balance
                entry_fee = qty * exec_px * fee_rate
                st.wallet_balance = max(0.0, st.wallet_balance - entry_fee)
                st.position_side = target_dir
                st.position_qty = qty
                st.entry_price = exec_px
                if target_dir == PositionSide.LONG:
                    raw_sl = exec_px - decision.sl_atr_mult * eff_atr
                    raw_tp = exec_px + decision.tp_atr_mult * eff_atr
                    st.sl_price = max(constraints.tick_size, constraints.round_price(raw_sl))
                    st.tp_price = max(constraints.tick_size, constraints.round_price(raw_tp))
                else:
                    raw_sl = exec_px + decision.sl_atr_mult * eff_atr
                    raw_tp = exec_px - decision.tp_atr_mult * eff_atr
                    st.sl_price = max(constraints.tick_size, constraints.round_price(raw_sl))
                    st.tp_price = max(constraints.tick_size, constraints.round_price(raw_tp))

                st.liq_price = compute_liquidation_price(
                    st.position_side,
                    st.entry_price,
                    st.position_qty,
                    st.wallet_balance,
                    constraints,
                )
                st.hold_candles = 0
                activity_this_bar = True
                entered_passive_limit_this_bar = is_passive
                events.append(
                    TradeEvent(
                        step_idx=step_idx,
                        ts_ms=candle_next.ts_ms,
                        bot_id=bot_id,
                        bot_idx=bot_idx,
                        event_type="open",
                        side=target_dir,
                        order_type=decision.order_type,
                        qty=qty,
                        price=exec_px,
                        fee_paid=entry_fee,
                        slippage_cost=qty * slip_cost,
                        realized_pnl=-entry_fee,
                        return_pct=0.0,
                        is_maker=is_passive,
                    )
                )

    # ------------------------------------------------------------------
    # Phase 4: Intra-Bar Brackets: Liquidation -> SL -> Passive Close/TP
    # ------------------------------------------------------------------
    if st.position_side != PositionSide.FLAT:
        # Check 1: Hard Liquidation
        liq_hit = False
        if st.liq_price is not None and st.liq_price > 0.0:
            if st.position_side == PositionSide.LONG:
                liq_hit = candle_next.low <= st.liq_price
            else:
                liq_hit = candle_next.high >= st.liq_price

        if liq_hit and st.liq_price is not None:
            exit_px = (
                min(candle_next.open, st.liq_price)
                if st.position_side == PositionSide.LONG
                else max(candle_next.open, st.liq_price)
            )
            gross_pnl = float(int(st.position_side)) * st.position_qty * (exit_px - st.entry_price)
            fee = st.position_qty * exit_px * taker_fee
            st.wallet_balance = max(0.0, st.wallet_balance + gross_pnl - fee)
            ret_pct = (st.wallet_balance - st.entry_wallet_balance) / max(
                st.entry_wallet_balance, 1e-8
            )
            closed_qty = st.position_qty
            closed_side = st.position_side
            st.position_side = PositionSide.FLAT
            st.position_qty = 0.0
            st.entry_price = 0.0
            st.sl_price = None
            st.tp_price = None
            st.liq_price = None
            st.hold_candles = 0
            st.liquidated = True
            st.total_trades += 1
            activity_this_bar = True
            closed_returns.append(ret_pct)
            events.append(
                TradeEvent(
                    step_idx=step_idx,
                    ts_ms=candle_next.ts_ms,
                    bot_id=bot_id,
                    bot_idx=bot_idx,
                    event_type="liquidation",
                    side=closed_side,
                    order_type=OrderType.MARKET,
                    qty=closed_qty,
                    price=exit_px,
                    fee_paid=fee,
                    realized_pnl=gross_pnl - fee,
                    return_pct=ret_pct,
                    is_maker=False,
                )
            )
        else:
            # Check 2: Stop-Loss (ALWAYS checked before TP on same-bar overlap)
            sl_hit = False
            if st.sl_price is not None:
                if st.position_side == PositionSide.LONG:
                    sl_hit = candle_next.low <= st.sl_price
                else:
                    sl_hit = candle_next.high >= st.sl_price

            if sl_hit and st.sl_price is not None:
                if st.position_side == PositionSide.LONG:
                    trigger_px = min(candle_next.open, st.sl_price)
                    exit_px = trigger_px * (1.0 - half_spr_rate - slip_rate)
                else:
                    trigger_px = max(candle_next.open, st.sl_price)
                    exit_px = trigger_px * (1.0 + half_spr_rate + slip_rate)
                sl_fee_rate = taker_fee if micro.sl_uses_taker_fee else maker_fee
                gross_pnl = (
                    float(int(st.position_side)) * st.position_qty * (exit_px - st.entry_price)
                )
                fee = st.position_qty * exit_px * sl_fee_rate
                slip_cost = st.position_qty * abs(exit_px - trigger_px)
                st.wallet_balance = max(0.0, st.wallet_balance + gross_pnl - fee)
                ret_pct = (st.wallet_balance - st.entry_wallet_balance) / max(
                    st.entry_wallet_balance, 1e-8
                )
                closed_qty = st.position_qty
                closed_side = st.position_side
                st.position_side = PositionSide.FLAT
                st.position_qty = 0.0
                st.entry_price = 0.0
                st.sl_price = None
                st.tp_price = None
                st.liq_price = None
                st.hold_candles = 0
                st.cooldown_remaining = timing.cooldown_candles
                st.total_trades += 1
                activity_this_bar = True
                closed_returns.append(ret_pct)
                events.append(
                    TradeEvent(
                        step_idx=step_idx,
                        ts_ms=candle_next.ts_ms,
                        bot_id=bot_id,
                        bot_idx=bot_idx,
                        event_type="sl",
                        side=closed_side,
                        order_type=OrderType.MARKET,
                        qty=closed_qty,
                        price=exit_px,
                        fee_paid=fee,
                        slippage_cost=slip_cost,
                        realized_pnl=gross_pnl - fee,
                        return_pct=ret_pct,
                        is_maker=not micro.sl_uses_taker_fee,
                    )
                )
            elif deferred_limit_close_price is not None:
                # Check 3A: Deferred passive Limit close (survived Liq & SL)
                exit_px = deferred_limit_close_price
                gross_pnl = (
                    float(int(st.position_side)) * st.position_qty * (exit_px - st.entry_price)
                )
                fee = st.position_qty * exit_px * maker_fee
                st.wallet_balance = max(0.0, st.wallet_balance + gross_pnl - fee)
                ret_pct = (st.wallet_balance - st.entry_wallet_balance) / max(
                    st.entry_wallet_balance, 1e-8
                )
                closed_qty = st.position_qty
                closed_side = st.position_side
                st.position_side = PositionSide.FLAT
                st.position_qty = 0.0
                st.entry_price = 0.0
                st.sl_price = None
                st.tp_price = None
                st.liq_price = None
                st.hold_candles = 0
                st.cooldown_remaining = timing.cooldown_candles
                st.total_trades += 1
                activity_this_bar = True
                closed_returns.append(ret_pct)
                events.append(
                    TradeEvent(
                        step_idx=step_idx,
                        ts_ms=candle_next.ts_ms,
                        bot_id=bot_id,
                        bot_idx=bot_idx,
                        event_type="close",
                        side=closed_side,
                        order_type=OrderType.LIMIT,
                        qty=closed_qty,
                        price=exit_px,
                        fee_paid=fee,
                        slippage_cost=0.0,
                        realized_pnl=gross_pnl - fee,
                        return_pct=ret_pct,
                        is_maker=True,
                    )
                )
            elif (not entered_passive_limit_this_bar) and st.tp_price is not None:
                # Check 3B: Take-Profit (skipped on same bar as passive limit entry)
                tp_gap_open = False
                tp_hit = False
                if st.position_side == PositionSide.LONG:
                    if candle_next.open >= st.tp_price:
                        tp_hit = True
                        tp_gap_open = True
                    elif candle_next.high > st.tp_price:
                        tp_hit = True
                else:
                    if candle_next.open <= st.tp_price:
                        tp_hit = True
                        tp_gap_open = True
                    elif candle_next.low < st.tp_price:
                        tp_hit = True

                if tp_hit:
                    exit_px = candle_next.open if tp_gap_open else st.tp_price
                    tp_is_maker = micro.tp_uses_maker_fee and not tp_gap_open
                    tp_fee_rate = maker_fee if tp_is_maker else taker_fee
                    gross_pnl = (
                        float(int(st.position_side)) * st.position_qty * (exit_px - st.entry_price)
                    )
                    fee = st.position_qty * exit_px * tp_fee_rate
                    st.wallet_balance = max(0.0, st.wallet_balance + gross_pnl - fee)
                    ret_pct = (st.wallet_balance - st.entry_wallet_balance) / max(
                        st.entry_wallet_balance, 1e-8
                    )
                    closed_qty = st.position_qty
                    closed_side = st.position_side
                    st.position_side = PositionSide.FLAT
                    st.position_qty = 0.0
                    st.entry_price = 0.0
                    st.sl_price = None
                    st.tp_price = None
                    st.liq_price = None
                    st.hold_candles = 0
                    st.cooldown_remaining = timing.cooldown_candles
                    st.total_trades += 1
                    activity_this_bar = True
                    closed_returns.append(ret_pct)
                    events.append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bot_id,
                            bot_idx=bot_idx,
                            event_type="tp",
                            side=closed_side,
                            order_type=OrderType.LIMIT,
                            qty=closed_qty,
                            price=exit_px,
                            fee_paid=fee,
                            slippage_cost=0.0,
                            realized_pnl=gross_pnl - fee,
                            return_pct=ret_pct,
                            is_maker=tp_is_maker,
                        )
                    )

    # ------------------------------------------------------------------
    # Phase 5: Mark-to-Market at Close[t+1] & Counter Updates
    # ------------------------------------------------------------------
    if st.position_side != PositionSide.FLAT:
        upnl = float(int(st.position_side)) * st.position_qty * (candle_next.close - st.entry_price)
        st.equity = max(0.0, st.wallet_balance + upnl)
        st.hold_candles += 1
        st.inactive_candles = 0
    else:
        st.equity = max(0.0, st.wallet_balance)
        st.hold_candles = 0
        if not activity_this_bar:
            st.inactive_candles += 1
            st.cooldown_remaining = max(0, st.cooldown_remaining - 1)
        else:
            st.inactive_candles = 0

    if st.wallet_balance <= 0.0 and st.position_side == PositionSide.FLAT:
        st.liquidated = True

    st.peak_equity = max(st.peak_equity, st.equity)

    return st, StepExecutionReport(
        step_idx=step_idx,
        ts_ms=candle_next.ts_ms,
        funding_applied=funding_applied,
        events=tuple(events),
        closed_trade_returns=tuple(closed_returns),
        equity_after=st.equity,
        wallet_balance_after=st.wallet_balance,
        liquidated=st.liquidated,
    )


def _decisions_to_list(
    decisions: BatchedDecisions | Sequence[AgentDecision],
) -> list[AgentDecision]:
    if isinstance(decisions, BatchedDecisions):
        dirs = decisions.direction.detach().cpu().tolist()
        sizes = decisions.size_pct.detach().cpu().tolist()
        otypes = decisions.order_type.detach().cpu().tolist()
        offsets = decisions.limit_offset_atr.detach().cpu().tolist()
        post_onlies = decisions.post_only.detach().cpu().tolist()
        sls = decisions.sl_atr_mult.detach().cpu().tolist()
        tps = decisions.tp_atr_mult.detach().cpu().tolist()
        out: list[AgentDecision] = []
        for i in range(len(dirs)):
            out.append(
                AgentDecision(
                    direction=PositionSide(int(dirs[i])),
                    size_pct=float(sizes[i]),
                    order_type=OrderType.LIMIT if int(otypes[i]) == 1 else OrderType.MARKET,
                    limit_offset_atr=float(offsets[i]),
                    post_only=bool(post_onlies[i]),
                    sl_atr_mult=float(sls[i]),
                    tp_atr_mult=float(tps[i]),
                )
            )
        return out
    return list(decisions)


class SimulatorEngine:
    """Single-account causal USDT-M perpetual simulator satisfying SimulatorProtocol."""

    def __init__(
        self,
        constraints: PairConstraints,
        initial_capital: float = 100.0,
        max_leverage: float | None = None,
        micro_config: MicrostructureConfig | None = None,
    ) -> None:
        self.constraints = constraints
        self.initial_capital = float(initial_capital)
        self.max_leverage = (
            clamp_leverage(max_leverage, constraints)
            if max_leverage is not None
            else constraints.max_leverage
        )
        self.micro_config = micro_config if micro_config is not None else MicrostructureConfig()
        self._vol_estimator = CausalVolatilityEstimator(period=self.micro_config.atr_period)
        self._state = self.initial_account()

    def initial_account(self) -> AccountState:
        return AccountState(
            wallet_balance=self.initial_capital,
            equity=self.initial_capital,
            peak_equity=self.initial_capital,
            entry_wallet_balance=self.initial_capital,
        )

    def reset(self, initial_capital: float | None = None) -> None:
        if initial_capital is not None:
            self.initial_capital = float(initial_capital)
        self._vol_estimator.reset()
        self._state = self.initial_account()

    @property
    def state(self) -> AccountState:
        return self._state

    @property
    def causal_atr(self) -> float:
        return self._vol_estimator.atr

    @property
    def causal_atr_pct(self) -> float:
        return self._vol_estimator.atr_pct

    def seed_volatility(self, initial_candle: Candle1m) -> float:
        """Initialize causal ATR using candle 0 BEFORE making any step-0 decision."""
        return self._vol_estimator.update(initial_candle)

    def step(
        self,
        decision: AgentDecision,
        timing_genes: TimingGenes,
        prev_close: float,
        candle_next: Candle1m,
        step_idx: int,
        is_funding_step: bool | None = None,
        bot_id: str = "bot_0",
    ) -> StepExecutionReport:
        """Advance stateful account by one causal bar t -> t+1 and update ATR at end."""
        funding_flag = (
            (candle_next.ts_ms % self.constraints.funding_interval_ms == 0)
            if is_funding_step is None
            else is_funding_step
        )
        new_state, report = _step_account_scalar(
            account=self._state,
            decision=decision,
            timing=timing_genes,
            prev_close=prev_close,
            candle_next=candle_next,
            step_idx=step_idx,
            is_funding_step=funding_flag,
            causal_atr_t=self._vol_estimator.atr,
            causal_atr_pct_t=self._vol_estimator.atr_pct,
            constraints=self.constraints,
            max_leverage=self.max_leverage,
            micro=self.micro_config,
            bot_id=bot_id,
            bot_idx=0,
        )
        self._state = new_state
        # Strictly causal: update ATR[t+1] ONLY after resolving bar t+1.
        self._vol_estimator.update(candle_next)
        return report

    def step_single(
        self,
        account: AccountState,
        decision: AgentDecision,
        timing: TimingGenes,
        current_step: MarketStepView,
        next_step: MarketStepView,
        causal_atr_t: float,
        causal_atr_pct_t: float,
        bot_id: str = "",
    ) -> tuple[AccountState, StepExecutionReport]:
        """Stateless SimulatorProtocol step using explicit causal ATR[t]."""
        return _step_account_scalar(
            account=account,
            decision=decision,
            timing=timing,
            prev_close=current_step.candle_1m.close,
            candle_next=next_step.candle_1m,
            step_idx=next_step.step_idx,
            is_funding_step=next_step.is_funding_step,
            causal_atr_t=causal_atr_t,
            causal_atr_pct_t=causal_atr_pct_t,
            constraints=self.constraints,
            max_leverage=self.max_leverage,
            micro=self.micro_config,
            bot_id=bot_id,
            bot_idx=0,
        )

    def step_batch(
        self,
        accounts: Sequence[AccountState],
        decisions: BatchedDecisions | Sequence[AgentDecision],
        timings: Sequence[TimingGenes],
        current_step: MarketStepView,
        next_step: MarketStepView,
        causal_atr_t: float,
        causal_atr_pct_t: float,
        bot_ids: Sequence[str] | None = None,
    ) -> tuple[list[AccountState], list[StepExecutionReport]]:
        """SimulatorProtocol batch step across explicit account list."""
        dec_list = _decisions_to_list(decisions)
        if not (len(accounts) == len(dec_list) == len(timings)):
            raise ValueError("accounts, decisions, and timings must have identical length")
        out_accounts: list[AccountState] = []
        out_reports: list[StepExecutionReport] = []
        for idx, (acc, dec, tim) in enumerate(zip(accounts, dec_list, timings, strict=True)):
            bid = bot_ids[idx] if bot_ids is not None else f"bot_{idx}"
            next_acc, rep = _step_account_scalar(
                account=acc,
                decision=dec,
                timing=tim,
                prev_close=current_step.candle_1m.close,
                candle_next=next_step.candle_1m,
                step_idx=next_step.step_idx,
                is_funding_step=next_step.is_funding_step,
                causal_atr_t=causal_atr_t,
                causal_atr_pct_t=causal_atr_pct_t,
                constraints=self.constraints,
                max_leverage=self.max_leverage,
                micro=self.micro_config,
                bot_id=bid,
                bot_idx=idx,
            )
            out_accounts.append(next_acc)
            out_reports.append(rep)
        return out_accounts, out_reports


class BatchedSimulatorEngine:
    """Contiguous float64 batched USDT-M perpetual simulator with M3 ecology hooks."""

    def __init__(
        self,
        batch_size: int,
        constraints: PairConstraints,
        initial_capital: float = 100.0,
        max_leverage: float | None = None,
        micro_config: MicrostructureConfig | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self.constraints = constraints
        self.initial_capital = float(initial_capital)
        self.max_leverage = (
            clamp_leverage(max_leverage, constraints)
            if max_leverage is not None
            else constraints.max_leverage
        )
        self.micro_config = micro_config if micro_config is not None else MicrostructureConfig()
        self._vol_estimator = CausalVolatilityEstimator(period=self.micro_config.atr_period)

        # Contiguous float64 / int64 / bool arrays of shape (B,)
        self.wallet_balance = np.full(batch_size, self.initial_capital, dtype=np.float64)
        self.equity = np.full(batch_size, self.initial_capital, dtype=np.float64)
        self.peak_equity = np.full(batch_size, self.initial_capital, dtype=np.float64)
        self.entry_wallet_balance = np.full(batch_size, self.initial_capital, dtype=np.float64)
        self.position_side = np.zeros(batch_size, dtype=np.int8)
        self.position_qty = np.zeros(batch_size, dtype=np.float64)
        self.entry_price = np.zeros(batch_size, dtype=np.float64)
        self.sl_price = np.full(batch_size, np.nan, dtype=np.float64)
        self.tp_price = np.full(batch_size, np.nan, dtype=np.float64)
        self.liq_price = np.full(batch_size, np.nan, dtype=np.float64)
        self.hold_candles = np.zeros(batch_size, dtype=np.int32)
        self.cooldown_remaining = np.zeros(batch_size, dtype=np.int32)
        self.total_trades = np.zeros(batch_size, dtype=np.int32)
        self.inactive_candles = np.zeros(batch_size, dtype=np.int32)
        self.liquidated = np.zeros(batch_size, dtype=bool)

    @property
    def causal_atr(self) -> float:
        return self._vol_estimator.atr

    @property
    def causal_atr_pct(self) -> float:
        return self._vol_estimator.atr_pct

    def initial_account(self) -> AccountState:
        return AccountState(
            wallet_balance=self.initial_capital,
            equity=self.initial_capital,
            peak_equity=self.initial_capital,
            entry_wallet_balance=self.initial_capital,
        )

    def seed_volatility(self, initial_candle: Candle1m) -> float:
        """Initialize causal ATR using candle 0 BEFORE any decision."""
        return self._vol_estimator.update(initial_candle)

    def switch_asset(
        self,
        new_constraints: PairConstraints,
        close_price: float,
        step_idx: int,
        ts_ms: int,
        bot_ids: Sequence[str] | None = None,
    ) -> list[StepExecutionReport]:
        """Mark-to-market flatten open positions cleanly and switch symbol constraints.

        Used by multi-asset curriculum training so bots never experience artificial price
        jumps between assets (e.g., BTC -> SOL) while preserving earned wallet balances.
        """
        B = self.batch_size
        reports: list[StepExecutionReport] = []
        px = float(close_price)
        for i in range(B):
            bid = bot_ids[i] if bot_ids is not None else f"bot_{i}"
            events: list[TradeEvent] = []
            closed_returns: list[float] = []
            if not self.liquidated[i] and self.position_side[i] != 0 and self.position_qty[i] > 0.0:
                side_int = int(self.position_side[i])
                qty = float(self.position_qty[i])
                entry = float(self.entry_price[i])
                gross_pnl = float(side_int) * qty * (px - entry)
                prev_wb = float(self.wallet_balance[i])
                entry_wb = max(float(self.entry_wallet_balance[i]), 1e-8)
                new_wb = max(0.0, prev_wb + gross_pnl)
                ret_pct = (new_wb - entry_wb) / entry_wb
                self.wallet_balance[i] = new_wb
                self.equity[i] = new_wb
                if new_wb > self.peak_equity[i]:
                    self.peak_equity[i] = new_wb
                self.position_side[i] = 0
                self.position_qty[i] = 0.0
                self.entry_price[i] = 0.0
                self.sl_price[i] = np.nan
                self.tp_price[i] = np.nan
                self.liq_price[i] = np.nan
                self.hold_candles[i] = 0
                self.total_trades[i] += 1
                self.entry_wallet_balance[i] = new_wb
                if new_wb <= 0.0:
                    self.liquidated[i] = True
                closed_returns.append(float(ret_pct))
                events.append(
                    TradeEvent(
                        step_idx=int(step_idx),
                        ts_ms=int(ts_ms),
                        bot_id=bid,
                        bot_idx=i,
                        event_type="close",
                        side=PositionSide(side_int),
                        order_type=OrderType.MARKET,
                        qty=qty,
                        price=px,
                        fee_paid=0.0,
                        slippage_cost=0.0,
                        funding_delta=0.0,
                        realized_pnl=float(gross_pnl),
                        return_pct=float(ret_pct),
                        is_maker=False,
                    )
                )
            reports.append(
                StepExecutionReport(
                    step_idx=int(step_idx),
                    ts_ms=int(ts_ms),
                    funding_applied=0.0,
                    events=tuple(events),
                    closed_trade_returns=tuple(closed_returns),
                    equity_after=float(self.equity[i]),
                    wallet_balance_after=float(self.wallet_balance[i]),
                    liquidated=bool(self.liquidated[i]),
                )
            )

        self.constraints = new_constraints
        self.max_leverage = clamp_leverage(self.max_leverage, new_constraints)
        self._vol_estimator.reset()
        return reports

    def get_state(self) -> dict[str, object]:
        """Serialize batched simulator arrays and volatility estimator for checkpointing."""
        return {
            "batch_size": self.batch_size,
            "initial_capital": self.initial_capital,
            "max_leverage": self.max_leverage,
            "symbol": self.constraints.symbol,
            "vol_estimator": self._vol_estimator.get_state(),
            "wallet_balance": self.wallet_balance.tolist(),
            "equity": self.equity.tolist(),
            "peak_equity": self.peak_equity.tolist(),
            "entry_wallet_balance": self.entry_wallet_balance.tolist(),
            "position_side": self.position_side.tolist(),
            "position_qty": self.position_qty.tolist(),
            "entry_price": self.entry_price.tolist(),
            "sl_price": [None if np.isnan(x) else float(x) for x in self.sl_price],
            "tp_price": [None if np.isnan(x) else float(x) for x in self.tp_price],
            "liq_price": [None if np.isnan(x) else float(x) for x in self.liq_price],
            "hold_candles": self.hold_candles.tolist(),
            "cooldown_remaining": self.cooldown_remaining.tolist(),
            "total_trades": self.total_trades.tolist(),
            "inactive_candles": self.inactive_candles.tolist(),
            "liquidated": self.liquidated.tolist(),
        }

    def set_state(self, state: dict[str, object]) -> None:
        """Restore batched simulator arrays and volatility estimator from a checkpoint."""
        vol_state = state.get("vol_estimator")
        if isinstance(vol_state, dict):
            self._vol_estimator.set_state(vol_state)

        def _f64_opt(key: str) -> np.ndarray:
            raw = state[key]
            assert isinstance(raw, list)
            return np.array([np.nan if v is None else float(v) for v in raw], dtype=np.float64)

        self.wallet_balance = np.asarray(state["wallet_balance"], dtype=np.float64)
        self.equity = np.asarray(state["equity"], dtype=np.float64)
        self.peak_equity = np.asarray(state["peak_equity"], dtype=np.float64)
        self.entry_wallet_balance = np.asarray(state["entry_wallet_balance"], dtype=np.float64)
        self.position_side = np.asarray(state["position_side"], dtype=np.int8)
        self.position_qty = np.asarray(state["position_qty"], dtype=np.float64)
        self.entry_price = np.asarray(state["entry_price"], dtype=np.float64)
        self.sl_price = _f64_opt("sl_price")
        self.tp_price = _f64_opt("tp_price")
        self.liq_price = _f64_opt("liq_price")
        self.hold_candles = np.asarray(state["hold_candles"], dtype=np.int32)
        self.cooldown_remaining = np.asarray(state["cooldown_remaining"], dtype=np.int32)
        self.total_trades = np.asarray(state["total_trades"], dtype=np.int32)
        self.inactive_candles = np.asarray(state["inactive_candles"], dtype=np.int32)
        self.liquidated = np.asarray(state["liquidated"], dtype=bool)

    def reset_slots(
        self,
        slot_indices: Sequence[int] | np.ndarray,
        initial_capital: float | None = None,
    ) -> None:
        """Reset specified dead/replaced slots to fresh initial capital (M3 hook)."""
        idx = np.asarray(slot_indices, dtype=np.int64)
        if idx.size == 0:
            return
        cap = self.initial_capital if initial_capital is None else float(initial_capital)
        self.wallet_balance[idx] = cap
        self.equity[idx] = cap
        self.peak_equity[idx] = cap
        self.entry_wallet_balance[idx] = cap
        self.position_side[idx] = 0
        self.position_qty[idx] = 0.0
        self.entry_price[idx] = 0.0
        self.sl_price[idx] = np.nan
        self.tp_price[idx] = np.nan
        self.liq_price[idx] = np.nan
        self.hold_candles[idx] = 0
        self.cooldown_remaining[idx] = 0
        self.total_trades[idx] = 0
        self.inactive_candles[idx] = 0
        self.liquidated[idx] = False

    def apply_metabolic_drain(self, drains: np.ndarray) -> None:
        """Apply per-slot metabolic decay (M3 hook) and clamp >= 0.0."""
        drain_arr = np.asarray(drains, dtype=np.float64)
        if drain_arr.shape != (self.batch_size,):
            raise ValueError(f"drains shape {drain_arr.shape} != ({self.batch_size},)")
        mask = (~self.liquidated) & (drain_arr > 0.0)
        if not np.any(mask):
            return

        old_wb = self.wallet_balance.copy()
        self.wallet_balance[mask] = np.maximum(0.0, old_wb[mask] - drain_arr[mask])
        applied_drain = np.maximum(0.0, old_wb - self.wallet_balance)

        flat_mask = mask & (self.position_side == 0)
        if np.any(flat_mask):
            self.equity[flat_mask] = self.wallet_balance[flat_mask]
            dead_flat = flat_mask & (self.wallet_balance <= 0.0)
            self.liquidated[dead_flat] = True

        open_mask = mask & (self.position_side != 0)
        if np.any(open_mask):
            self.equity[open_mask] = np.maximum(
                0.0, self.equity[open_mask] - applied_drain[open_mask]
            )
            dead_open = open_mask & ((self.wallet_balance <= 0.0) | (self.equity <= 0.0))
            if np.any(dead_open):
                self.wallet_balance[dead_open] = 0.0
                self.equity[dead_open] = 0.0
                self.position_side[dead_open] = 0
                self.position_qty[dead_open] = 0.0
                self.entry_price[dead_open] = 0.0
                self.sl_price[dead_open] = np.nan
                self.tp_price[dead_open] = np.nan
                self.liq_price[dead_open] = np.nan
                self.hold_candles[dead_open] = 0
                self.liquidated[dead_open] = True
                self.total_trades[dead_open] += 1

            surv_open = open_mask & (~dead_open)
            if np.any(surv_open):
                k = self.constraints.maint_margin_rate + self.constraints.taker_fee
                for i in np.flatnonzero(surv_open):
                    side_i = int(self.position_side[i])
                    qty_i = float(self.position_qty[i])
                    entry_i = float(self.entry_price[i])
                    wb_i = float(self.wallet_balance[i])
                    if side_i == 1:
                        self.liq_price[i] = max(0.0, (entry_i - wb_i / qty_i) / (1.0 - k))
                    else:
                        self.liq_price[i] = max(0.0, (entry_i + wb_i / qty_i) / (1.0 + k))

    def snapshots(self) -> list[AccountState]:
        """Return B AccountState objects reflecting current float64 array state."""
        out: list[AccountState] = []
        for i in range(self.batch_size):
            sl_val = None if np.isnan(self.sl_price[i]) else float(self.sl_price[i])
            tp_val = None if np.isnan(self.tp_price[i]) else float(self.tp_price[i])
            liq_val = None if np.isnan(self.liq_price[i]) else float(self.liq_price[i])
            out.append(
                AccountState(
                    wallet_balance=float(self.wallet_balance[i]),
                    equity=float(self.equity[i]),
                    peak_equity=float(self.peak_equity[i]),
                    position_side=PositionSide(int(self.position_side[i])),
                    position_qty=float(self.position_qty[i]),
                    entry_price=float(self.entry_price[i]),
                    sl_price=sl_val,
                    tp_price=tp_val,
                    liq_price=liq_val,
                    hold_candles=int(self.hold_candles[i]),
                    cooldown_remaining=int(self.cooldown_remaining[i]),
                    total_trades=int(self.total_trades[i]),
                    liquidated=bool(self.liquidated[i]),
                    inactive_candles=int(self.inactive_candles[i]),
                    entry_wallet_balance=float(self.entry_wallet_balance[i]),
                )
            )
        return out

    def _round_qty_vec(self, raw_qty: np.ndarray) -> np.ndarray:
        step = self.constraints.step_size
        steps = np.floor(raw_qty / step + 1e-12)
        out = np.round(steps * step, 10)
        return np.where((raw_qty > 0.0) & (steps > 0.0) & np.isfinite(raw_qty), out, 0.0)

    def _round_price_vec(self, raw_price: np.ndarray) -> np.ndarray:
        tick = self.constraints.tick_size
        ticks = np.round(raw_price / tick)
        out = np.round(ticks * tick, 10)
        return np.where(
            (raw_price > 0.0) & np.isfinite(raw_price),
            np.where(ticks > 0.0, out, round(tick, 10)),
            0.0,
        )

    def step(
        self,
        decisions: BatchedDecisions | Sequence[AgentDecision],
        timing_genes: Sequence[TimingGenes],
        prev_close: float,
        candle_next: Candle1m,
        step_idx: int,
        is_funding_step: bool | None = None,
        bot_ids: Sequence[str] | None = None,
    ) -> list[StepExecutionReport]:
        """Advance all B internal float64 slots by one causal bar t -> t+1."""
        B = self.batch_size
        if len(timing_genes) != B:
            raise ValueError(f"timing_genes length {len(timing_genes)} != {B}")

        # Extract decision vectors cleanly into float64 / int8 / bool NumPy arrays
        if isinstance(decisions, BatchedDecisions):
            dec_dir = decisions.direction.detach().cpu().numpy().astype(np.int8, copy=False)
            dec_size = decisions.size_pct.detach().cpu().numpy().astype(np.float64, copy=False)
            dec_otype = decisions.order_type.detach().cpu().numpy().astype(np.int8, copy=False)
            dec_offset = (
                decisions.limit_offset_atr.detach().cpu().numpy().astype(np.float64, copy=False)
            )
            dec_po = decisions.post_only.detach().cpu().numpy().astype(bool, copy=False)
            dec_sl = decisions.sl_atr_mult.detach().cpu().numpy().astype(np.float64, copy=False)
            dec_tp = decisions.tp_atr_mult.detach().cpu().numpy().astype(np.float64, copy=False)
        else:
            if len(decisions) != B:
                raise ValueError(f"decisions length {len(decisions)} != {B}")
            dec_dir = np.array([int(d.direction) for d in decisions], dtype=np.int8)
            dec_size = np.array([d.size_pct for d in decisions], dtype=np.float64)
            dec_otype = np.array(
                [1 if d.order_type == OrderType.LIMIT else 0 for d in decisions], dtype=np.int8
            )
            dec_offset = np.array([d.limit_offset_atr for d in decisions], dtype=np.float64)
            dec_po = np.array([d.post_only for d in decisions], dtype=bool)
            dec_sl = np.array([d.sl_atr_mult for d in decisions], dtype=np.float64)
            dec_tp = np.array([d.tp_atr_mult for d in decisions], dtype=np.float64)

        min_hold = np.array([t.min_hold_candles for t in timing_genes], dtype=np.int32)
        max_hold = np.array([t.max_hold_candles for t in timing_genes], dtype=np.int32)
        cd_genes = np.array([t.cooldown_candles for t in timing_genes], dtype=np.int32)

        funding_flag = (
            (candle_next.ts_ms % self.constraints.funding_interval_ms == 0)
            if is_funding_step is None
            else is_funding_step
        )
        causal_atr_t = self._vol_estimator.atr
        causal_atr_pct_t = self._vol_estimator.atr_pct

        maker_fee, taker_fee = _resolve_fees(self.constraints, self.micro_config)
        eff_lev = self.max_leverage
        k_mmr = self.constraints.maint_margin_rate + self.constraints.taker_fee
        slip_rate = compute_slippage_rate(
            causal_atr_pct_t,
            base_slippage=self.micro_config.base_slippage,
            vol_slippage_k=self.micro_config.vol_slippage_k,
            max_slippage=self.micro_config.max_slippage,
            multiplier=self.micro_config.slippage_multiplier,
        )
        half_spr_rate = half_spread_rate(candle_next.spread_bps)
        eff_atr = causal_atr_t if causal_atr_t > 0.0 else self.constraints.tick_size

        mkt_long_px = market_fill_price(
            PositionSide.LONG, candle_next.open, candle_next.spread_bps, slip_rate
        )
        mkt_short_px = market_fill_price(
            PositionSide.SHORT, candle_next.open, candle_next.spread_bps, slip_rate
        )

        slot_events: list[list[TradeEvent]] = [[] for _ in range(B)]
        slot_returns: list[list[float]] = [[] for _ in range(B)]
        funding_arr = np.zeros(B, dtype=np.float64)

        active = (~self.liquidated) & (self.wallet_balance > 0.0)
        dead = ~active
        if np.any(dead):
            self.wallet_balance[dead] = 0.0
            self.equity[dead] = 0.0
            self.position_side[dead] = 0
            self.position_qty[dead] = 0.0
            self.entry_price[dead] = 0.0
            self.sl_price[dead] = np.nan
            self.tp_price[dead] = np.nan
            self.liq_price[dead] = np.nan
            self.liquidated[dead] = True

        # Phase 1: Timing Gate
        has_pos = active & (self.position_side != 0)
        force_close = has_pos & (self.hold_candles >= max_hold)
        hold_locked = has_pos & (~force_close) & (self.hold_candles < min_hold)
        cd_locked = active & (~has_pos) & (self.cooldown_remaining > 0)

        target_dir = dec_dir.copy()
        target_dir[force_close] = 0
        target_dir[hold_locked] = self.position_side[hold_locked]
        target_dir[cd_locked] = 0
        target_dir[~active] = 0

        # Phase 2: 8h Funding at Open[t+1]
        if funding_flag and np.any(has_pos) and candle_next.funding_rate != 0.0:
            f_idx = np.flatnonzero(has_pos)
            f_pnls = (
                -self.position_side[f_idx].astype(np.float64)
                * self.position_qty[f_idx]
                * candle_next.open
                * candle_next.funding_rate
            )
            self.wallet_balance[f_idx] += f_pnls
            funding_arr[f_idx] = f_pnls
            for j, np_idx in enumerate(f_idx):
                idx = int(np_idx)
                bid = bot_ids[idx] if bot_ids is not None else f"bot_{idx}"
                slot_events[idx].append(
                    TradeEvent(
                        step_idx=step_idx,
                        ts_ms=candle_next.ts_ms,
                        bot_id=bid,
                        bot_idx=idx,
                        event_type="funding",
                        side=PositionSide(int(self.position_side[idx])),
                        order_type=OrderType.MARKET,
                        qty=float(self.position_qty[idx]),
                        price=candle_next.open,
                        funding_delta=float(f_pnls[j]),
                        realized_pnl=float(f_pnls[j]),
                    )
                )

            liq_fund = has_pos & (self.wallet_balance <= 0.0)
            if np.any(liq_fund):
                for np_idx in np.flatnonzero(liq_fund):
                    idx = int(np_idx)
                    bid = bot_ids[idx] if bot_ids is not None else f"bot_{idx}"
                    c_qty = float(self.position_qty[idx])
                    c_side = PositionSide(int(self.position_side[idx]))
                    slot_returns[idx].append(-1.0)
                    slot_events[idx].append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bid,
                            bot_idx=idx,
                            event_type="liquidation",
                            side=c_side,
                            order_type=OrderType.MARKET,
                            qty=c_qty,
                            price=candle_next.open,
                            return_pct=-1.0,
                        )
                    )
                self.wallet_balance[liq_fund] = 0.0
                self.equity[liq_fund] = 0.0
                self.position_side[liq_fund] = 0
                self.position_qty[liq_fund] = 0.0
                self.entry_price[liq_fund] = 0.0
                self.sl_price[liq_fund] = np.nan
                self.tp_price[liq_fund] = np.nan
                self.liq_price[liq_fund] = np.nan
                self.hold_candles[liq_fund] = 0
                self.liquidated[liq_fund] = True
                self.total_trades[liq_fund] += 1
                active[liq_fund] = False
                has_pos[liq_fund] = False

            surv = has_pos & active
            if np.any(surv):
                s_idx = np.flatnonzero(surv)
                s_side = self.position_side[s_idx]
                long_s = s_side == 1
                wb_s = self.wallet_balance[s_idx]
                qty_s = self.position_qty[s_idx]
                ent_s = self.entry_price[s_idx]
                new_liq = np.where(
                    long_s,
                    np.maximum(0.0, (ent_s - wb_s / qty_s) / (1.0 - k_mmr)),
                    np.maximum(0.0, (ent_s + wb_s / qty_s) / (1.0 + k_mmr)),
                )
                self.liq_price[s_idx] = new_liq

        # Phase 3: Order Execution
        entered_passive = np.zeros(B, dtype=bool)
        activity = np.zeros(B, dtype=bool)
        deferred_close = np.zeros(B, dtype=bool)
        deferred_close_px = np.zeros(B, dtype=np.float64)

        # 3A: Close or Flip
        need_exit = active & (self.position_side != 0) & (target_dir != self.position_side)
        if np.any(need_exit):
            is_flip = need_exit & (target_dir == -self.position_side)
            mkt_exit = need_exit & (force_close | is_flip | (dec_otype == 0))
            if np.any(mkt_exit):
                for i in np.flatnonzero(mkt_exit):
                    p_side = int(self.position_side[i])
                    close_side = PositionSide(-p_side)
                    exit_px = mkt_long_px if close_side == PositionSide.LONG else mkt_short_px
                    qty = float(self.position_qty[i])
                    gross_pnl = float(p_side) * qty * (exit_px - float(self.entry_price[i]))
                    fee = qty * exit_px * taker_fee
                    slip_cost = qty * abs(exit_px - candle_next.open)
                    self.wallet_balance[i] = max(
                        0.0, float(self.wallet_balance[i]) + gross_pnl - fee
                    )
                    ret_pct = (
                        float(self.wallet_balance[i]) - float(self.entry_wallet_balance[i])
                    ) / max(float(self.entry_wallet_balance[i]), 1e-8)
                    slot_returns[i].append(ret_pct)
                    bid = bot_ids[int(i)] if bot_ids is not None else f"bot_{int(i)}"
                    slot_events[i].append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bid,
                            bot_idx=int(i),
                            event_type="close",
                            side=PositionSide(p_side),
                            order_type=OrderType.MARKET,
                            qty=qty,
                            price=exit_px,
                            fee_paid=fee,
                            slippage_cost=slip_cost,
                            realized_pnl=gross_pnl - fee,
                            return_pct=ret_pct,
                            is_maker=False,
                        )
                    )
                self.position_side[mkt_exit] = 0
                self.position_qty[mkt_exit] = 0.0
                self.entry_price[mkt_exit] = 0.0
                self.sl_price[mkt_exit] = np.nan
                self.tp_price[mkt_exit] = np.nan
                self.liq_price[mkt_exit] = np.nan
                self.hold_candles[mkt_exit] = 0
                self.cooldown_remaining[mkt_exit] = cd_genes[mkt_exit]
                self.total_trades[mkt_exit] += 1
                activity[mkt_exit] = True

            lim_exit = need_exit & (~mkt_exit)
            if np.any(lim_exit):
                for i in np.flatnonzero(lim_exit):
                    p_side = int(self.position_side[i])
                    close_side = PositionSide(-p_side)
                    raw_lim = prev_close + float(p_side) * float(dec_offset[i]) * eff_atr
                    lim_px = self.constraints.round_price(raw_lim)
                    bid = bot_ids[int(i)] if bot_ids is not None else f"bot_{int(i)}"
                    if lim_px <= 0.0:
                        slot_events[i].append(
                            TradeEvent(
                                step_idx=step_idx,
                                ts_ms=candle_next.ts_ms,
                                bot_id=bid,
                                bot_idx=int(i),
                                event_type="rejected_limit",
                                side=close_side,
                                order_type=OrderType.LIMIT,
                                qty=float(self.position_qty[i]),
                                price=0.0,
                            )
                        )
                        continue
                    filled, fill_px, is_maker, rejected_po = evaluate_limit_order(
                        close_side, lim_px, bool(dec_po[i]), candle_next, slip_rate
                    )
                    if rejected_po:
                        slot_events[i].append(
                            TradeEvent(
                                step_idx=step_idx,
                                ts_ms=candle_next.ts_ms,
                                bot_id=bid,
                                bot_idx=int(i),
                                event_type="rejected_limit",
                                side=close_side,
                                order_type=OrderType.LIMIT,
                                qty=float(self.position_qty[i]),
                                price=lim_px,
                            )
                        )
                    elif filled and not is_maker:
                        qty = float(self.position_qty[i])
                        gross_pnl = float(p_side) * qty * (fill_px - float(self.entry_price[i]))
                        fee = qty * fill_px * taker_fee
                        slip_cost = qty * abs(fill_px - candle_next.open)
                        self.wallet_balance[i] = max(
                            0.0, float(self.wallet_balance[i]) + gross_pnl - fee
                        )
                        ret_pct = (
                            float(self.wallet_balance[i]) - float(self.entry_wallet_balance[i])
                        ) / max(float(self.entry_wallet_balance[i]), 1e-8)
                        slot_returns[i].append(ret_pct)
                        slot_events[i].append(
                            TradeEvent(
                                step_idx=step_idx,
                                ts_ms=candle_next.ts_ms,
                                bot_id=bid,
                                bot_idx=int(i),
                                event_type="close",
                                side=PositionSide(p_side),
                                order_type=OrderType.LIMIT,
                                qty=qty,
                                price=fill_px,
                                fee_paid=fee,
                                slippage_cost=slip_cost,
                                realized_pnl=gross_pnl - fee,
                                return_pct=ret_pct,
                                is_maker=False,
                            )
                        )
                        self.position_side[i] = 0
                        self.position_qty[i] = 0.0
                        self.entry_price[i] = 0.0
                        self.sl_price[i] = np.nan
                        self.tp_price[i] = np.nan
                        self.liq_price[i] = np.nan
                        self.hold_candles[i] = 0
                        self.cooldown_remaining[i] = cd_genes[i]
                        self.total_trades[i] += 1
                        activity[i] = True
                    elif filled and is_maker:
                        deferred_close[i] = True
                        deferred_close_px[i] = fill_px

        # 3B: Open new position (for currently flat slots wanting target_dir != 0)
        want_open = (
            active
            & (self.position_side == 0)
            & (target_dir != 0)
            & (self.wallet_balance > 0.0)
            & (dec_size > 0.0)
        )
        if np.any(want_open):
            for i in np.flatnonzero(want_open):
                t_dir = PositionSide(int(target_dir[i]))
                bid = bot_ids[int(i)] if bot_ids is not None else f"bot_{int(i)}"
                open_filled = False
                exec_px = 0.0
                fee_rate = taker_fee
                is_passive = False
                slip_cost = 0.0

                if dec_otype[i] == 0:
                    open_filled = True
                    exec_px = mkt_long_px if t_dir == PositionSide.LONG else mkt_short_px
                    fee_rate = taker_fee
                    is_passive = False
                    slip_cost = abs(exec_px - candle_next.open)
                    otype = OrderType.MARKET
                else:
                    otype = OrderType.LIMIT
                    raw_lim = prev_close - float(int(t_dir)) * float(dec_offset[i]) * eff_atr
                    lim_px = self.constraints.round_price(raw_lim)
                    if lim_px <= 0.0:
                        slot_events[i].append(
                            TradeEvent(
                                step_idx=step_idx,
                                ts_ms=candle_next.ts_ms,
                                bot_id=bid,
                                bot_idx=int(i),
                                event_type="rejected_limit",
                                side=t_dir,
                                order_type=OrderType.LIMIT,
                                qty=0.0,
                                price=0.0,
                            )
                        )
                    else:
                        filled, fill_px, is_maker, rejected_po = evaluate_limit_order(
                            t_dir, lim_px, bool(dec_po[i]), candle_next, slip_rate
                        )
                        if rejected_po:
                            slot_events[i].append(
                                TradeEvent(
                                    step_idx=step_idx,
                                    ts_ms=candle_next.ts_ms,
                                    bot_id=bid,
                                    bot_idx=int(i),
                                    event_type="rejected_limit",
                                    side=t_dir,
                                    order_type=OrderType.LIMIT,
                                    qty=0.0,
                                    price=lim_px,
                                )
                            )
                        elif filled:
                            open_filled = True
                            exec_px = fill_px
                            fee_rate = maker_fee if is_maker else taker_fee
                            is_passive = is_maker
                            slip_cost = 0.0 if is_maker else abs(exec_px - candle_next.open)

                if open_filled:
                    wb_i = float(self.wallet_balance[i])
                    qty = compute_order_qty(
                        wb_i, eff_lev, float(dec_size[i]), exec_px, fee_rate, self.constraints
                    )
                    if qty == 0.0:
                        slot_events[i].append(
                            TradeEvent(
                                step_idx=step_idx,
                                ts_ms=candle_next.ts_ms,
                                bot_id=bid,
                                bot_idx=int(i),
                                event_type="rejected_min_notional",
                                side=t_dir,
                                order_type=otype,
                                qty=0.0,
                                price=exec_px,
                            )
                        )
                    else:
                        self.entry_wallet_balance[i] = wb_i
                        entry_fee = qty * exec_px * fee_rate
                        self.wallet_balance[i] = max(0.0, wb_i - entry_fee)
                        self.position_side[i] = int(t_dir)
                        self.position_qty[i] = qty
                        self.entry_price[i] = exec_px
                        raw_sl = exec_px - float(int(t_dir)) * float(dec_sl[i]) * eff_atr
                        raw_tp = exec_px + float(int(t_dir)) * float(dec_tp[i]) * eff_atr
                        self.sl_price[i] = max(
                            self.constraints.tick_size, self.constraints.round_price(raw_sl)
                        )
                        self.tp_price[i] = max(
                            self.constraints.tick_size, self.constraints.round_price(raw_tp)
                        )
                        liq_val = compute_liquidation_price(
                            t_dir, exec_px, qty, float(self.wallet_balance[i]), self.constraints
                        )
                        self.liq_price[i] = np.nan if liq_val is None else liq_val
                        self.hold_candles[i] = 0
                        activity[i] = True
                        entered_passive[i] = is_passive
                        slot_events[i].append(
                            TradeEvent(
                                step_idx=step_idx,
                                ts_ms=candle_next.ts_ms,
                                bot_id=bid,
                                bot_idx=int(i),
                                event_type="open",
                                side=t_dir,
                                order_type=otype,
                                qty=qty,
                                price=exec_px,
                                fee_paid=entry_fee,
                                slippage_cost=qty * slip_cost,
                                realized_pnl=-entry_fee,
                                return_pct=0.0,
                                is_maker=is_passive,
                            )
                        )

        # Phase 4: Intra-Bar Brackets (Liquidation -> SL -> Deferred Limit / TP)
        in_pos = active & (self.position_side != 0)
        if np.any(in_pos):
            # Check 1: Hard Liquidation
            has_liq = in_pos & (~np.isnan(self.liq_price)) & (self.liq_price > 0.0)
            liq_hit = has_liq & (
                ((self.position_side == 1) & (candle_next.low <= self.liq_price))
                | ((self.position_side == -1) & (candle_next.high >= self.liq_price))
            )
            if np.any(liq_hit):
                for i in np.flatnonzero(liq_hit):
                    p_side = int(self.position_side[i])
                    liq_px = float(self.liq_price[i])
                    exit_px = (
                        min(candle_next.open, liq_px)
                        if p_side == 1
                        else max(candle_next.open, liq_px)
                    )
                    qty = float(self.position_qty[i])
                    gross_pnl = float(p_side) * qty * (exit_px - float(self.entry_price[i]))
                    fee = qty * exit_px * taker_fee
                    self.wallet_balance[i] = max(
                        0.0, float(self.wallet_balance[i]) + gross_pnl - fee
                    )
                    ret_pct = (
                        float(self.wallet_balance[i]) - float(self.entry_wallet_balance[i])
                    ) / max(float(self.entry_wallet_balance[i]), 1e-8)
                    slot_returns[i].append(ret_pct)
                    bid = bot_ids[int(i)] if bot_ids is not None else f"bot_{int(i)}"
                    slot_events[i].append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bid,
                            bot_idx=int(i),
                            event_type="liquidation",
                            side=PositionSide(p_side),
                            order_type=OrderType.MARKET,
                            qty=qty,
                            price=exit_px,
                            fee_paid=fee,
                            realized_pnl=gross_pnl - fee,
                            return_pct=ret_pct,
                            is_maker=False,
                        )
                    )
                self.position_side[liq_hit] = 0
                self.position_qty[liq_hit] = 0.0
                self.entry_price[liq_hit] = 0.0
                self.sl_price[liq_hit] = np.nan
                self.tp_price[liq_hit] = np.nan
                self.liq_price[liq_hit] = np.nan
                self.hold_candles[liq_hit] = 0
                self.liquidated[liq_hit] = True
                self.total_trades[liq_hit] += 1
                activity[liq_hit] = True
                in_pos[liq_hit] = False

            # Check 2: Stop-Loss (ALWAYS before TP)
            has_sl = in_pos & (~np.isnan(self.sl_price))
            sl_hit = has_sl & (
                ((self.position_side == 1) & (candle_next.low <= self.sl_price))
                | ((self.position_side == -1) & (candle_next.high >= self.sl_price))
            )
            if np.any(sl_hit):
                sl_fee_rate = taker_fee if self.micro_config.sl_uses_taker_fee else maker_fee
                for i in np.flatnonzero(sl_hit):
                    p_side = int(self.position_side[i])
                    sl_px = float(self.sl_price[i])
                    if p_side == 1:
                        trig = min(candle_next.open, sl_px)
                        exit_px = trig * (1.0 - half_spr_rate - slip_rate)
                    else:
                        trig = max(candle_next.open, sl_px)
                        exit_px = trig * (1.0 + half_spr_rate + slip_rate)
                    qty = float(self.position_qty[i])
                    gross_pnl = float(p_side) * qty * (exit_px - float(self.entry_price[i]))
                    fee = qty * exit_px * sl_fee_rate
                    slip_cost = qty * abs(exit_px - trig)
                    self.wallet_balance[i] = max(
                        0.0, float(self.wallet_balance[i]) + gross_pnl - fee
                    )
                    ret_pct = (
                        float(self.wallet_balance[i]) - float(self.entry_wallet_balance[i])
                    ) / max(float(self.entry_wallet_balance[i]), 1e-8)
                    slot_returns[i].append(ret_pct)
                    bid = bot_ids[int(i)] if bot_ids is not None else f"bot_{int(i)}"
                    slot_events[i].append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bid,
                            bot_idx=int(i),
                            event_type="sl",
                            side=PositionSide(p_side),
                            order_type=OrderType.MARKET,
                            qty=qty,
                            price=exit_px,
                            fee_paid=fee,
                            slippage_cost=slip_cost,
                            realized_pnl=gross_pnl - fee,
                            return_pct=ret_pct,
                            is_maker=not self.micro_config.sl_uses_taker_fee,
                        )
                    )
                self.position_side[sl_hit] = 0
                self.position_qty[sl_hit] = 0.0
                self.entry_price[sl_hit] = 0.0
                self.sl_price[sl_hit] = np.nan
                self.tp_price[sl_hit] = np.nan
                self.liq_price[sl_hit] = np.nan
                self.hold_candles[sl_hit] = 0
                self.cooldown_remaining[sl_hit] = cd_genes[sl_hit]
                self.total_trades[sl_hit] += 1
                activity[sl_hit] = True
                in_pos[sl_hit] = False

            # Check 3A: Deferred passive limit close
            def_hit = in_pos & deferred_close
            if np.any(def_hit):
                for i in np.flatnonzero(def_hit):
                    p_side = int(self.position_side[i])
                    exit_px = float(deferred_close_px[i])
                    qty = float(self.position_qty[i])
                    gross_pnl = float(p_side) * qty * (exit_px - float(self.entry_price[i]))
                    fee = qty * exit_px * maker_fee
                    self.wallet_balance[i] = max(
                        0.0, float(self.wallet_balance[i]) + gross_pnl - fee
                    )
                    ret_pct = (
                        float(self.wallet_balance[i]) - float(self.entry_wallet_balance[i])
                    ) / max(float(self.entry_wallet_balance[i]), 1e-8)
                    slot_returns[i].append(ret_pct)
                    bid = bot_ids[int(i)] if bot_ids is not None else f"bot_{int(i)}"
                    slot_events[i].append(
                        TradeEvent(
                            step_idx=step_idx,
                            ts_ms=candle_next.ts_ms,
                            bot_id=bid,
                            bot_idx=int(i),
                            event_type="close",
                            side=PositionSide(p_side),
                            order_type=OrderType.LIMIT,
                            qty=qty,
                            price=exit_px,
                            fee_paid=fee,
                            realized_pnl=gross_pnl - fee,
                            return_pct=ret_pct,
                            is_maker=True,
                        )
                    )
                self.position_side[def_hit] = 0
                self.position_qty[def_hit] = 0.0
                self.entry_price[def_hit] = 0.0
                self.sl_price[def_hit] = np.nan
                self.tp_price[def_hit] = np.nan
                self.liq_price[def_hit] = np.nan
                self.hold_candles[def_hit] = 0
                self.cooldown_remaining[def_hit] = cd_genes[def_hit]
                self.total_trades[def_hit] += 1
                activity[def_hit] = True
                in_pos[def_hit] = False

            # Check 3B: Take-Profit (skipped if entered via passive limit on this bar)
            tp_elig = in_pos & (~entered_passive) & (~np.isnan(self.tp_price))
            if np.any(tp_elig):
                gap_open = tp_elig & (
                    ((self.position_side == 1) & (candle_next.open >= self.tp_price))
                    | ((self.position_side == -1) & (candle_next.open <= self.tp_price))
                )
                pen_hit = (
                    tp_elig
                    & (~gap_open)
                    & (
                        ((self.position_side == 1) & (candle_next.high > self.tp_price))
                        | ((self.position_side == -1) & (candle_next.low < self.tp_price))
                    )
                )
                tp_hit = gap_open | pen_hit
                if np.any(tp_hit):
                    for i in np.flatnonzero(tp_hit):
                        p_side = int(self.position_side[i])
                        is_gap = bool(gap_open[i])
                        exit_px = candle_next.open if is_gap else float(self.tp_price[i])
                        tp_is_maker = self.micro_config.tp_uses_maker_fee and not is_gap
                        tp_fee_rate = maker_fee if tp_is_maker else taker_fee
                        qty = float(self.position_qty[i])
                        gross_pnl = float(p_side) * qty * (exit_px - float(self.entry_price[i]))
                        fee = qty * exit_px * tp_fee_rate
                        self.wallet_balance[i] = max(
                            0.0, float(self.wallet_balance[i]) + gross_pnl - fee
                        )
                        ret_pct = (
                            float(self.wallet_balance[i]) - float(self.entry_wallet_balance[i])
                        ) / max(float(self.entry_wallet_balance[i]), 1e-8)
                        slot_returns[i].append(ret_pct)
                        bid = bot_ids[int(i)] if bot_ids is not None else f"bot_{int(i)}"
                        slot_events[i].append(
                            TradeEvent(
                                step_idx=step_idx,
                                ts_ms=candle_next.ts_ms,
                                bot_id=bid,
                                bot_idx=int(i),
                                event_type="tp",
                                side=PositionSide(p_side),
                                order_type=OrderType.LIMIT,
                                qty=qty,
                                price=exit_px,
                                fee_paid=fee,
                                realized_pnl=gross_pnl - fee,
                                return_pct=ret_pct,
                                is_maker=tp_is_maker,
                            )
                        )
                    self.position_side[tp_hit] = 0
                    self.position_qty[tp_hit] = 0.0
                    self.entry_price[tp_hit] = 0.0
                    self.sl_price[tp_hit] = np.nan
                    self.tp_price[tp_hit] = np.nan
                    self.liq_price[tp_hit] = np.nan
                    self.hold_candles[tp_hit] = 0
                    self.cooldown_remaining[tp_hit] = cd_genes[tp_hit]
                    self.total_trades[tp_hit] += 1
                    activity[tp_hit] = True

        # Phase 5: Mark-to-Market at Close[t+1] & Counters
        still_open = active & (self.position_side != 0)
        still_flat = active & (self.position_side == 0)

        if np.any(still_open):
            upnl = (
                self.position_side[still_open].astype(np.float64)
                * self.position_qty[still_open]
                * (candle_next.close - self.entry_price[still_open])
            )
            self.equity[still_open] = np.maximum(0.0, self.wallet_balance[still_open] + upnl)
            self.hold_candles[still_open] += 1
            self.inactive_candles[still_open] = 0

        if np.any(still_flat):
            self.equity[still_flat] = np.maximum(0.0, self.wallet_balance[still_flat])
            self.hold_candles[still_flat] = 0
            idle_flat = still_flat & (~activity)
            active_flat = still_flat & activity
            self.inactive_candles[idle_flat] += 1
            self.cooldown_remaining[idle_flat] = np.maximum(
                0, self.cooldown_remaining[idle_flat] - 1
            )
            self.inactive_candles[active_flat] = 0
            dead_now = still_flat & (self.wallet_balance <= 0.0)
            self.liquidated[dead_now] = True

        self.peak_equity = np.maximum(self.peak_equity, self.equity)

        # Update causal ATR strictly AFTER resolving bar t+1
        self._vol_estimator.update(candle_next)

        reports: list[StepExecutionReport] = []
        for idx_r in range(B):
            reports.append(
                StepExecutionReport(
                    step_idx=step_idx,
                    ts_ms=candle_next.ts_ms,
                    funding_applied=float(funding_arr[idx_r]),
                    events=tuple(slot_events[idx_r]),
                    closed_trade_returns=tuple(slot_returns[idx_r]),
                    equity_after=float(self.equity[idx_r]),
                    wallet_balance_after=float(self.wallet_balance[idx_r]),
                    liquidated=bool(self.liquidated[idx_r]),
                )
            )
        return reports

    def step_single(
        self,
        account: AccountState,
        decision: AgentDecision,
        timing: TimingGenes,
        current_step: MarketStepView,
        next_step: MarketStepView,
        causal_atr_t: float,
        causal_atr_pct_t: float,
        bot_id: str = "",
    ) -> tuple[AccountState, StepExecutionReport]:
        """SimulatorProtocol single-account step."""
        return _step_account_scalar(
            account=account,
            decision=decision,
            timing=timing,
            prev_close=current_step.candle_1m.close,
            candle_next=next_step.candle_1m,
            step_idx=next_step.step_idx,
            is_funding_step=next_step.is_funding_step,
            causal_atr_t=causal_atr_t,
            causal_atr_pct_t=causal_atr_pct_t,
            constraints=self.constraints,
            max_leverage=self.max_leverage,
            micro=self.micro_config,
            bot_id=bot_id,
            bot_idx=0,
        )

    def step_batch(
        self,
        accounts: Sequence[AccountState],
        decisions: BatchedDecisions | Sequence[AgentDecision],
        timings: Sequence[TimingGenes],
        current_step: MarketStepView,
        next_step: MarketStepView,
        causal_atr_t: float,
        causal_atr_pct_t: float,
        bot_ids: Sequence[str] | None = None,
    ) -> tuple[list[AccountState], list[StepExecutionReport]]:
        """SimulatorProtocol batch step using vectorized float64 arrays."""
        n = len(accounts)
        if n == 0:
            return [], []
        temp = BatchedSimulatorEngine(
            batch_size=n,
            constraints=self.constraints,
            initial_capital=self.initial_capital,
            max_leverage=self.max_leverage,
            micro_config=self.micro_config,
        )
        temp._vol_estimator._atr = causal_atr_t
        temp._vol_estimator._last_atr_pct = causal_atr_pct_t
        for i, acc in enumerate(accounts):
            temp.wallet_balance[i] = acc.wallet_balance
            temp.equity[i] = acc.equity
            temp.peak_equity[i] = acc.peak_equity
            temp.entry_wallet_balance[i] = acc.entry_wallet_balance
            temp.position_side[i] = int(acc.position_side)
            temp.position_qty[i] = acc.position_qty
            temp.entry_price[i] = acc.entry_price
            temp.sl_price[i] = np.nan if acc.sl_price is None else acc.sl_price
            temp.tp_price[i] = np.nan if acc.tp_price is None else acc.tp_price
            temp.liq_price[i] = np.nan if acc.liq_price is None else acc.liq_price
            temp.hold_candles[i] = acc.hold_candles
            temp.cooldown_remaining[i] = acc.cooldown_remaining
            temp.total_trades[i] = acc.total_trades
            temp.inactive_candles[i] = acc.inactive_candles
            temp.liquidated[i] = acc.liquidated

        reports = temp.step(
            decisions=decisions,
            timing_genes=timings,
            prev_close=current_step.candle_1m.close,
            candle_next=next_step.candle_1m,
            step_idx=next_step.step_idx,
            is_funding_step=next_step.is_funding_step,
            bot_ids=bot_ids,
        )
        return temp.snapshots(), reports
