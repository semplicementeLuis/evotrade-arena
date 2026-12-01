"""Exchange pair constraints, lot/tick rounding, position sizing, and liquidation math."""

from __future__ import annotations

import math

from evotrade.core.config import SimConfig
from evotrade.core.types import DEFAULT_PAIR_CONSTRAINTS, PairConstraints, PositionSide

__all__ = [
    "DEFAULT_PAIR_CONSTRAINTS",
    "PairConstraints",
    "clamp_leverage",
    "compute_liquidation_price",
    "compute_order_qty",
    "resolve_pair_constraints",
]


def resolve_pair_constraints(
    symbol: str,
    sim_config: SimConfig | None = None,
) -> PairConstraints:
    """Resolve PairConstraints for symbol, applying SimConfig and pair_overrides."""
    base = DEFAULT_PAIR_CONSTRAINTS.get(symbol)
    if base is None:
        base = PairConstraints(
            symbol=symbol,
            step_size=0.001,
            tick_size=0.01,
            min_notional=5.0,
            max_leverage=3.0,
        )
    if sim_config is None:
        return base

    override = sim_config.pair_overrides.get(symbol)
    step_size = (
        override.step_size
        if override is not None and override.step_size is not None
        else base.step_size
    )
    tick_size = (
        override.tick_size
        if override is not None and override.tick_size is not None
        else base.tick_size
    )
    min_notional = (
        override.min_notional
        if override is not None and override.min_notional is not None
        else base.min_notional
    )
    return PairConstraints(
        symbol=symbol,
        step_size=step_size,
        tick_size=tick_size,
        min_notional=min_notional,
        max_leverage=sim_config.max_leverage,
        maint_margin_rate=sim_config.maint_margin_rate,
        maker_fee=sim_config.maker_fee,
        taker_fee=sim_config.taker_fee,
        funding_interval_ms=sim_config.funding_interval_ms,
    )


def clamp_leverage(leverage: float, constraints: PairConstraints) -> float:
    """Clamp leverage strictly into [1.0, constraints.max_leverage]."""
    if leverage <= 0.0 or not math.isfinite(leverage):
        raise ValueError(f"leverage must be finite and > 0.0, got {leverage}")
    return min(max(leverage, 1.0), constraints.max_leverage)


def compute_order_qty(
    wallet_balance: float,
    leverage: float,
    size_pct: float,
    exec_price: float,
    fee_rate: float,
    constraints: PairConstraints,
) -> float:
    """Compute fee-reserved, lot-rounded order quantity respecting minNotional."""
    if (
        wallet_balance <= 0.0
        or size_pct <= 0.0
        or exec_price <= 0.0
        or not math.isfinite(wallet_balance)
        or not math.isfinite(exec_price)
    ):
        return 0.0
    eff_lev = clamp_leverage(leverage, constraints)
    clamped_size = min(max(size_pct, 0.0), 1.0)
    effective_wallet = wallet_balance / (1.0 + eff_lev * max(fee_rate, 0.0))
    raw_notional = effective_wallet * eff_lev * clamped_size
    qty = constraints.round_qty(raw_notional / exec_price)
    if not constraints.is_valid_order(qty, exec_price):
        return 0.0
    return qty


def compute_liquidation_price(
    side: PositionSide,
    entry_price: float,
    qty: float,
    wallet_balance: float,
    constraints: PairConstraints,
) -> float | None:
    """Compute closed-form isolated margin liquidation price for a perpetual position."""
    if side == PositionSide.FLAT or qty <= 0.0 or entry_price <= 0.0:
        return None
    k = constraints.maint_margin_rate + constraints.taker_fee
    if side == PositionSide.LONG:
        liq = (entry_price - (wallet_balance / qty)) / (1.0 - k)
        return max(0.0, liq)
    liq = (entry_price + (wallet_balance / qty)) / (1.0 + k)
    return max(0.0, liq)
