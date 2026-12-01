"""Mortality classification (DD/liquidation/minNotional/decay) and delayed metabolic decay."""

from __future__ import annotations

import math

from evotrade.core.types import AccountState, DeathReason


def check_death(
    account: AccountState | None = None,
    *,
    state: AccountState | None = None,
    age_candles: int = 0,
    dd_threshold: float = 0.50,
    min_tradable_equity: float = 5.0,
    metabolic_drained: bool = False,
) -> DeathReason | None:
    """Classify terminal mortality cause for an account, or return None if alive.

    Precedence:
    1. ``METABOLIC_DECAY`` if metabolic drain caused liquidation, critical DD, or < minNotional.
    2. ``LIQUIDATION`` if ``account.liquidated`` is True or non-finite equity/balance.
    3. ``CRITICAL_DRAWDOWN`` if ``peak_equity > 0`` and drawdown ``>= dd_threshold``.
    4. ``BANKRUPTCY_MIN_NOTIONAL`` if equity or wallet ``< min_tradable_equity`` or ``<= 0``.
    """
    _ = age_candles
    acc = account if account is not None else state
    if acc is None:
        raise ValueError("check_death requires either 'account' or 'state'")

    eq = float(acc.equity)
    wb = float(acc.wallet_balance)
    peak = float(acc.peak_equity)

    if not (math.isfinite(eq) and math.isfinite(wb)):
        return DeathReason.METABOLIC_DECAY if metabolic_drained else DeathReason.LIQUIDATION

    dd_hit = (
        math.isfinite(peak)
        and peak > 0.0
        and ((peak - eq) / peak) >= (float(dd_threshold) - 1e-12)
    )
    below_min = eq < float(min_tradable_equity) or wb < float(min_tradable_equity)
    zero_or_neg = eq <= 0.0 or wb <= 0.0

    if metabolic_drained and (acc.liquidated or zero_or_neg or dd_hit or below_min):
        return DeathReason.METABOLIC_DECAY

    if acc.liquidated:
        return DeathReason.LIQUIDATION

    if dd_hit:
        return DeathReason.CRITICAL_DRAWDOWN

    if below_min or zero_or_neg:
        return DeathReason.BANKRUPTCY_MIN_NOTIONAL

    return None


evaluate_death = check_death
classify_death = check_death


def compute_metabolic_decay(
    equity: float,
    age_candles: int,
    inactive_candles: int,
    newborn_grace_candles: int = 240,
    inactivity_grace_candles: int | None = None,
    inactivity_grace_hours: float = 6.0,
    metabolic_decay_per_hour: float = 0.25,
    dt_minutes: float = 1.0,
) -> float:
    """Compute per-step USDT metabolic drain after BOTH newborn and inactivity grace expire."""
    eq = float(equity)
    if not math.isfinite(eq) or eq <= 0.0:
        return 0.0

    eff_inactivity_grace = (
        int(inactivity_grace_candles)
        if inactivity_grace_candles is not None
        else round(float(inactivity_grace_hours) * 60.0)
    )
    if int(age_candles) < int(newborn_grace_candles):
        return 0.0
    if int(inactive_candles) < eff_inactivity_grace:
        return 0.0

    rate = max(0.0, float(metabolic_decay_per_hour))
    dt = max(0.0, float(dt_minutes))
    drain = rate * (dt / 60.0)
    return max(0.0, min(eq, drain))


apply_metabolic_decay = compute_metabolic_decay
metabolic_drain = compute_metabolic_decay
