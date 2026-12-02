"""Causal volatility estimation, spread, slippage, limit fill, and funding math."""

from __future__ import annotations

import math
from dataclasses import dataclass

from evotrade.core.config import SimConfig
from evotrade.core.types import Candle1m, PositionSide


@dataclass(frozen=True, slots=True)
class MicrostructureConfig:
    """Execution friction parameters decoupled from future bar data."""

    base_slippage: float = 0.0001
    vol_slippage_k: float = 0.05
    max_slippage: float = 0.005
    slippage_multiplier: float = 1.0
    atr_period: int = 14
    maker_fee_override: float | None = None
    taker_fee_override: float | None = None
    tp_uses_maker_fee: bool = True
    sl_uses_taker_fee: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.base_slippage) or self.base_slippage < 0.0:
            raise ValueError("base_slippage must be finite and >= 0.0")
        if not math.isfinite(self.vol_slippage_k) or self.vol_slippage_k < 0.0:
            raise ValueError("vol_slippage_k must be finite and >= 0.0")
        if not math.isfinite(self.max_slippage) or self.max_slippage <= 0.0:
            raise ValueError("max_slippage must be finite and > 0.0")
        if not math.isfinite(self.slippage_multiplier) or self.slippage_multiplier < 0.0:
            raise ValueError("slippage_multiplier must be finite and >= 0.0")
        if self.atr_period < 2:
            raise ValueError("atr_period must be >= 2")

    @classmethod
    def from_sim_config(cls, sim_config: SimConfig, atr_period: int = 14) -> MicrostructureConfig:
        return cls(
            base_slippage=sim_config.base_slippage,
            vol_slippage_k=sim_config.vol_slippage_k,
            max_slippage=sim_config.max_slippage,
            slippage_multiplier=1.0,
            atr_period=atr_period,
            maker_fee_override=sim_config.maker_fee,
            taker_fee_override=sim_config.taker_fee,
            tp_uses_maker_fee=sim_config.tp_uses_maker_fee,
            sl_uses_taker_fee=sim_config.sl_uses_taker_fee,
        )


class CausalVolatilityEstimator:
    """Wilder ATR estimator updated strictly AFTER step t -> t+1 completes."""

    def __init__(self, period: int = 14) -> None:
        if period < 2:
            raise ValueError(f"ATR period must be >= 2, got {period}")
        self.period = period
        self._prev_close: float | None = None
        self._atr: float = 0.0
        self._count: int = 0
        self._tr_sum: float = 0.0
        self._last_atr_pct: float = 0.0

    def reset(self) -> None:
        self._prev_close = None
        self._atr = 0.0
        self._count = 0
        self._tr_sum = 0.0
        self._last_atr_pct = 0.0

    @property
    def atr(self) -> float:
        return self._atr

    @property
    def atr_pct(self) -> float:
        return self._last_atr_pct

    @property
    def count(self) -> int:
        return self._count

    def update(self, candle: Candle1m) -> float:
        """Update Wilder ATR using newly closed candle and return atr_pct."""
        if self._prev_close is None:
            tr = candle.high - candle.low
        else:
            tr = max(
                candle.high - candle.low,
                abs(candle.high - self._prev_close),
                abs(candle.low - self._prev_close),
            )
        self._prev_close = candle.close
        self._count += 1
        if self._count <= self.period:
            self._tr_sum += tr
            self._atr = self._tr_sum / float(self._count)
        else:
            self._atr = ((self.period - 1) * self._atr + tr) / float(self.period)

        self._last_atr_pct = self._atr / max(candle.close, 1e-8)
        return self._last_atr_pct

    def get_state(self) -> dict[str, float | int | None]:
        """Serialize volatility estimator state for checkpointing."""
        return {
            "period": self.period,
            "prev_close": self._prev_close,
            "atr": self._atr,
            "count": self._count,
            "tr_sum": self._tr_sum,
            "last_atr_pct": self._last_atr_pct,
        }

    def set_state(self, state: dict[str, float | int | None]) -> None:
        """Restore volatility estimator state from a checkpoint dictionary."""
        prev = state.get("prev_close")
        self._prev_close = None if prev is None else float(prev)
        self._atr = float(state.get("atr") or 0.0)
        self._count = int(state.get("count") or 0)
        self._tr_sum = float(state.get("tr_sum") or 0.0)
        self._last_atr_pct = float(state.get("last_atr_pct") or 0.0)


def half_spread_rate(spread_bps: float) -> float:
    """Convert total bid-ask spread in bps to fractional half-spread."""
    if not math.isfinite(spread_bps):
        return 0.0
    return 0.5 * max(spread_bps, 0.0) * 1e-4


def bid_ask_at_open(open_price: float, spread_bps: float) -> tuple[float, float]:
    """Return (bid, ask) around open_price given spread_bps."""
    hs = open_price * half_spread_rate(spread_bps)
    return open_price - hs, open_price + hs


def compute_slippage_rate(
    causal_atr_pct: float,
    base_slippage: float = 0.0001,
    vol_slippage_k: float = 0.05,
    max_slippage: float = 0.005,
    multiplier: float = 1.0,
) -> float:
    """Compute causal volatility-proportional slippage rate clamped at max_slippage."""
    if (
        not math.isfinite(causal_atr_pct)
        or not math.isfinite(base_slippage)
        or not math.isfinite(vol_slippage_k)
        or not math.isfinite(max_slippage)
        or not math.isfinite(multiplier)
    ):
        return 0.0
    raw = (max(base_slippage, 0.0) + max(vol_slippage_k, 0.0) * max(causal_atr_pct, 0.0)) * max(
        multiplier, 0.0
    )
    return min(raw, max(max_slippage, 0.0))


def market_fill_price(
    side: PositionSide,
    open_price: float,
    spread_bps: float,
    slip_rate: float,
) -> float:
    """Compute aggressive Market fill price at Open[t+1] including spread and slippage."""
    if not math.isfinite(open_price):
        raise ValueError(f"open_price must be finite, got {open_price!r}")
    if side == PositionSide.FLAT:
        return open_price
    eff_slip = max(slip_rate, 0.0) if math.isfinite(slip_rate) else 0.0
    bid, ask = bid_ask_at_open(open_price, spread_bps)
    if side == PositionSide.LONG:
        return ask * (1.0 + eff_slip)
    return bid * (1.0 - eff_slip)


def evaluate_limit_order(
    order_side: PositionSide,
    limit_price: float,
    post_only: bool,
    candle_next: Candle1m,
    slip_rate: float,
) -> tuple[bool, float, bool, bool]:
    """Evaluate limit order at bar t+1.

    Returns:
        (filled, fill_price, is_maker, rejected_post_only)
    """
    if order_side == PositionSide.FLAT or limit_price <= 0.0:
        return False, 0.0, True, False

    bid_open, ask_open = bid_ask_at_open(candle_next.open, candle_next.spread_bps)
    crosses_open = (order_side == PositionSide.LONG and limit_price >= ask_open) or (
        order_side == PositionSide.SHORT and limit_price <= bid_open
    )
    if crosses_open:
        if post_only:
            return False, 0.0, True, True
        fill_px = market_fill_price(order_side, candle_next.open, candle_next.spread_bps, slip_rate)
        return True, fill_px, False, False

    # Passive limit resting on the book: requires STRICT penetration (< or >).
    penetrated = (order_side == PositionSide.LONG and candle_next.low < limit_price) or (
        order_side == PositionSide.SHORT and candle_next.high > limit_price
    )
    if penetrated:
        return True, limit_price, True, False
    return False, 0.0, True, False


def compute_funding_pnl(
    side: PositionSide,
    qty: float,
    open_price: float,
    funding_rate: float,
) -> float:
    """Compute 8h perpetual funding PnL at Open[t+1] (-side * notional * rate)."""
    if side == PositionSide.FLAT or qty <= 0.0 or funding_rate == 0.0:
        return 0.0
    return -float(int(side)) * qty * open_price * funding_rate
