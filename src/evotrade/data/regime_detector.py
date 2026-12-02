"""Strictly causal, scale-free online market regime detector for historical & live bars."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from evotrade.core.types import Candle1m, RegimeTag


class CausalOnlineRegimeDetector:
    """O(1) strictly causal regime classifier for 1m OHLCV streams (zero look-ahead).

    Classifies each closed 1m candle into one of the 4 EvoTrade ``RegimeTag`` states:
    ``BULL_TREND``, ``BEAR_TREND``, ``SIDEWAYS``, or ``HIGH_VOL_CRASH`` using scale-free
    exponential moving averages, realized volatility ratio, and rolling peak drawdown.
    """

    def __init__(
        self,
        fast_span: int = 12,
        slow_span: int = 48,
        vol_short_span: int = 15,
        vol_long_span: int = 90,
        drawdown_window: int = 60,
        min_persistence: int = 10,
    ) -> None:
        self.fast_span = max(2, int(fast_span))
        self.slow_span = max(self.fast_span + 1, int(slow_span))
        self.vol_short_span = max(2, int(vol_short_span))
        self.vol_long_span = max(self.vol_short_span + 1, int(vol_long_span))
        self.drawdown_window = max(5, int(drawdown_window))
        self.min_persistence = max(1, int(min_persistence))

        self._alpha_fast = 2.0 / (self.fast_span + 1.0)
        self._alpha_slow = 2.0 / (self.slow_span + 1.0)
        self._alpha_vol_s = 2.0 / (self.vol_short_span + 1.0)
        self._alpha_vol_l = 2.0 / (self.vol_long_span + 1.0)

        self._count: int = 0
        self._prev_close: float | None = None
        self._ema_fast: float = 0.0
        self._ema_slow: float = 0.0
        self._vol_short: float = 0.001
        self._vol_long: float = 0.001
        self._recent_highs: deque[float] = deque(maxlen=self.drawdown_window)
        self._current_regime: RegimeTag = RegimeTag.SIDEWAYS
        self._candidate_regime: RegimeTag = RegimeTag.SIDEWAYS
        self._candidate_streak: int = 0

    @property
    def current_regime(self) -> RegimeTag:
        return self._current_regime

    def reset(self) -> None:
        """Reset all streaming statistics to initial state (e.g. on asset switch)."""
        self._count = 0
        self._prev_close = None
        self._ema_fast = 0.0
        self._ema_slow = 0.0
        self._vol_short = 0.001
        self._vol_long = 0.001
        self._recent_highs.clear()
        self._current_regime = RegimeTag.SIDEWAYS
        self._candidate_regime = RegimeTag.SIDEWAYS
        self._candidate_streak = 0

    def update(self, candle: Candle1m) -> RegimeTag:
        """Consume one closed 1m candle causally and return the classified RegimeTag."""
        close = float(candle.close)
        high = float(candle.high)
        low = float(candle.low)
        if not math.isfinite(close) or close <= 0.0:
            return self._current_regime

        self._count += 1
        self._recent_highs.append(high if math.isfinite(high) and high > 0.0 else close)

        if self._prev_close is None or self._prev_close <= 0.0:
            self._prev_close = close
            self._ema_fast = close
            self._ema_slow = close
            bar_range = (
                max(0.0, (high - low) / close)
                if math.isfinite(high) and math.isfinite(low)
                else 0.001
            )
            init_vol = max(1e-4, min(0.05, bar_range))
            self._vol_short = init_vol
            self._vol_long = init_vol
            return self._current_regime

        log_ret = math.log(max(close, 1e-12) / max(self._prev_close, 1e-12))
        abs_ret = abs(log_ret)
        bar_range = (
            max(0.0, (high - low) / close)
            if math.isfinite(high) and math.isfinite(low)
            else abs_ret
        )
        inst_vol = max(abs_ret, 0.5 * bar_range)

        self._ema_fast = self._alpha_fast * close + (1.0 - self._alpha_fast) * self._ema_fast
        self._ema_slow = self._alpha_slow * close + (1.0 - self._alpha_slow) * self._ema_slow
        self._vol_short = self._alpha_vol_s * inst_vol + (1.0 - self._alpha_vol_s) * self._vol_short
        self._vol_long = self._alpha_vol_l * inst_vol + (1.0 - self._alpha_vol_l) * self._vol_long
        self._prev_close = close

        if self._count < 10:
            return self._current_regime

        eff_vol_long = max(self._vol_long, 1e-4)
        vol_ratio = self._vol_short / eff_vol_long
        # Scale-free trend score normalized by baseline volatility
        rel_spread = (self._ema_fast - self._ema_slow) / max(self._ema_slow, 1e-12)
        trend_z = rel_spread / (eff_vol_long * math.sqrt(float(self.fast_span)))

        rolling_peak = max(self._recent_highs) if self._recent_highs else close
        local_dd = max(0.0, (rolling_peak - close) / max(rolling_peak, 1e-12))

        # Raw regime classification
        if (
            (vol_ratio >= 1.85 and (log_ret <= -0.0035 or local_dd >= 0.012 or trend_z <= -0.8))
            or (local_dd >= 0.025 and vol_ratio >= 1.35)
            or (log_ret <= -0.015)
        ):
            raw_regime = RegimeTag.HIGH_VOL_CRASH
        elif trend_z >= 0.85 and self._ema_fast > self._ema_slow:
            raw_regime = RegimeTag.BULL_TREND
        elif trend_z <= -0.85 and self._ema_fast < self._ema_slow:
            raw_regime = RegimeTag.BEAR_TREND
        else:
            raw_regime = RegimeTag.SIDEWAYS

        # Immediate crisis override for severe crashes; hysteresis for normal transitions
        if raw_regime == RegimeTag.HIGH_VOL_CRASH and (vol_ratio >= 2.1 or log_ret <= -0.012):
            self._current_regime = RegimeTag.HIGH_VOL_CRASH
            self._candidate_regime = RegimeTag.HIGH_VOL_CRASH
            self._candidate_streak = self.min_persistence
            return self._current_regime

        if raw_regime == self._current_regime:
            self._candidate_regime = raw_regime
            self._candidate_streak = 0
        elif raw_regime == self._candidate_regime:
            self._candidate_streak += 1
            if self._candidate_streak >= self.min_persistence:
                self._current_regime = raw_regime
                self._candidate_streak = 0
        else:
            self._candidate_regime = raw_regime
            self._candidate_streak = 1

        return self._current_regime

    def get_state(self) -> dict[str, Any]:
        """Serialize detector state for deterministic checkpointing."""
        return {
            "fast_span": self.fast_span,
            "slow_span": self.slow_span,
            "vol_short_span": self.vol_short_span,
            "vol_long_span": self.vol_long_span,
            "drawdown_window": self.drawdown_window,
            "min_persistence": self.min_persistence,
            "count": self._count,
            "prev_close": self._prev_close,
            "ema_fast": self._ema_fast,
            "ema_slow": self._ema_slow,
            "vol_short": self._vol_short,
            "vol_long": self._vol_long,
            "recent_highs": list(self._recent_highs),
            "current_regime": self._current_regime.value,
            "candidate_regime": self._candidate_regime.value,
            "candidate_streak": self._candidate_streak,
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore detector state from a checkpoint dictionary."""
        self._count = int(state.get("count", 0))
        prev = state.get("prev_close")
        self._prev_close = None if prev is None else float(prev)
        self._ema_fast = float(state.get("ema_fast", 0.0))
        self._ema_slow = float(state.get("ema_slow", 0.0))
        self._vol_short = float(state.get("vol_short", 0.001))
        self._vol_long = float(state.get("vol_long", 0.001))
        self._recent_highs = deque(
            (float(x) for x in state.get("recent_highs", [])),
            maxlen=self.drawdown_window,
        )
        self._current_regime = RegimeTag(str(state.get("current_regime", RegimeTag.SIDEWAYS.value)))
        self._candidate_regime = RegimeTag(
            str(state.get("candidate_regime", RegimeTag.SIDEWAYS.value))
        )
        self._candidate_streak = int(state.get("candidate_streak", 0))


__all__ = ["CausalOnlineRegimeDetector"]
