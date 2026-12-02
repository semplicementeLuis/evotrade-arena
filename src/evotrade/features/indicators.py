"""Causal, scale-free 1m and closed-5m / partial-5m indicator engine."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from evotrade.core.config import FeaturesConfig
from evotrade.core.types import Candle5m, MarketStepView
from evotrade.features.schema import F_MKT, FEATURE_INDEX

_IDX_RET_1 = FEATURE_INDEX["ret_1m_1"]
_IDX_RET_3 = FEATURE_INDEX["ret_1m_3"]
_IDX_RET_5 = FEATURE_INDEX["ret_1m_5"]
_IDX_RET_15 = FEATURE_INDEX["ret_1m_15"]
_IDX_RET_60 = FEATURE_INDEX["ret_1m_60"]
_IDX_EMA_FAST_DIST = FEATURE_INDEX["ema_fast_dist_atr"]
_IDX_EMA_SLOW_DIST = FEATURE_INDEX["ema_slow_dist_atr"]
_IDX_EMA_TREND_DIST = FEATURE_INDEX["ema_trend_dist_atr"]
_IDX_EMA_CROSS = FEATURE_INDEX["ema_cross_9_21_atr"]
_IDX_EMA_SLOPE = FEATURE_INDEX["ema_slope_21_atr"]
_IDX_MACD_HIST = FEATURE_INDEX["macd_hist_atr"]
_IDX_ROC_ATR_10 = FEATURE_INDEX["roc_atr_10"]

_IDX_ATR_PCT = FEATURE_INDEX["atr_pct"]
_IDX_ATR_RATIO = FEATURE_INDEX["atr_ratio_short_long"]
_IDX_BB_POS = FEATURE_INDEX["bb_pos_20"]
_IDX_BB_WIDTH = FEATURE_INDEX["bb_width_20"]
_IDX_RSI_14 = FEATURE_INDEX["rsi_14"]
_IDX_RSI_6 = FEATURE_INDEX["rsi_6"]
_IDX_ADX_14 = FEATURE_INDEX["adx_14"]
_IDX_DI_DIFF_14 = FEATURE_INDEX["di_diff_14"]
_IDX_STOCH_K_14 = FEATURE_INDEX["stoch_k_14"]

_IDX_VOL_REL_30 = FEATURE_INDEX["vol_rel_30"]
_IDX_VOL_Z_30 = FEATURE_INDEX["vol_z_30"]
_IDX_VWAP_DIST_ATR = FEATURE_INDEX["vwap_dist_atr"]
_IDX_VWAP_Z = FEATURE_INDEX["vwap_z"]
_IDX_OBV_DELTA_REL = FEATURE_INDEX["obv_delta_rel"]
_IDX_SPREAD_BPS = FEATURE_INDEX["spread_bps_norm"]
_IDX_FUNDING_BPS = FEATURE_INDEX["funding_rate_bps"]

_IDX_SWING_HIGH = FEATURE_INDEX["swing_high_dist_atr"]
_IDX_SWING_LOW = FEATURE_INDEX["swing_low_dist_atr"]
_IDX_BODY_ATR = FEATURE_INDEX["candle_body_atr"]
_IDX_UPPER_WICK = FEATURE_INDEX["candle_upper_wick_atr"]
_IDX_LOWER_WICK = FEATURE_INDEX["candle_lower_wick_atr"]
_IDX_CLV = FEATURE_INDEX["candle_clv"]

_IDX_5M_RET_1 = FEATURE_INDEX["closed_5m_ret_1"]
_IDX_5M_RET_3 = FEATURE_INDEX["closed_5m_ret_3"]
_IDX_5M_EMA_DIST = FEATURE_INDEX["closed_5m_ema_dist_atr"]
_IDX_5M_RSI_14 = FEATURE_INDEX["closed_5m_rsi_14"]
_IDX_5M_ATR_PCT = FEATURE_INDEX["closed_5m_atr_pct"]
_IDX_5M_VOL_REL = FEATURE_INDEX["closed_5m_vol_rel"]

_IDX_P5M_RET = FEATURE_INDEX["partial_5m_ret"]
_IDX_P5M_RANGE_ATR = FEATURE_INDEX["partial_5m_range_atr"]
_IDX_P5M_PROGRESS = FEATURE_INDEX["partial_5m_progress"]
_IDX_P5M_VOL_RATIO = FEATURE_INDEX["partial_5m_vol_ratio"]

_IDX_TOD_SIN = FEATURE_INDEX["tod_sin"]
_IDX_TOD_COS = FEATURE_INDEX["tod_cos"]

_IDX_HTF_QTR_RET_1 = FEATURE_INDEX["htf_qtr_ret_1"]
_IDX_HTF_QTR_EMA_DIST = FEATURE_INDEX["htf_qtr_ema_dist_atr"]
_IDX_HTF_QTR_RSI_14 = FEATURE_INDEX["htf_qtr_rsi_14"]
_IDX_HTF_1H_RET_1 = FEATURE_INDEX["htf_1h_ret_1"]
_IDX_HTF_1H_EMA_DIST = FEATURE_INDEX["htf_1h_ema_dist_atr"]
_IDX_HTF_1H_SLOPE = FEATURE_INDEX["htf_1h_trend_slope"]
_IDX_ORDERFLOW_IMB = FEATURE_INDEX["orderflow_imbalance"]
_IDX_FUNDING_TREND = FEATURE_INDEX["funding_rate_trend"]

_DAY_MS: int = 86_400_000
_QTR_MS: int = 900_000
_HOUR_MS: int = 3_600_000


def _safe_price_ratio(num: float, denom: float, scale_ref: float, eps: float) -> float:
    """Scale-invariant division where eps scales proportionally with price."""
    ref = max(scale_ref, 1e-30)
    if abs(num) <= 1e-15 * ref and denom <= eps * ref:
        return 0.0
    return num / (denom + eps * ref)


def _safe_vol_ratio(num: float, denom: float, vol_scale: float, eps: float) -> float:
    """Scale-invariant volume division returning 0.0 on zero-volume regimes."""
    if vol_scale <= 0.0:
        return 0.0
    return num / (denom + eps * vol_scale)


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _wilder_rsi_norm(avg_gain: float, avg_loss: float, scale_ref: float) -> float:
    """Return scale-invariant normalized Wilder RSI in [-1.0, 1.0] (0.0 when flat)."""
    total = avg_gain + avg_loss
    if total <= 1e-15 * max(scale_ref, 1e-30):
        return 0.0
    return 2.0 * (avg_gain / total) - 1.0


class CausalIndicatorEngine:
    """Stateful float64 causal indicator engine producing float32 scale-free vectors."""

    def __init__(self, config: FeaturesConfig | None = None) -> None:
        self.config = config or FeaturesConfig()
        self._eps = float(self.config.eps)
        self._atr_period = int(self.config.atr_period)
        self._rsi_period = int(self.config.rsi_period)
        self._adx_period = int(self.config.adx_period)
        self._vwap_window = int(self.config.vwap_window)
        self._vol_z_window = int(self.config.vol_z_window)
        self._pivot_lookback = int(self.config.pivot_lookback)
        self.reset()

    def reset(self) -> None:
        """Reset all 1m and closed-5m accumulators."""
        self._count: int = 0
        self._prev_close: float | None = None

        # 1m rolling windows (float64)
        self._closes: deque[float] = deque(maxlen=64)
        self._highs_stoch: deque[float] = deque(maxlen=14)
        self._lows_stoch: deque[float] = deque(maxlen=14)
        self._highs_pivot: deque[float] = deque(maxlen=self._pivot_lookback)
        self._lows_pivot: deque[float] = deque(maxlen=self._pivot_lookback)
        self._bb_closes: deque[float] = deque(maxlen=20)
        self._vol_window: deque[float] = deque(maxlen=self._vol_z_window)
        self._vwap_window_buf: deque[tuple[float, float]] = deque(maxlen=self._vwap_window)

        # EMAs & MACD (float64)
        self._ema9: float = 0.0
        self._ema21: float = 0.0
        self._prev_ema21: float = 0.0
        self._ema55: float = 0.0
        self._ema12: float = 0.0
        self._ema26: float = 0.0
        self._macd_signal: float = 0.0

        # Wilder ATR (matches CausalVolatilityEstimator formula) & long ATR
        self._atr: float = 0.0
        self._atr_pct: float = 0.0
        self._tr_sum: float = 0.0
        self._atr_long: float = 0.0
        self._atr_long_period: int = max(self._atr_period * 4, 42)
        self._tr_long_sum: float = 0.0

        # Wilder RSIs
        self._rsi14_gain: float = 0.0
        self._rsi14_loss: float = 0.0
        self._rsi6_gain: float = 0.0
        self._rsi6_loss: float = 0.0

        # Wilder ADX / DI
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._adx_tr_s: float = 0.0
        self._adx_pdm_s: float = 0.0
        self._adx_mdm_s: float = 0.0
        self._adx: float = 0.0

        # OBV EMA
        self._ema_signed_vol: float = 0.0

        # Closed 5m sub-engine state (updated strictly when last_closed_5m advances)
        self._last_closed_5m_ts: int | None = None
        self._5m_count: int = 0
        self._5m_closes: deque[float] = deque(maxlen=8)
        self._5m_vols: deque[float] = deque(maxlen=20)
        self._5m_ema9: float = 0.0
        self._5m_atr: float = 0.0
        self._5m_tr_sum: float = 0.0
        self._5m_rsi_gain: float = 0.0
        self._5m_rsi_loss: float = 0.0
        self._5m_prev_close: float | None = None
        self._cached_closed_5m: list[float] = [0.0] * 6

        # Causal closed-15m (quarter-hour) aggregator + indicator state
        self._qtr_bucket_start: int | None = None
        self._qtr_open: float = 0.0
        self._qtr_high: float = 0.0
        self._qtr_low: float = 0.0
        self._qtr_close: float = 0.0
        self._qtr_count: int = 0
        self._qtr_prev_close: float | None = None
        self._qtr_ema9: float = 0.0
        self._qtr_atr: float = 0.0
        self._qtr_tr_sum: float = 0.0
        self._qtr_rsi_gain: float = 0.0
        self._qtr_rsi_loss: float = 0.0
        self._cached_qtr: list[float] = [0.0, 0.0, 0.0]

        # Causal closed-1h aggregator + indicator state
        self._1h_bucket_start: int | None = None
        self._1h_open: float = 0.0
        self._1h_high: float = 0.0
        self._1h_low: float = 0.0
        self._1h_close: float = 0.0
        self._1h_count: int = 0
        self._1h_prev_close: float | None = None
        self._1h_ema9: float = 0.0
        self._1h_prev_ema9: float = 0.0
        self._1h_atr: float = 0.0
        self._1h_tr_sum: float = 0.0
        self._cached_1h: list[float] = [0.0, 0.0, 0.0]

        # Causal order-flow imbalance & funding rate trend state
        self._ewma_signed_flow: float = 0.0
        self._ewma_abs_flow: float = 0.0
        self._ewma_funding_fast: float = 0.0
        self._ewma_funding_slow: float = 0.0
        self._funding_initialized: bool = False

    @property
    def atr(self) -> float:
        """Current causal 1m Wilder ATR in price units."""
        return self._atr

    @property
    def atr_pct(self) -> float:
        """Current causal 1m Wilder ATR / close ratio."""
        return self._atr_pct

    def _update_closed_5m(self, bar5m: Candle5m) -> None:
        c = float(bar5m.close)
        h = float(bar5m.high)
        lo = float(bar5m.low)
        v = float(bar5m.volume)
        eps = self._eps

        self._5m_count += 1
        self._5m_closes.append(c)
        self._5m_vols.append(v)

        if self._5m_prev_close is None:
            tr = h - lo
            self._5m_ema9 = c
            self._5m_rsi_gain = 0.0
            self._5m_rsi_loss = 0.0
        else:
            tr = max(h - lo, abs(h - self._5m_prev_close), abs(lo - self._5m_prev_close))
            alpha9 = 2.0 / 10.0
            self._5m_ema9 += alpha9 * (c - self._5m_ema9)
            diff = c - self._5m_prev_close
            gain = diff if diff > 0.0 else 0.0
            loss = -diff if diff < 0.0 else 0.0
            if self._5m_count <= 15:
                k = 1.0 / 14.0
                self._5m_rsi_gain += k * (gain - self._5m_rsi_gain)
                self._5m_rsi_loss += k * (loss - self._5m_rsi_loss)
            else:
                self._5m_rsi_gain = (13.0 * self._5m_rsi_gain + gain) / 14.0
                self._5m_rsi_loss = (13.0 * self._5m_rsi_loss + loss) / 14.0

        if self._5m_count <= self._atr_period:
            self._5m_tr_sum += tr
            self._5m_atr = self._5m_tr_sum / float(self._5m_count)
        else:
            self._5m_atr = ((self._atr_period - 1) * self._5m_atr + tr) / float(self._atr_period)

        self._5m_prev_close = c

        # 1) closed_5m_ret_1
        if len(self._5m_closes) >= 2:
            prev1 = self._5m_closes[-2]
            ret1 = _clamp((c - prev1) / (prev1 + eps * prev1), -1.0, 1.0)
        else:
            ret1 = 0.0

        # 2) closed_5m_ret_3
        if len(self._5m_closes) >= 4:
            prev3 = self._5m_closes[-4]
            ret3 = _clamp((c - prev3) / (prev3 + eps * prev3), -1.0, 1.0)
        else:
            ret3 = 0.0

        # 3) closed_5m_ema_dist_atr
        ema_dist = _clamp(_safe_price_ratio(c - self._5m_ema9, self._5m_atr, c, eps), -10.0, 10.0)

        # 4) closed_5m_rsi_14
        rsi5 = _wilder_rsi_norm(self._5m_rsi_gain, self._5m_rsi_loss, c)

        # 5) closed_5m_atr_pct
        atr5_pct = _clamp(self._5m_atr / (c + eps * c), 0.0, 1.0)

        # 6) closed_5m_vol_rel
        vol_mean_5m = sum(self._5m_vols) / float(len(self._5m_vols))
        if vol_mean_5m <= 0.0:
            vol_rel_5m = 0.0
        else:
            vol_rel_5m = _clamp(
                _safe_vol_ratio(v - vol_mean_5m, vol_mean_5m, vol_mean_5m, eps), -2.0, 10.0
            )

        self._cached_closed_5m = [ret1, ret3, ema_dist, rsi5, atr5_pct, vol_rel_5m]

    def _finalize_qtr_bar(self, h: float, lo: float, c: float) -> None:
        eps = self._eps
        self._qtr_count += 1
        if self._qtr_prev_close is None:
            tr = h - lo
            self._qtr_ema9 = c
            self._qtr_rsi_gain = 0.0
            self._qtr_rsi_loss = 0.0
            ret1 = 0.0
        else:
            prev_c = self._qtr_prev_close
            tr = max(h - lo, abs(h - prev_c), abs(lo - prev_c))
            self._qtr_ema9 += (2.0 / 10.0) * (c - self._qtr_ema9)
            diff = c - prev_c
            gain = diff if diff > 0.0 else 0.0
            loss = -diff if diff < 0.0 else 0.0
            if self._qtr_count <= 15:
                k = 1.0 / 14.0
                self._qtr_rsi_gain += k * (gain - self._qtr_rsi_gain)
                self._qtr_rsi_loss += k * (loss - self._qtr_rsi_loss)
            else:
                self._qtr_rsi_gain = (13.0 * self._qtr_rsi_gain + gain) / 14.0
                self._qtr_rsi_loss = (13.0 * self._qtr_rsi_loss + loss) / 14.0
            ret1 = _clamp((c - prev_c) / (prev_c + eps * prev_c), -1.0, 1.0)

        if self._qtr_count <= self._atr_period:
            self._qtr_tr_sum += tr
            self._qtr_atr = self._qtr_tr_sum / float(self._qtr_count)
        else:
            self._qtr_atr = ((self._atr_period - 1) * self._qtr_atr + tr) / float(self._atr_period)

        self._qtr_prev_close = c
        ema_dist = _clamp(_safe_price_ratio(c - self._qtr_ema9, self._qtr_atr, c, eps), -10.0, 10.0)
        rsi_qtr = _wilder_rsi_norm(self._qtr_rsi_gain, self._qtr_rsi_loss, c)
        self._cached_qtr = [ret1, ema_dist, rsi_qtr]

    def _finalize_1h_bar(self, h: float, lo: float, c: float) -> None:
        eps = self._eps
        self._1h_count += 1
        if self._1h_prev_close is None:
            tr = h - lo
            self._1h_ema9 = c
            self._1h_prev_ema9 = c
            ret1 = 0.0
        else:
            prev_c = self._1h_prev_close
            tr = max(h - lo, abs(h - prev_c), abs(lo - prev_c))
            self._1h_prev_ema9 = self._1h_ema9
            self._1h_ema9 += (2.0 / 10.0) * (c - self._1h_ema9)
            ret1 = _clamp((c - prev_c) / (prev_c + eps * prev_c), -1.0, 1.0)

        if self._1h_count <= self._atr_period:
            self._1h_tr_sum += tr
            self._1h_atr = self._1h_tr_sum / float(self._1h_count)
        else:
            self._1h_atr = ((self._atr_period - 1) * self._1h_atr + tr) / float(self._atr_period)

        self._1h_prev_close = c
        ema_dist = _clamp(_safe_price_ratio(c - self._1h_ema9, self._1h_atr, c, eps), -10.0, 10.0)
        slope = _clamp(
            _safe_price_ratio(self._1h_ema9 - self._1h_prev_ema9, self._1h_atr, c, eps),
            -10.0,
            10.0,
        )
        self._cached_1h = [ret1, ema_dist, slope]

    def _ingest_htf_candle(
        self,
        ts_ms: int,
        close_ts_ms: int,
        o: float,
        h: float,
        lo: float,
        c: float,
        bar_interval_ms: int = 60_000,
    ) -> None:
        # Relative higher timeframes: 15x and 60x base bar (exact 15m and 1h when base=1m)
        qtr_ms = _QTR_MS if bar_interval_ms == 60_000 else 15 * bar_interval_ms
        hour_ms = _HOUR_MS if bar_interval_ms == 60_000 else 60 * bar_interval_ms

        qtr_start = (ts_ms // qtr_ms) * qtr_ms
        if self._qtr_bucket_start is None:
            self._qtr_bucket_start = qtr_start
            self._qtr_open = o
            self._qtr_high = h
            self._qtr_low = lo
            self._qtr_close = c
        elif qtr_start != self._qtr_bucket_start:
            self._finalize_qtr_bar(self._qtr_high, self._qtr_low, self._qtr_close)
            self._qtr_bucket_start = qtr_start
            self._qtr_open = o
            self._qtr_high = h
            self._qtr_low = lo
            self._qtr_close = c
        else:
            if h > self._qtr_high:
                self._qtr_high = h
            if lo < self._qtr_low:
                self._qtr_low = lo
            self._qtr_close = c

        if close_ts_ms >= self._qtr_bucket_start + qtr_ms:
            self._finalize_qtr_bar(self._qtr_high, self._qtr_low, self._qtr_close)
            self._qtr_bucket_start = None

        h1_start = (ts_ms // hour_ms) * hour_ms
        if self._1h_bucket_start is None:
            self._1h_bucket_start = h1_start
            self._1h_open = o
            self._1h_high = h
            self._1h_low = lo
            self._1h_close = c
        elif h1_start != self._1h_bucket_start:
            self._finalize_1h_bar(self._1h_high, self._1h_low, self._1h_close)
            self._1h_bucket_start = h1_start
            self._1h_open = o
            self._1h_high = h
            self._1h_low = lo
            self._1h_close = c
        else:
            if h > self._1h_high:
                self._1h_high = h
            if lo < self._1h_low:
                self._1h_low = lo
            self._1h_close = c

        if close_ts_ms >= self._1h_bucket_start + hour_ms:
            self._finalize_1h_bar(self._1h_high, self._1h_low, self._1h_close)
            self._1h_bucket_start = None

    def update(self, step_view: MarketStepView) -> np.ndarray:
        """Ingest one causal MarketStepView and return (F_MKT,) float32 feature vector."""
        candle = step_view.candle_1m
        o = float(candle.open)
        h = float(candle.high)
        lo = float(candle.low)
        c = float(candle.close)
        v = float(candle.volume)
        eps = self._eps

        self._count += 1
        self._closes.append(c)
        self._highs_stoch.append(h)
        self._lows_stoch.append(lo)
        self._highs_pivot.append(h)
        self._lows_pivot.append(lo)
        self._bb_closes.append(c)
        self._vol_window.append(v)
        typical_price = (h + lo + c) / 3.0
        self._vwap_window_buf.append((typical_price, v))

        # --- True Range & Wilder ATR (exact match with CausalVolatilityEstimator) ---
        if self._prev_close is None:
            tr = h - lo
        else:
            tr = max(h - lo, abs(h - self._prev_close), abs(lo - self._prev_close))

        if self._count <= self._atr_period:
            self._tr_sum += tr
            self._atr = self._tr_sum / float(self._count)
        else:
            self._atr = ((self._atr_period - 1) * self._atr + tr) / float(self._atr_period)

        self._atr_pct = self._atr / max(c, eps * c)

        if self._count <= self._atr_long_period:
            self._tr_long_sum += tr
            self._atr_long = self._tr_long_sum / float(self._count)
        else:
            self._atr_long = (
                (self._atr_long_period - 1) * self._atr_long + tr
            ) / float(self._atr_long_period)

        # --- EMAs & MACD ---
        if self._count == 1:
            self._ema9 = c
            self._ema21 = c
            self._prev_ema21 = c
            self._ema55 = c
            self._ema12 = c
            self._ema26 = c
            self._macd_signal = 0.0
        else:
            self._prev_ema21 = self._ema21
            self._ema9 += (2.0 / 10.0) * (c - self._ema9)
            self._ema21 += (2.0 / 22.0) * (c - self._ema21)
            self._ema55 += (2.0 / 56.0) * (c - self._ema55)
            self._ema12 += (2.0 / 13.0) * (c - self._ema12)
            self._ema26 += (2.0 / 27.0) * (c - self._ema26)
            macd_line = self._ema12 - self._ema26
            self._macd_signal += (2.0 / 10.0) * (macd_line - self._macd_signal)

        macd_hist = (self._ema12 - self._ema26) - self._macd_signal

        # --- Wilder RSIs (14 & 6) & OBV ---
        if self._prev_close is None:
            signed_vol = 0.0
        else:
            diff = c - self._prev_close
            gain = diff if diff > 0.0 else 0.0
            loss = -diff if diff < 0.0 else 0.0

            if self._count <= self._rsi_period + 1:
                k14 = 1.0 / float(self._rsi_period)
                self._rsi14_gain += k14 * (gain - self._rsi14_gain)
                self._rsi14_loss += k14 * (loss - self._rsi14_loss)
            else:
                p14 = float(self._rsi_period)
                self._rsi14_gain = ((p14 - 1.0) * self._rsi14_gain + gain) / p14
                self._rsi14_loss = ((p14 - 1.0) * self._rsi14_loss + loss) / p14

            if self._count <= 7:
                k6 = 1.0 / 6.0
                self._rsi6_gain += k6 * (gain - self._rsi6_gain)
                self._rsi6_loss += k6 * (loss - self._rsi6_loss)
            else:
                self._rsi6_gain = (5.0 * self._rsi6_gain + gain) / 6.0
                self._rsi6_loss = (5.0 * self._rsi6_loss + loss) / 6.0

            if diff > 0.0:
                signed_vol = v
            elif diff < 0.0:
                signed_vol = -v
            else:
                signed_vol = 0.0

        self._ema_signed_vol += (2.0 / 11.0) * (signed_vol - self._ema_signed_vol)

        # --- Wilder ADX / DI ---
        if self._prev_high is not None and self._prev_low is not None:
            up_move = h - self._prev_high
            down_move = self._prev_low - lo
            plus_dm = up_move if (up_move > down_move and up_move > 0.0) else 0.0
            minus_dm = down_move if (down_move > up_move and down_move > 0.0) else 0.0
            pad = float(self._adx_period)
            if self._count <= self._adx_period + 1:
                k_adx = 1.0 / pad
                self._adx_tr_s += k_adx * (tr - self._adx_tr_s)
                self._adx_pdm_s += k_adx * (plus_dm - self._adx_pdm_s)
                self._adx_mdm_s += k_adx * (minus_dm - self._adx_mdm_s)
            else:
                self._adx_tr_s = ((pad - 1.0) * self._adx_tr_s + tr) / pad
                self._adx_pdm_s = ((pad - 1.0) * self._adx_pdm_s + plus_dm) / pad
                self._adx_mdm_s = ((pad - 1.0) * self._adx_mdm_s + minus_dm) / pad

            if self._adx_tr_s <= 1e-15 * c:
                plus_di = 0.0
                minus_di = 0.0
                dx = 0.0
            else:
                plus_di = self._adx_pdm_s / (self._adx_tr_s + eps * c)
                minus_di = self._adx_mdm_s / (self._adx_tr_s + eps * c)
                di_sum = plus_di + minus_di
                dx = 0.0 if di_sum <= 1e-12 else abs(plus_di - minus_di) / di_sum
            self._adx += (dx - self._adx) / pad
        else:
            plus_di = 0.0
            minus_di = 0.0

        self._prev_high = h
        self._prev_low = lo
        self._prev_close = c

        # --- Closed 5m update strictly on new closed 5m candle ---
        if (
            step_view.last_closed_5m is not None
            and step_view.last_closed_5m.close_ts_ms != self._last_closed_5m_ts
        ):
            self._last_closed_5m_ts = step_view.last_closed_5m.close_ts_ms
            self._update_closed_5m(step_view.last_closed_5m)

        # --- Assemble scale-free features ---
        out = np.zeros(F_MKT, dtype=np.float64)

        def _ret(lag: int) -> float:
            if len(self._closes) <= lag:
                return 0.0
            prev = self._closes[-1 - lag]
            return _clamp((c - prev) / (prev + eps * prev), -1.0, 1.0)

        out[_IDX_RET_1] = _ret(1)
        out[_IDX_RET_3] = _ret(3)
        out[_IDX_RET_5] = _ret(5)
        out[_IDX_RET_15] = _ret(15)
        out[_IDX_RET_60] = _ret(60)

        out[_IDX_EMA_FAST_DIST] = _clamp(
            _safe_price_ratio(c - self._ema9, self._atr, c, eps), -10.0, 10.0
        )
        out[_IDX_EMA_SLOW_DIST] = _clamp(
            _safe_price_ratio(c - self._ema21, self._atr, c, eps), -10.0, 10.0
        )
        out[_IDX_EMA_TREND_DIST] = _clamp(
            _safe_price_ratio(c - self._ema55, self._atr, c, eps), -10.0, 10.0
        )
        out[_IDX_EMA_CROSS] = _clamp(
            _safe_price_ratio(self._ema9 - self._ema21, self._atr, c, eps), -10.0, 10.0
        )
        out[_IDX_EMA_SLOPE] = _clamp(
            _safe_price_ratio(self._ema21 - self._prev_ema21, self._atr, c, eps), -10.0, 10.0
        )
        out[_IDX_MACD_HIST] = _clamp(
            _safe_price_ratio(macd_hist, self._atr, c, eps), -10.0, 10.0
        )
        if len(self._closes) > 10:
            roc_num = c - self._closes[-11]
            out[_IDX_ROC_ATR_10] = _clamp(
                _safe_price_ratio(roc_num, self._atr, c, eps), -15.0, 15.0
            )

        # Volatility & oscillators
        out[_IDX_ATR_PCT] = _clamp(self._atr / (c + eps * c), 0.0, 1.0)
        out[_IDX_ATR_RATIO] = _clamp(
            _safe_price_ratio(self._atr - self._atr_long, self._atr_long, c, eps), -5.0, 10.0
        )

        # Bollinger Bands (two-pass centered variance)
        n_bb = len(self._bb_closes)
        bb_mean = sum(self._bb_closes) / float(n_bb)
        bb_var = sum((x - bb_mean) ** 2 for x in self._bb_closes) / float(n_bb)
        bb_std = math.sqrt(max(bb_var, 0.0))
        if bb_std <= 1e-15 * max(bb_mean, 1e-30):
            out[_IDX_BB_POS] = 0.0
        else:
            out[_IDX_BB_POS] = _clamp((c - bb_mean) / (2.0 * bb_std + eps * bb_mean), -3.0, 3.0)
        out[_IDX_BB_WIDTH] = _clamp((4.0 * bb_std) / (bb_mean + eps * bb_mean), 0.0, 2.0)

        out[_IDX_RSI_14] = _wilder_rsi_norm(self._rsi14_gain, self._rsi14_loss, c)
        out[_IDX_RSI_6] = _wilder_rsi_norm(self._rsi6_gain, self._rsi6_loss, c)
        out[_IDX_ADX_14] = _clamp(self._adx, 0.0, 1.0)
        out[_IDX_DI_DIFF_14] = _clamp(plus_di - minus_di, -1.0, 1.0)

        hh_stoch = max(self._highs_stoch)
        ll_stoch = min(self._lows_stoch)
        rng_stoch = hh_stoch - ll_stoch
        if rng_stoch <= 1e-15 * c:
            out[_IDX_STOCH_K_14] = 0.0
        else:
            out[_IDX_STOCH_K_14] = _clamp(
                2.0 * ((c - ll_stoch) / (rng_stoch + eps * c)) - 1.0, -1.0, 1.0
            )

        # Volume & VWAP (two-pass centered variance)
        n_vol = len(self._vol_window)
        vol_mean = sum(self._vol_window) / float(n_vol)
        if vol_mean <= 0.0:
            out[_IDX_VOL_REL_30] = 0.0
            out[_IDX_VOL_Z_30] = 0.0
            out[_IDX_OBV_DELTA_REL] = 0.0
        else:
            out[_IDX_VOL_REL_30] = _clamp(
                _safe_vol_ratio(v - vol_mean, vol_mean, vol_mean, eps), -2.0, 10.0
            )
            vol_var = sum((vx - vol_mean) ** 2 for vx in self._vol_window) / float(n_vol)
            vol_std = math.sqrt(max(vol_var, 0.0))
            if vol_std <= 1e-15 * vol_mean:
                out[_IDX_VOL_Z_30] = 0.0
            else:
                out[_IDX_VOL_Z_30] = _clamp((v - vol_mean) / (vol_std + eps * vol_mean), -5.0, 5.0)
            out[_IDX_OBV_DELTA_REL] = _clamp(
                _safe_vol_ratio(self._ema_signed_vol, vol_mean, vol_mean, eps), -3.0, 3.0
            )

        vwap_vol_sum = sum(vv for _, vv in self._vwap_window_buf)
        if vwap_vol_sum > 0.0:
            vwap = sum(tp * vv for tp, vv in self._vwap_window_buf) / vwap_vol_sum
            vwap_var = (
                sum(vv * (tp - vwap) ** 2 for tp, vv in self._vwap_window_buf) / vwap_vol_sum
            )
        else:
            n_vwap = float(len(self._vwap_window_buf))
            vwap = sum(tp for tp, _ in self._vwap_window_buf) / n_vwap
            vwap_var = sum((tp - vwap) ** 2 for tp, _ in self._vwap_window_buf) / n_vwap
        vwap_std = math.sqrt(max(vwap_var, 0.0))

        out[_IDX_VWAP_DIST_ATR] = _clamp(
            _safe_price_ratio(c - vwap, self._atr, c, eps), -10.0, 10.0
        )
        if vwap_std <= 1e-15 * max(vwap, 1e-30):
            out[_IDX_VWAP_Z] = 0.0
        else:
            out[_IDX_VWAP_Z] = _clamp((c - vwap) / (vwap_std + eps * vwap), -5.0, 5.0)

        out[_IDX_SPREAD_BPS] = _clamp(float(candle.spread_bps) * 1e-2, 0.0, 10.0)
        out[_IDX_FUNDING_BPS] = _clamp(float(candle.funding_rate) * 1e4, -500.0, 500.0)

        # Market structure & candle patterns
        swing_high = max(self._highs_pivot)
        swing_low = min(self._lows_pivot)
        out[_IDX_SWING_HIGH] = _clamp(
            _safe_price_ratio(swing_high - c, self._atr, c, eps), -10.0, 10.0
        )
        out[_IDX_SWING_LOW] = _clamp(
            _safe_price_ratio(c - swing_low, self._atr, c, eps), -10.0, 10.0
        )
        out[_IDX_BODY_ATR] = _clamp(_safe_price_ratio(c - o, self._atr, c, eps), -10.0, 10.0)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - lo
        out[_IDX_UPPER_WICK] = _clamp(
            _safe_price_ratio(upper_wick, self._atr, c, eps), 0.0, 10.0
        )
        out[_IDX_LOWER_WICK] = _clamp(
            _safe_price_ratio(lower_wick, self._atr, c, eps), 0.0, 10.0
        )
        bar_rng = h - lo
        if bar_rng <= 1e-15 * c:
            out[_IDX_CLV] = 0.0
        else:
            out[_IDX_CLV] = _clamp(((c - lo) - (h - c)) / (bar_rng + eps * c), -1.0, 1.0)

        # Closed 5m cached slice (exact bit-for-bit invariance across intra-5m bars)
        out[_IDX_5M_RET_1] = self._cached_closed_5m[0]
        out[_IDX_5M_RET_3] = self._cached_closed_5m[1]
        out[_IDX_5M_EMA_DIST] = self._cached_closed_5m[2]
        out[_IDX_5M_RSI_14] = self._cached_closed_5m[3]
        out[_IDX_5M_ATR_PCT] = self._cached_closed_5m[4]
        out[_IDX_5M_VOL_REL] = self._cached_closed_5m[5]

        # Partial intra-5m causal features
        p5 = step_view.partial_5m
        p5_open = float(p5.open)
        p5_high = float(p5.high)
        p5_low = float(p5.low)
        p5_close = float(p5.close)
        p5_vol = float(p5.volume)
        out[_IDX_P5M_RET] = _clamp((p5_close - p5_open) / (p5_open + eps * p5_open), -1.0, 1.0)
        out[_IDX_P5M_RANGE_ATR] = _clamp(
            _safe_price_ratio(p5_high - p5_low, self._atr, c, eps), 0.0, 20.0
        )
        out[_IDX_P5M_PROGRESS] = _clamp(float(p5.progress), 0.0, 1.0)
        if vol_mean <= 0.0:
            out[_IDX_P5M_VOL_RATIO] = 0.0
        else:
            expected_vol = vol_mean * float(p5.elapsed_minutes)
            out[_IDX_P5M_VOL_RATIO] = _clamp(
                _safe_vol_ratio(p5_vol - expected_vol, expected_vol, expected_vol, eps),
                -2.0,
                10.0,
            )

        # Cyclical time-of-day (UTC)
        tod_frac = float(candle.close_ts_ms % _DAY_MS) / float(_DAY_MS)
        angle = 2.0 * math.pi * tod_frac
        out[_IDX_TOD_SIN] = math.sin(angle)
        out[_IDX_TOD_COS] = math.cos(angle)

        # Higher-timeframe (15x & 60x closed bars) + orderflow imbalance + funding rate trend
        self._ingest_htf_candle(
            candle.ts_ms,
            candle.close_ts_ms,
            o,
            h,
            lo,
            c,
            bar_interval_ms=candle.interval_ms,
        )
        out[_IDX_HTF_QTR_RET_1] = self._cached_qtr[0]
        out[_IDX_HTF_QTR_EMA_DIST] = self._cached_qtr[1]
        out[_IDX_HTF_QTR_RSI_14] = self._cached_qtr[2]
        out[_IDX_HTF_1H_RET_1] = self._cached_1h[0]
        out[_IDX_HTF_1H_EMA_DIST] = self._cached_1h[1]
        out[_IDX_HTF_1H_SLOPE] = self._cached_1h[2]

        # Scale-invariant orderflow pressure proxy in [-1, 1]
        body_pressure = (
            _clamp((c - o) / (bar_rng + eps * c), -1.0, 1.0) if bar_rng > 1e-15 * c else 0.0
        )
        flow_weight = max(v, 0.0)
        alpha_of = 2.0 / 16.0
        self._ewma_signed_flow += alpha_of * (body_pressure * flow_weight - self._ewma_signed_flow)
        self._ewma_abs_flow += alpha_of * (flow_weight - self._ewma_abs_flow)
        if self._ewma_abs_flow <= 1e-15:
            out[_IDX_ORDERFLOW_IMB] = 0.0
        else:
            out[_IDX_ORDERFLOW_IMB] = _clamp(
                self._ewma_signed_flow / (self._ewma_abs_flow + eps * self._ewma_abs_flow),
                -1.0,
                1.0,
            )

        # Funding rate trend (fast - slow EWMA in bps)
        fr_bps = float(candle.funding_rate) * 1e4
        if not self._funding_initialized:
            self._ewma_funding_fast = fr_bps
            self._ewma_funding_slow = fr_bps
            self._funding_initialized = True
        else:
            self._ewma_funding_fast += (2.0 / 15.0) * (fr_bps - self._ewma_funding_fast)
            self._ewma_funding_slow += (2.0 / 61.0) * (fr_bps - self._ewma_funding_slow)
        out[_IDX_FUNDING_TREND] = _clamp(
            self._ewma_funding_fast - self._ewma_funding_slow, -200.0, 200.0
        )

        vec = out.astype(np.float32)
        if not np.all(np.isfinite(vec)):
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return vec
