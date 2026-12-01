"""Seed-randomized Markov-GARCH-Jump-Diurnal synthetic 1m market generator."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from evotrade.core.config import SyntheticParamsConfig
from evotrade.core.rng import make_numpy_rng
from evotrade.core.types import Candle1m, RegimeTag

_REGIME_ORDER: tuple[RegimeTag, ...] = (
    RegimeTag.BULL_TREND,
    RegimeTag.BEAR_TREND,
    RegimeTag.SIDEWAYS,
    RegimeTag.HIGH_VOL_CRASH,
)

_DEFAULT_BASE_PRICES: dict[str, float] = {
    "BTC/USDT": 95_000.0,
    "ETH/USDT": 3_200.0,
    "SOL/USDT": 190.0,
}

# (alpha, beta, base_sigma_1m)
_REGIME_GARCH: tuple[tuple[float, float, float], ...] = (
    (0.08, 0.88, 0.0012),  # BULL_TREND
    (0.10, 0.86, 0.0015),  # BEAR_TREND
    (0.06, 0.89, 0.0007),  # SIDEWAYS
    (0.18, 0.78, 0.0040),  # HIGH_VOL_CRASH
)

# Mean 1m drift sampling bounds (min, max) per regime
_REGIME_DRIFT_BOUNDS: tuple[tuple[float, float], ...] = (
    (1.2e-4, 3.5e-4),  # BULL_TREND
    (-3.5e-4, -1.2e-4),  # BEAR_TREND
    (-3.0e-5, 3.0e-5),  # SIDEWAYS
    (-1.0e-3, -3.0e-4),  # HIGH_VOL_CRASH
)

# Base Poisson jump rate per 1m bar
_REGIME_JUMP_RATES: tuple[float, ...] = (0.0015, 0.0020, 0.0005, 0.0350)

# 8h funding premium per regime
_REGIME_FUNDING_PREMIUM: tuple[float, ...] = (0.00025, -0.00025, 0.00010, -0.00060)

_MS_PER_MIN = 60_000
_MS_PER_DAY = 86_400_000
_T_DOF = 8.0
_T_UNIT_SCALE = math.sqrt((_T_DOF - 2.0) / _T_DOF)


def default_base_price(symbol: str) -> float:
    return _DEFAULT_BASE_PRICES.get(symbol, 100.0)


class SyntheticMarketGenerator:
    """Non-repeating stochastic market generator with Markov regimes, GARCH(1,1),
    Merton Jump-Diffusion, 24h UTC diurnal volume/spread seasonality, and 8h funding.
    """

    def __init__(
        self,
        params: SyntheticParamsConfig | None = None,
        seed: int = 42,
        symbol: str = "BTC/USDT",
        start_ts_ms: int = 1_736_917_200_000,
        funding_interval_ms: int = 28_800_000,
    ) -> None:
        if start_ts_ms % _MS_PER_MIN != 0:
            raise ValueError(f"start_ts_ms ({start_ts_ms}) must align to 60_000 ms")
        self.params = params if params is not None else SyntheticParamsConfig()
        self.base_seed = int(seed)
        self.symbol = symbol
        self.start_ts_ms = int(start_ts_ms)
        self.funding_interval_ms = int(funding_interval_ms)

        self._episode_idx = 0
        self._rng = make_numpy_rng(self.base_seed, "synthetic", "episode", self._episode_idx)
        self._next_ts_ms = self.start_ts_ms
        self._price = (
            float(self.params.base_price)
            if self.params.base_price is not None
            else default_base_price(self.symbol)
        )

        self._transition_matrix = self._sample_transition_matrix()
        self._drifts = self._sample_drifts()
        self._regime_idx = self._sample_initial_regime()
        _, _, init_sigma = _REGIME_GARCH[self._regime_idx]
        self._sigma2 = (init_sigma * self.params.volatility_scale) ** 2
        self._prev_eps = 0.0

    @property
    def transition_matrix(self) -> np.ndarray:
        """Return a copy of the active 4x4 Markov transition matrix."""
        return self._transition_matrix.copy()

    @property
    def current_regime(self) -> RegimeTag:
        return _REGIME_ORDER[self._regime_idx]

    @property
    def next_ts_ms(self) -> int:
        return self._next_ts_ms

    def reanchor_ts(self, next_ts_ms: int) -> None:
        """Align the next generated bar timestamp to a monotonic 60_000 ms boundary."""
        if next_ts_ms % _MS_PER_MIN != 0:
            raise ValueError(f"next_ts_ms ({next_ts_ms}) must align to 60_000 ms")
        self._next_ts_ms = int(next_ts_ms)

    def reanchor_price(self, price: float) -> None:
        """Re-anchor synthetic close price (e.g., on historical -> synthetic switch)."""
        if price <= 0.0 or not math.isfinite(price):
            raise ValueError(f"price must be finite and > 0, got {price}")
        self._price = float(price)

    def _normalized_bias(self) -> np.ndarray:
        weights = np.array(
            [float(self.params.regime_bias.get(tag, 0.0)) for tag in _REGIME_ORDER],
            dtype=np.float64,
        )
        total = float(np.sum(weights))
        if total <= 0.0:
            return np.full(4, 0.25, dtype=np.float64)
        return weights / total

    def _sample_transition_matrix(self) -> np.ndarray:
        w = self._normalized_bias()
        P = np.zeros((4, 4), dtype=np.float64)
        p_alpha = self.params.persistence_alpha
        o_alpha = self.params.offdiag_alpha
        for i in range(4):
            scale = 0.45 if i == 3 else 1.0
            a_i = max(1.05, scale * p_alpha * (0.85 + 0.30 * float(w[i])))
            p_ii = float(np.clip(self._rng.beta(a_i, 1.5), 0.65, 0.994))
            P[i, i] = p_ii

            other_idx = [j for j in range(4) if j != i]
            conc = np.array([o_alpha * float(w[j]) + 1e-3 for j in other_idx], dtype=np.float64)
            off = self._rng.dirichlet(conc) * (1.0 - p_ii)
            for k, j in enumerate(other_idx):
                P[i, j] = float(off[k])

        P /= P.sum(axis=1, keepdims=True)
        return P

    def _sample_drifts(self) -> np.ndarray:
        return np.array(
            [float(self._rng.uniform(lo, hi)) for lo, hi in _REGIME_DRIFT_BOUNDS],
            dtype=np.float64,
        )

    def _sample_initial_regime(self) -> int:
        w = self._normalized_bias()
        return int(self._rng.choice(4, p=w))

    def reset(self, seed: int | None = None, reset_price: bool = True) -> None:
        """Reset generator to episode 0 with optional new base seed."""
        if seed is not None:
            self.base_seed = int(seed)
        self._episode_idx = 0
        self._rng = make_numpy_rng(self.base_seed, "synthetic", "episode", self._episode_idx)
        self._next_ts_ms = self.start_ts_ms
        if reset_price:
            self._price = (
                float(self.params.base_price)
                if self.params.base_price is not None
                else default_base_price(self.symbol)
            )
        self._transition_matrix = self._sample_transition_matrix()
        self._drifts = self._sample_drifts()
        self._regime_idx = self._sample_initial_regime()
        _, _, init_sigma = _REGIME_GARCH[self._regime_idx]
        self._sigma2 = (init_sigma * self.params.volatility_scale) ** 2
        self._prev_eps = 0.0

    def advance_episode(self, episode_idx: int | None = None) -> None:
        """Transition to a fresh non-repeating episode with newly sampled Markov P and drifts."""
        if episode_idx is None:
            self._episode_idx += 1
        else:
            self._episode_idx = int(episode_idx)
        self._rng = make_numpy_rng(self.base_seed, "synthetic", "episode", self._episode_idx)
        self._transition_matrix = self._sample_transition_matrix()
        self._drifts = self._sample_drifts()
        self._regime_idx = self._sample_initial_regime()

    def update_params(self, **kwargs: Any) -> SyntheticParamsConfig:
        """Live-update synthetic parameters and resample P if regime structure changed."""
        merged = self.params.model_dump()
        for k, v in kwargs.items():
            if k not in merged:
                raise ValueError(f"Unknown synthetic parameter: {k!r}")
            merged[k] = v
        new_params = SyntheticParamsConfig.model_validate(merged)
        resample_p = (
            new_params.regime_bias != self.params.regime_bias
            or new_params.persistence_alpha != self.params.persistence_alpha
            or new_params.offdiag_alpha != self.params.offdiag_alpha
        )
        self.params = new_params
        if resample_p:
            self._transition_matrix = self._sample_transition_matrix()
        return self.params

    def _effective_garch(self, regime_idx: int) -> tuple[float, float, float]:
        base_a, base_b, base_sig = _REGIME_GARCH[regime_idx]
        alpha = min(base_a * self.params.garch_alpha_scale, 0.45)
        beta = min(base_b * self.params.garch_beta_scale, 0.96)
        if alpha + beta >= 0.995:
            scale = 0.990 / (alpha + beta)
            alpha *= scale
            beta *= scale
        sigma_bar = base_sig * self.params.volatility_scale
        omega = (sigma_bar**2) * max(1.0 - alpha - beta, 1e-4)
        return omega, alpha, beta

    def _sample_jumps(self, regime_idx: int) -> tuple[int, float]:
        rate = _REGIME_JUMP_RATES[regime_idx] * self.params.jump_intensity
        if rate <= 0.0:
            return 0, 0.0
        n_jumps = int(self._rng.poisson(rate))
        if n_jumps <= 0:
            return 0, 0.0
        j_scale = self.params.jump_scale
        total_j = 0.0
        for _ in range(n_jumps):
            if regime_idx == 0:
                j = float(self._rng.normal(0.003 * j_scale, 0.006 * j_scale))
            elif regime_idx == 1:
                j = float(self._rng.normal(-0.004 * j_scale, 0.008 * j_scale))
            elif regime_idx == 2:
                j = float(self._rng.normal(0.0, 0.003 * j_scale))
            else:
                if self._rng.random() < 0.75:
                    j = float(self._rng.normal(-0.015 * j_scale, 0.012 * j_scale))
                else:
                    j = float(self._rng.normal(0.008 * j_scale, 0.008 * j_scale))
            total_j += j
        return n_jumps, float(np.clip(total_j, -0.25, 0.25))

    def next_bar(self) -> tuple[Candle1m, RegimeTag]:
        """Generate one causal 1m OHLCV bar and advance internal Markov-GARCH state."""
        ts_ms = self._next_ts_ms
        self._next_ts_ms += _MS_PER_MIN

        # 1. Markov transition
        probs = self._transition_matrix[self._regime_idx]
        self._regime_idx = int(self._rng.choice(4, p=probs))
        regime_tag = _REGIME_ORDER[self._regime_idx]

        # 2. GARCH(1,1) conditional variance
        omega, alpha, beta = self._effective_garch(self._regime_idx)
        sigma2 = omega + alpha * (self._prev_eps**2) + beta * self._sigma2
        sigma = float(np.clip(math.sqrt(max(sigma2, 1e-12)), 1e-5, 0.15))
        self._sigma2 = sigma * sigma

        z = float(self._rng.standard_t(_T_DOF)) * _T_UNIT_SCALE
        eps = sigma * z
        self._prev_eps = eps

        # 3. Jump-Diffusion return & OHLC construction
        n_jumps, j_tot = self._sample_jumps(self._regime_idx)
        mu = float(self._drifts[self._regime_idx])
        log_ret = mu - 0.5 * self._sigma2 + eps + j_tot

        open_px = max(self._price, 1e-6)
        close_px = max(open_px * math.exp(log_ret), 1e-6)
        self._price = close_px

        w_up = abs(float(self._rng.normal(0.0, 0.55 * sigma)))
        w_dn = abs(float(self._rng.normal(0.0, 0.55 * sigma)))
        if j_tot < 0.0:
            w_dn += abs(j_tot) * float(self._rng.uniform(0.1, 0.5))
        elif j_tot > 0.0:
            w_up += abs(j_tot) * float(self._rng.uniform(0.1, 0.4))

        high_px = max(open_px, close_px) * math.exp(w_up)
        low_px = max(min(open_px, close_px) * math.exp(-w_dn), 1e-6)
        if high_px < low_px:
            high_px = low_px

        # 4. 24h UTC Diurnal volume & spread seasonality
        u_day = float(ts_ms % _MS_PER_DAY) / float(_MS_PER_DAY)
        amp = self.params.diurnal_amplitude
        raw_diurnal = 1.0 + amp * (
            0.85 * math.sin(2.0 * math.pi * (u_day - 0.50))
            + 0.45 * math.cos(4.0 * math.pi * (u_day - 0.58))
        )
        d_vol = max(0.25, raw_diurnal)
        vol_mult = 1.0 + 2.5 * (sigma / 0.0012) + 4.0 * abs(j_tot)
        volume = (
            self.params.base_volume
            * d_vol
            * vol_mult
            * math.exp(float(self._rng.normal(0.0, 0.35)))
        )
        volume = max(volume, 1e-6)

        spread_raw = (
            self.params.base_spread_bps / math.sqrt(d_vol)
            + 1.5 * (sigma / 0.0012)
            + (6.0 if n_jumps > 0 else 0.0)
        )
        spread_noise = float(np.clip(math.exp(float(self._rng.normal(0.0, 0.10))), 0.8, 1.5))
        spread_bps = float(
            np.clip(self.params.spread_scale * spread_raw * spread_noise, 0.5, 150.0)
        )

        # 5. 8h UTC funding rate
        if ts_ms % self.funding_interval_ms == 0:
            prem = _REGIME_FUNDING_PREMIUM[self._regime_idx]
            funding_rate = float(
                np.clip(prem + float(self._rng.normal(0.0, 0.00008)), -0.0075, 0.0075)
            )
        else:
            funding_rate = 0.0

        candle = Candle1m(
            ts_ms=ts_ms,
            open=open_px,
            high=high_px,
            low=low_px,
            close=close_px,
            volume=volume,
            funding_rate=funding_rate,
            spread_bps=spread_bps,
        )
        return candle, regime_tag

    def generate_bars(self, n: int) -> tuple[list[Candle1m], list[RegimeTag]]:
        """Generate n sequential 1m bars and their true regime tags."""
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        candles: list[Candle1m] = []
        regimes: list[RegimeTag] = []
        for _ in range(n):
            c, r = self.next_bar()
            candles.append(c)
            regimes.append(r)
        return candles, regimes

    def generate_dataframe(self, n: int) -> pd.DataFrame:
        """Generate n bars directly as a validated OHLCV DataFrame."""
        candles, regimes = self.generate_bars(n)
        rows = [
            {
                "ts_ms": c.ts_ms,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
                "funding_rate": c.funding_rate,
                "spread_bps": c.spread_bps,
                "regime_tag": r.value,
            }
            for c, r in zip(candles, regimes, strict=True)
        ]
        return pd.DataFrame(rows)


# Clean alias for compatibility
SyntheticParams = SyntheticParamsConfig
