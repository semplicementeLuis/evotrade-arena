"""Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import kurtosis, norm, skew

_EULER_GAMMA = 0.5772156649015329


def deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    n_trials: int = 1,
    *,
    n_trials_effective: int | None = None,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    sharpe_variance: float | None = None,
    sr_benchmark: float = 0.0,
) -> float:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio in [0.0, 1.0].

    Adjusts the observed Sharpe ratio for non-normality (skewness and Pearson kurtosis)
    and multiple-testing selection bias across `n_trials` independent strategy trials.
    """
    arr = np.asarray(returns, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 2:
        return 0.0

    std = float(np.std(arr, ddof=1))
    if not math.isfinite(std) or std <= 1e-15:
        return 0.0

    mean_r = float(np.mean(arr))
    if not math.isfinite(mean_r):
        return 0.0
    sr_hat = mean_r / std

    raw_skew = float(skew(arr, bias=False)) if n >= 3 else 0.0
    sr_skew = raw_skew if math.isfinite(raw_skew) else 0.0

    raw_kurt = float(kurtosis(arr, fisher=False, bias=False)) if n >= 4 else 3.0
    sr_kurt = raw_kurt if math.isfinite(raw_kurt) else 3.0

    # Variance of the Sharpe ratio estimator under non-normal returns:
    # sigma^2(SR) = (1 - gamma3 * SR + ((gamma4 - 1) / 4) * SR^2) / (T - 1)
    var_num = 1.0 - sr_skew * sr_hat + ((sr_kurt - 1.0) / 4.0) * (sr_hat**2)
    var_sr = max(1e-12, var_num) / float(n - 1)
    sigma_sr = math.sqrt(var_sr)

    eff_trials = int(n_trials_effective if n_trials_effective is not None else n_trials)
    eff_trials = max(1, eff_trials)

    if eff_trials <= 1:
        sr_zero = float(sr_benchmark)
    else:
        if sharpe_variance is not None and math.isfinite(float(sharpe_variance)):
            cross_var = max(0.0, float(sharpe_variance))
        elif trial_sharpes is not None:
            ts = np.asarray(trial_sharpes, dtype=np.float64).ravel()
            ts = ts[np.isfinite(ts)]
            cross_var = float(np.var(ts, ddof=1)) if ts.size >= 2 else (1.0 / float(n - 1))
        else:
            cross_var = 1.0 / float(n - 1)

        p1 = 1.0 - (1.0 / float(eff_trials))
        p2 = 1.0 - (1.0 / (float(eff_trials) * math.e))
        z1 = float(norm.ppf(p1))
        z2 = float(norm.ppf(p2))
        expected_max_sr = math.sqrt(cross_var) * (
            (1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2
        )
        sr_zero = float(sr_benchmark) + expected_max_sr

    z_stat = (sr_hat - sr_zero) / sigma_sr
    if not math.isfinite(z_stat):
        return 1.0 if sr_hat > sr_zero else 0.0
    dsr = float(norm.cdf(z_stat))
    if not math.isfinite(dsr):
        return 0.0
    return float(min(1.0, max(0.0, dsr)))


compute_dsr = deflated_sharpe_ratio


__all__ = [
    "compute_dsr",
    "deflated_sharpe_ratio",
]
