"""Politis-Romano Stationary Block Bootstrap and trade/cost perturbation tests."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _sanitize_returns(values: Sequence[float] | np.ndarray | None) -> np.ndarray:
    if values is None:
        return np.empty(0, dtype=np.float64)
    if isinstance(values, np.ndarray):
        if values.size == 0 or np.issubdtype(values.dtype, np.bool_):
            return np.empty(0, dtype=np.float64)
        if np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer):
            arr = np.asarray(values, dtype=np.float64).ravel()
            return arr[np.isfinite(arr)]
        iter_vals: Iterable[Any] = values.ravel()
    else:
        if len(values) == 0:
            return np.empty(0, dtype=np.float64)
        iter_vals = values

    cleaned = [
        float(v)
        for v in iter_vals
        if isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, (bool, np.bool_))
        and math.isfinite(float(v))
    ]
    return np.asarray(cleaned, dtype=np.float64) if cleaned else np.empty(0, dtype=np.float64)


def _compounded_return_and_dd(
    sample: np.ndarray, initial_capital: float
) -> tuple[float, float]:
    if sample.size == 0:
        return 0.0, 0.0
    factors = np.clip(1.0 + sample, 1e-6, 100.0)
    log_eq = np.cumsum(np.log(factors))
    log_eq_clipped = np.clip(log_eq, -50.0, 50.0)
    total_ret = float(math.expm1(float(log_eq_clipped[-1])))

    eq = initial_capital * np.exp(log_eq_clipped)
    eq_path = np.empty(eq.size + 1, dtype=np.float64)
    eq_path[0] = initial_capital
    eq_path[1:] = eq
    peaks = np.maximum.accumulate(eq_path)
    drawdowns = (peaks - eq_path) / np.maximum(peaks, 1e-12)
    max_dd = float(np.max(drawdowns))
    return total_ret, min(1.0, max(0.0, max_dd))


def _profit_factor(sample: np.ndarray) -> float:
    if sample.size == 0:
        return 0.0
    pos = float(np.sum(sample[sample > 0.0]))
    neg = float(np.sum(np.abs(sample[sample < 0.0])))
    if pos <= 1e-12 and neg <= 1e-12:
        return 1.0
    if neg <= 1e-12:
        return 20.0
    if pos <= 1e-12:
        return 0.0
    return min(20.0, pos / neg)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Summary distribution from Politis-Romano Stationary Block Bootstrap."""

    p05_ret: float
    p50_ret: float
    p95_ret: float
    prob_positive: float
    p95_dd: float
    mean_ret: float
    n_resamples: int
    mean_block_len: int
    seed: int

    def __getitem__(self, key: str) -> float | int:
        if hasattr(self, key):
            val = getattr(self, key)
            if isinstance(val, (int, float)):
                return val
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return key in (
            "p05_ret",
            "p50_ret",
            "p95_ret",
            "prob_positive",
            "p95_dd",
            "mean_ret",
            "n_resamples",
            "mean_block_len",
            "seed",
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "p05_ret": self.p05_ret,
            "p50_ret": self.p50_ret,
            "p95_ret": self.p95_ret,
            "prob_positive": self.prob_positive,
            "p95_dd": self.p95_dd,
            "mean_ret": self.mean_ret,
            "n_resamples": self.n_resamples,
            "mean_block_len": self.mean_block_len,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class PerturbationResult:
    """Summary from Monte Carlo trade-skip and execution-cost perturbation."""

    pass_rate: float
    p05_ret: float
    p50_ret: float
    p95_dd: float
    mean_pf: float
    n_iter: int
    slippage_jitter: float
    skip_prob: float
    seed: int

    def __getitem__(self, key: str) -> float | int:
        if hasattr(self, key):
            val = getattr(self, key)
            if isinstance(val, (int, float)):
                return val
        raise KeyError(key)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "pass_rate": self.pass_rate,
            "p05_ret": self.p05_ret,
            "p50_ret": self.p50_ret,
            "p95_dd": self.p95_dd,
            "mean_pf": self.mean_pf,
            "n_iter": self.n_iter,
            "slippage_jitter": self.slippage_jitter,
            "skip_prob": self.skip_prob,
            "seed": self.seed,
        }


def stationary_block_bootstrap(
    returns: Sequence[float] | np.ndarray,
    n_resamples: int = 1000,
    mean_block_len: int = 30,
    seed: int = 42,
    initial_capital: float = 100.0,
    *,
    n_iter: int | None = None,
) -> BootstrapResult:
    """Run deterministic Politis-Romano (1994) Stationary Block Bootstrap.

    Block lengths follow a geometric distribution with restart probability
    `p = 1.0 / mean_block_len` and circular wraparound modulo `len(returns)`.
    """
    eff_resamples = max(1, int(n_iter if n_iter is not None else n_resamples))
    eff_block_len = max(1, int(mean_block_len))
    eff_seed = int(seed)
    eff_cap = max(1e-6, float(initial_capital))

    arr = _sanitize_returns(returns)
    n = int(arr.size)
    if n == 0:
        return BootstrapResult(
            p05_ret=0.0,
            p50_ret=0.0,
            p95_ret=0.0,
            prob_positive=0.0,
            p95_dd=1.0,
            mean_ret=0.0,
            n_resamples=eff_resamples,
            mean_block_len=eff_block_len,
            seed=eff_seed,
        )

    p_restart = min(1.0, 1.0 / float(eff_block_len))
    rng = np.random.default_rng(eff_seed)

    total_rets = np.empty(eff_resamples, dtype=np.float64)
    max_dds = np.empty(eff_resamples, dtype=np.float64)

    for b in range(eff_resamples):
        restart_mask = rng.random(n) < p_restart
        restart_mask[0] = True
        random_starts = rng.integers(0, n, size=n)

        indices = np.empty(n, dtype=np.int64)
        cur = int(random_starts[0])
        indices[0] = cur
        for t in range(1, n):
            cur = int(random_starts[t]) if restart_mask[t] else (cur + 1) % n
            indices[t] = cur

        sample = arr[indices]
        ret, dd = _compounded_return_and_dd(sample, eff_cap)
        total_rets[b] = ret
        max_dds[b] = dd

    p05, p50, p95 = np.percentile(total_rets, [5.0, 50.0, 95.0])
    return BootstrapResult(
        p05_ret=float(p05),
        p50_ret=float(p50),
        p95_ret=float(p95),
        prob_positive=float(np.mean(total_rets > 0.0)),
        p95_dd=float(np.percentile(max_dds, 95.0)),
        mean_ret=float(np.mean(total_rets)),
        n_resamples=eff_resamples,
        mean_block_len=eff_block_len,
        seed=eff_seed,
    )


def trade_perturbation_test(
    returns: Sequence[float] | np.ndarray,
    n_iter: int = 200,
    slippage_jitter: float = 0.30,
    skip_prob: float = 0.05,
    seed: int = 42,
    initial_capital: float = 100.0,
    baseline_cost_per_trade: float = 0.001,
    min_pf: float = 1.0,
    max_dd_limit: float = 0.35,
) -> PerturbationResult:
    """Monte Carlo trade-skip and execution cost/slippage perturbation test."""
    eff_iter = max(1, int(n_iter))
    eff_jitter = max(0.0, float(slippage_jitter))
    eff_skip = min(0.95, max(0.0, float(skip_prob)))
    eff_seed = int(seed)
    eff_cap = max(1e-6, float(initial_capital))

    arr = _sanitize_returns(returns)
    n = int(arr.size)
    if n == 0:
        return PerturbationResult(
            pass_rate=0.0,
            p05_ret=0.0,
            p50_ret=0.0,
            p95_dd=1.0,
            mean_pf=0.0,
            n_iter=eff_iter,
            slippage_jitter=eff_jitter,
            skip_prob=eff_skip,
            seed=eff_seed,
        )

    rng = np.random.default_rng(eff_seed)
    tot_rets = np.empty(eff_iter, dtype=np.float64)
    max_dds = np.empty(eff_iter, dtype=np.float64)
    pfs = np.empty(eff_iter, dtype=np.float64)
    passes = 0

    for i in range(eff_iter):
        keep = rng.random(n) >= eff_skip
        if not np.any(keep):
            keep[int(rng.integers(0, n))] = True
        sub = arr[keep]
        # Asymmetric cost degradation + symmetric execution jitter
        extra_cost = np.abs(rng.normal(0.0, eff_jitter * baseline_cost_per_trade, size=sub.size))
        mult_noise = 1.0 + rng.uniform(-0.15 * eff_jitter, 0.15 * eff_jitter, size=sub.size)
        perturbed = np.where(sub >= 0.0, sub * mult_noise, sub) - extra_cost

        ret, dd = _compounded_return_and_dd(perturbed, eff_cap)
        pf = _profit_factor(perturbed)
        tot_rets[i] = ret
        max_dds[i] = dd
        pfs[i] = pf
        if ret > 0.0 and pf >= min_pf and dd <= max_dd_limit:
            passes += 1

    p05, p50 = np.percentile(tot_rets, [5.0, 50.0])
    return PerturbationResult(
        pass_rate=float(passes) / float(eff_iter),
        p05_ret=float(p05),
        p50_ret=float(p50),
        p95_dd=float(np.percentile(max_dds, 95.0)),
        mean_pf=float(np.mean(pfs)),
        n_iter=eff_iter,
        slippage_jitter=eff_jitter,
        skip_prob=eff_skip,
        seed=eff_seed,
    )


__all__ = [
    "BootstrapResult",
    "PerturbationResult",
    "stationary_block_bootstrap",
    "trade_perturbation_test",
]
