"""Rolling anti-gambling fitness evaluation with Sortino, Calmar, PF, quadratic DD, and LCB."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from evotrade.core.config import EcologyConfig


@dataclass(frozen=True, slots=True)
class FitnessBreakdown:
    """Decomposed rolling risk-adjusted fitness components for diagnostics & telemetry."""

    score: float
    sortino: float
    calmar: float
    profit_factor: float
    max_drawdown: float
    lcb_factor: float
    shrinkage: float
    bloat_penalty: float
    closed_trades: int


FitnessMetrics = FitnessBreakdown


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
    if not cleaned:
        return np.empty(0, dtype=np.float64)
    return np.asarray(cleaned, dtype=np.float64)


def _sanitize_drawdown(max_drawdown: float) -> float:
    val = float(max_drawdown)
    if not math.isfinite(val):
        return 1.0 if (math.isnan(val) or val > 0.0) else 0.0
    return max(0.0, min(1.0, val))


def compute_fitness_breakdown(
    trade_returns: Sequence[float] | np.ndarray = (),
    max_drawdown: float = 0.0,
    closed_trades: int | None = None,
    *,
    step_returns: Sequence[float] | np.ndarray | None = None,
    bloat_penalty: float = 0.0,
    config: EcologyConfig | None = None,
    w_sortino: float | None = None,
    w_calmar: float | None = None,
    w_profit_factor: float | None = None,
    lambda_dd_quad: float | None = None,
    lcb_z: float | None = None,
    trade_count_shrinkage_k: float | None = None,
) -> FitnessBreakdown:
    """Compute rolling anti-gambling fitness and its individual quantitative components."""
    cfg = config or EcologyConfig()
    eff_w_sortino = cfg.w_sortino if w_sortino is None else float(w_sortino)
    eff_w_calmar = cfg.w_calmar if w_calmar is None else float(w_calmar)
    eff_w_pf = cfg.w_profit_factor if w_profit_factor is None else float(w_profit_factor)
    eff_lambda_dd = cfg.lambda_dd_quad if lambda_dd_quad is None else float(lambda_dd_quad)
    eff_lcb_z = cfg.lcb_z if lcb_z is None else float(lcb_z)
    eff_k = (
        cfg.trade_count_shrinkage_k
        if trade_count_shrinkage_k is None
        else float(trade_count_shrinkage_k)
    )

    dd = _sanitize_drawdown(max_drawdown)
    bloat = max(0.0, float(bloat_penalty)) if math.isfinite(float(bloat_penalty)) else 0.0

    arr = _sanitize_returns(trade_returns)
    step_arr = _sanitize_returns(step_returns)
    eval_arr = arr if arr.size > 0 else step_arr

    n_trades = (
        int(arr.size)
        if closed_trades is None
        else max(int(arr.size), max(0, int(closed_trades)))
    )

    if eval_arr.size == 0:
        dd_pen = eff_lambda_dd * (dd**2)
        score = float(-(dd_pen + bloat))
        return FitnessBreakdown(
            score=score,
            sortino=0.0,
            calmar=0.0,
            profit_factor=0.0,
            max_drawdown=dd,
            lcb_factor=0.0,
            shrinkage=0.0,
            bloat_penalty=bloat,
            closed_trades=n_trades,
        )

    mean_r = float(np.mean(eval_arr))
    downside = np.minimum(eval_arr, 0.0)
    downside_rms = math.sqrt(float(np.mean(np.square(downside))))
    eff_downside = max(downside_rms, 1e-4)
    raw_sortino = mean_r / eff_downside
    sortino_score = math.tanh(raw_sortino / 4.0)

    # Compounded return over the window using log-sum to prevent prod() overflow warnings
    clipped_factors = np.clip(1.0 + eval_arr, 1e-6, 100.0)
    log_prod = float(np.sum(np.log(clipped_factors)))
    if not math.isfinite(log_prod):
        log_prod = 50.0 if mean_r >= 0.0 else -50.0
    cum_ret = math.expm1(max(-50.0, min(log_prod, 50.0)))
    raw_calmar = cum_ret / max(dd, 0.05)
    calmar_score = math.tanh(raw_calmar / 5.0)

    pos_sum = float(np.sum(eval_arr[eval_arr > 0.0]))
    neg_sum = float(np.sum(np.abs(eval_arr[eval_arr < 0.0])))
    if pos_sum <= 1e-12 and neg_sum <= 1e-12:
        pf = 1.0
        pf_score = 0.0
    elif neg_sum <= 1e-12:
        pf = 10.0
        pf_score = math.tanh(math.log(pf))
    elif pos_sum <= 1e-12:
        pf = 1e-4
        pf_score = math.tanh(math.log(pf))
    else:
        pf = min(20.0, max(1e-4, pos_sum / neg_sum))
        pf_score = math.tanh(math.log(pf))

    shrinkage = (
        float(n_trades) / float(n_trades + eff_k)
        if (n_trades + eff_k) > 0.0
        else (1.0 if n_trades > 0 else 0.0)
    )

    std_r = float(np.std(eval_arr, ddof=1)) if eval_arr.size >= 2 else 0.0
    lcb_mean = mean_r - eff_lcb_z * std_r / math.sqrt(float(max(1, eval_arr.size)))
    lcb_conf = max(0.0, min(1.0, lcb_mean / mean_r)) if mean_r > 1e-12 else 0.0
    lcb_factor = shrinkage * (0.10 + 0.90 * lcb_conf)

    raw_edge = eff_w_sortino * sortino_score + eff_w_calmar * calmar_score + eff_w_pf * pf_score
    if n_trades == 0:
        scaled_edge = 0.0
    elif raw_edge > 0.0:
        scaled_edge = raw_edge * lcb_factor
    else:
        scaled_edge = raw_edge

    dd_penalty = eff_lambda_dd * (dd**2)
    score = float(scaled_edge - dd_penalty - bloat)
    if not math.isfinite(score):
        score = -eff_lambda_dd - bloat

    return FitnessBreakdown(
        score=score,
        sortino=float(sortino_score),
        calmar=float(calmar_score),
        profit_factor=float(pf),
        max_drawdown=dd,
        lcb_factor=float(lcb_factor),
        shrinkage=float(shrinkage),
        bloat_penalty=bloat,
        closed_trades=n_trades,
    )


def compute_fitness(
    trade_returns: Sequence[float] | np.ndarray = (),
    max_drawdown: float = 0.0,
    closed_trades: int | None = None,
    *,
    step_returns: Sequence[float] | np.ndarray | None = None,
    bloat_penalty: float = 0.0,
    config: EcologyConfig | None = None,
    w_sortino: float | None = None,
    w_calmar: float | None = None,
    w_profit_factor: float | None = None,
    lambda_dd_quad: float | None = None,
    lcb_z: float | None = None,
    trade_count_shrinkage_k: float | None = None,
) -> float:
    """Compute scalar rolling anti-gambling fitness score."""
    return compute_fitness_breakdown(
        trade_returns=trade_returns,
        max_drawdown=max_drawdown,
        closed_trades=closed_trades,
        step_returns=step_returns,
        bloat_penalty=bloat_penalty,
        config=config,
        w_sortino=w_sortino,
        w_calmar=w_calmar,
        w_profit_factor=w_profit_factor,
        lambda_dd_quad=lambda_dd_quad,
        lcb_z=lcb_z,
        trade_count_shrinkage_k=trade_count_shrinkage_k,
    ).score


score_fitness = compute_fitness
rolling_fitness = compute_fitness
