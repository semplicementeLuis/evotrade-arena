"""Hermetic 3-stage validation pipeline (OOS/WF/Cross-Asset, Bootstrap, Stress & DSR)."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evotrade.breeds.base import encode_agent_state
from evotrade.core.config import (
    ArenaConfig,
    FeaturesConfig,
    SimConfig,
    ValidationConfig,
)
from evotrade.core.interfaces import BaseAgent
from evotrade.core.rng import derive_seed
from evotrade.core.types import (
    AgentDecision,
    Candle1m,
    MarketStepView,
    PairConstraints,
    PositionSide,
)
from evotrade.data.cache import df_to_candles, load_offline_fixture
from evotrade.data.ccxt_loader import CCXTHistoricalLoader
from evotrade.data.synthetic import SyntheticMarketGenerator
from evotrade.features.ring_buffer import FeaturePipeline
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.engine import SimulatorEngine
from evotrade.sim.microstructure import MicrostructureConfig
from evotrade.sim.timeframe import TimeframeAligner
from evotrade.validation.bootstrap import (
    BootstrapResult,
    PerturbationResult,
    _compounded_return_and_dd,
    _profit_factor,
    _sanitize_returns,
    stationary_block_bootstrap,
    trade_perturbation_test,
)
from evotrade.validation.dsr import deflated_sharpe_ratio
from evotrade.validation.splits import holdout_oos_split, walk_forward_splits


class ValidationThresholds(BaseModel):
    """Quantitative pass/fail thresholds aligned with ValidationConfig."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    embargo_candles: int = Field(default=120, ge=1)
    purged_embargo_candles: int = Field(default=120, ge=1)
    walk_forward_folds: int = Field(default=4, ge=2)

    s1_min_oos_sharpe: float = 0.80
    s1_min_oos_sortino: float = 1.10
    s1_min_oos_pf: float = 1.15
    s1_max_oos_dd: float = 0.25
    s1_min_oos_trades: int = 30
    s1_min_wf_positive_folds: int = 3
    s1_min_cross_asset_pf: float = 1.05
    s1_min_cross_asset_positive_ratio: float = 0.50

    bootstrap_iterations: int = Field(default=1000, ge=10)
    bootstrap_mean_block_len: int = Field(default=30, ge=2)
    s2_min_p05_return: float = -0.02
    s2_min_p50_return: float = 0.05
    s2_min_prob_positive: float = 0.80
    s2_max_p95_dd: float = 0.35

    perturbation_iterations: int = Field(default=200, ge=10)
    perturbation_slippage_jitter: float = 0.30
    perturbation_skip_prob: float = 0.05
    s2_min_perturbation_pass_rate: float = 0.80

    stress_slippage_mult: float = 2.0
    stress_maker_fee: float = 0.0004
    stress_taker_fee: float = 0.0011
    stress_latency_candles: int = 1
    s3_min_stress_pf: float = 1.00
    s3_max_stress_dd: float = 0.35
    s3_min_dsr: float = 0.95

    export_min_k: int = 3
    export_top_k: int = 5
    cross_asset_symbols: list[str] = Field(default_factory=lambda: ["ETH/USDT", "SOL/USDT"])

    @model_validator(mode="after")
    def _sync_embargo(self) -> ValidationThresholds:
        fields = self.model_fields_set
        if "purged_embargo_candles" in fields and "embargo_candles" not in fields:
            self.embargo_candles = self.purged_embargo_candles
        else:
            self.purged_embargo_candles = self.embargo_candles
        return self

    @classmethod
    def from_config(cls, cfg: ValidationConfig) -> ValidationThresholds:
        data = cfg.model_dump()
        data["purged_embargo_candles"] = cfg.embargo_candles
        return cls.model_validate(data)


class ReturnMetrics(BaseModel):
    """Aggregate performance metrics computed from a return series."""

    model_config = ConfigDict(allow_inf_nan=False)

    n_trades: int
    total_return: float
    sharpe: float
    sortino: float
    profit_factor: float
    max_drawdown: float


class ReplayMetrics(BaseModel):
    """Full causal simulator replay metrics for an agent over a MarketStepView window."""

    model_config = ConfigDict(allow_inf_nan=False)

    trade_returns: list[float]
    step_returns: list[float]
    equity_curve: list[float]
    max_drawdown: float
    sharpe: float
    sortino: float
    profit_factor: float
    total_return: float
    closed_trades: int


class Stage1Report(BaseModel):
    """Stage 1 output: Purged OOS, Walk-Forward OOS, and Cross-Asset OOS."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    failed_checks: list[str] = Field(default_factory=list)
    oos_trades: int = 0
    oos_sharpe: float = 0.0
    oos_sortino: float = 0.0
    oos_pf: float = 0.0
    oos_max_dd: float = 0.0
    oos_total_return: float = 0.0
    wf_folds_total: int = 0
    wf_positive_folds: int = 0
    cross_asset_pfs: dict[str, float] = Field(default_factory=dict)
    cross_asset_positive_ratio: float = 0.0


class Stage2Report(BaseModel):
    """Stage 2 output: Stationary Block Bootstrap & trade/cost perturbation."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    failed_checks: list[str] = Field(default_factory=list)
    bootstrap_p05_ret: float = 0.0
    bootstrap_p50_ret: float = 0.0
    bootstrap_p95_ret: float = 0.0
    bootstrap_prob_positive: float = 0.0
    bootstrap_p95_dd: float = 1.0
    perturbation_pass_rate: float = 0.0
    perturbation_p50_ret: float = 0.0
    perturbation_p95_dd: float = 1.0


class Stage3Report(BaseModel):
    """Stage 3 output: 2x slippage / 2x fees / +1 latency stress + Deflated Sharpe Ratio."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    failed_checks: list[str] = Field(default_factory=list)
    dsr: float = 0.0
    n_trials: int = 1
    stress_pfs: dict[str, float] = Field(default_factory=dict)
    stress_max_dds: dict[str, float] = Field(default_factory=dict)


class FinalistValidationReport(BaseModel):
    """Unified 3-stage validation report for candidate selection and export."""

    model_config = ConfigDict(allow_inf_nan=False)

    passed: bool
    failed_checks: list[str] = Field(default_factory=list)
    bot_id: str | None = None
    breed: str | None = None
    dsr: float = 0.0
    stage1: Stage1Report
    stage2: Stage2Report
    stage3: Stage3Report


def _coerce_thresholds(
    thresholds: ValidationThresholds | ValidationConfig | None,
) -> ValidationThresholds:
    if thresholds is None:
        return ValidationThresholds()
    if isinstance(thresholds, ValidationThresholds):
        return thresholds
    return ValidationThresholds.from_config(thresholds)


def compute_return_metrics(
    returns: Sequence[float] | np.ndarray,
    initial_capital: float = 100.0,
    explicit_max_dd: float | None = None,
) -> ReturnMetrics:
    """Compute Sharpe, Sortino, Profit Factor, compounded return, and MaxDD."""
    arr = _sanitize_returns(returns)
    n = int(arr.size)
    if n == 0:
        dd = float(explicit_max_dd) if explicit_max_dd is not None else 0.0
        return ReturnMetrics(
            n_trades=0,
            total_return=0.0,
            sharpe=0.0,
            sortino=0.0,
            profit_factor=0.0,
            max_drawdown=dd,
        )

    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    if std_r > 1e-12:
        sharpe = mean_r / std_r
    elif mean_r > 1e-12:
        sharpe = 10.0
    elif mean_r < -1e-12:
        sharpe = -10.0
    else:
        sharpe = 0.0

    downside = np.minimum(arr, 0.0)
    downside_rms = math.sqrt(float(np.mean(np.square(downside))))
    if downside_rms > 1e-12:
        sortino = mean_r / downside_rms
    elif mean_r > 1e-12:
        sortino = 10.0
    elif mean_r < -1e-12:
        sortino = -10.0
    else:
        sortino = 0.0

    pf = _profit_factor(arr)
    tot_ret, calc_dd = _compounded_return_and_dd(arr, initial_capital)
    eff_dd = max(calc_dd, float(explicit_max_dd)) if explicit_max_dd is not None else calc_dd
    return ReturnMetrics(
        n_trades=n,
        total_return=tot_ret,
        sharpe=float(sharpe),
        sortino=float(sortino),
        profit_factor=float(pf),
        max_drawdown=min(1.0, max(0.0, float(eff_dd))),
    )


def replay_agent_on_steps(
    agent: BaseAgent,
    step_views: Sequence[MarketStepView],
    constraints: PairConstraints,
    sim_config: SimConfig,
    features_config: FeaturesConfig,
    micro_config: MicrostructureConfig | None = None,
    latency_candles: int = 0,
    initial_capital: float | None = None,
) -> ReplayMetrics:
    """Replay a single BaseAgent causally over MarketStepView bars using SimulatorEngine."""
    if len(step_views) < 2:
        cap = float(initial_capital if initial_capital is not None else sim_config.initial_capital)
        return ReplayMetrics(
            trade_returns=[],
            step_returns=[],
            equity_curve=[cap],
            max_drawdown=0.0,
            sharpe=0.0,
            sortino=0.0,
            profit_factor=0.0,
            total_return=0.0,
            closed_trades=0,
        )

    eff_cap = float(initial_capital if initial_capital is not None else sim_config.initial_capital)
    eff_micro = (
        micro_config
        if micro_config is not None
        else MicrostructureConfig.from_sim_config(sim_config, atr_period=features_config.atr_period)
    )
    engine = SimulatorEngine(
        constraints=constraints,
        initial_capital=eff_cap,
        max_leverage=sim_config.max_leverage,
        micro_config=eff_micro,
    )
    eff_cap_buf = max(features_config.ring_buffer_capacity, agent.required_window + 16)
    eff_feat_cfg = features_config.model_copy(update={"ring_buffer_capacity": eff_cap_buf})
    pipeline = FeaturePipeline.from_config(eff_feat_cfg, device="cpu")

    buf_idx = pipeline.push_step(step_views[0])
    engine.seed_volatility(step_views[0].candle_1m)

    lat = max(0, int(latency_candles))
    flat_dec = AgentDecision(direction=PositionSide.FLAT, size_pct=0.0)
    pending: deque[AgentDecision] = deque([flat_dec] * lat)

    trade_returns: list[float] = []
    step_returns: list[float] = []
    equity_curve: list[float] = [eff_cap]
    peak_eq = eff_cap
    max_dd = 0.0
    prev_eq = eff_cap

    for idx in range(len(step_views) - 1):
        cur_view = step_views[idx]
        next_view = step_views[idx + 1]
        causal_atr = engine.causal_atr if engine.causal_atr > 0.0 else pipeline.atr

        agent_state = encode_agent_state(
            account=engine.state,
            timing=agent.timing_genes,
            current_price=cur_view.candle_1m.close,
            causal_atr=causal_atr,
            eps=eff_feat_cfg.eps,
        )
        market_win = pipeline.get_causal_numpy(buf_idx, agent.required_window)
        raw_dec = agent.decide(market_win, agent_state, constraints)
        if lat > 0:
            pending.append(raw_dec)
            decision = pending.popleft()
        else:
            decision = raw_dec

        report = engine.step(
            decision=decision,
            timing_genes=agent.timing_genes,
            prev_close=cur_view.candle_1m.close,
            candle_next=next_view.candle_1m,
            step_idx=next_view.step_idx,
            is_funding_step=next_view.is_funding_step,
            bot_id=agent.bot_id,
        )
        buf_idx = pipeline.push_step(next_view)

        eq_after = float(report.equity_after)
        equity_curve.append(eq_after)
        if prev_eq > 1e-12:
            step_returns.append((eq_after - prev_eq) / prev_eq)
        else:
            step_returns.append(0.0)
        prev_eq = eq_after

        if eq_after > peak_eq:
            peak_eq = eq_after
        elif peak_eq > 0.0:
            dd = (peak_eq - eq_after) / peak_eq
            if dd > max_dd:
                max_dd = dd

        trade_returns.extend(float(r) for r in report.closed_trade_returns)

    metrics = compute_return_metrics(
        trade_returns,
        initial_capital=eff_cap,
        explicit_max_dd=max_dd,
    )
    total_ret = (equity_curve[-1] / eff_cap) - 1.0 if eff_cap > 0.0 else 0.0
    return ReplayMetrics(
        trade_returns=trade_returns,
        step_returns=step_returns,
        equity_curve=equity_curve,
        max_drawdown=min(1.0, max(0.0, max_dd)),
        sharpe=metrics.sharpe,
        sortino=metrics.sortino,
        profit_factor=metrics.profit_factor,
        total_return=float(total_ret),
        closed_trades=len(trade_returns),
    )


def run_stage1(
    oos_returns: Sequence[float] | np.ndarray,
    fold_returns: Sequence[Sequence[float] | np.ndarray] | None = None,
    cross_asset_returns: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    thresholds: ValidationThresholds | ValidationConfig | None = None,
    *,
    total_bars: int | None = None,
    embargo_candles: int | None = None,
    oos_max_drawdown: float | None = None,
) -> Stage1Report:
    """Stage 1: Purged OOS metrics, 4-fold Walk-Forward OOS, and Cross-Asset OOS."""
    t = _coerce_thresholds(thresholds)
    failed: list[str] = []

    if embargo_candles is not None and int(embargo_candles) < t.purged_embargo_candles:
        failed.append(
            f"embargo_candles ({embargo_candles}) < required ({t.purged_embargo_candles})"
        )
    if total_bars is not None:
        try:
            walk_forward_splits(
                total_bars=int(total_bars),
                n_folds=t.walk_forward_folds,
                embargo=t.purged_embargo_candles,
            )
        except ValueError as exc:
            failed.append(f"walk_forward_splits_failed: {exc}")

    oos_m = compute_return_metrics(oos_returns, explicit_max_dd=oos_max_drawdown)
    if oos_m.n_trades < t.s1_min_oos_trades:
        failed.append(f"oos_trades ({oos_m.n_trades}) < {t.s1_min_oos_trades}")
    if oos_m.sharpe < t.s1_min_oos_sharpe:
        failed.append(f"oos_sharpe ({oos_m.sharpe:.3f}) < {t.s1_min_oos_sharpe:.3f}")
    if oos_m.sortino < t.s1_min_oos_sortino:
        failed.append(f"oos_sortino ({oos_m.sortino:.3f}) < {t.s1_min_oos_sortino:.3f}")
    if oos_m.profit_factor < t.s1_min_oos_pf:
        failed.append(f"oos_pf ({oos_m.profit_factor:.3f}) < {t.s1_min_oos_pf:.3f}")
    if oos_m.max_drawdown > t.s1_max_oos_dd:
        failed.append(f"oos_max_dd ({oos_m.max_drawdown:.3f}) > {t.s1_max_oos_dd:.3f}")

    wf_total = 0
    wf_pos = 0
    if fold_returns is not None:
        wf_total = len(fold_returns)
        if wf_total < t.walk_forward_folds:
            failed.append(f"wf_folds ({wf_total}) < {t.walk_forward_folds}")
        for fold_rets in fold_returns:
            fm = compute_return_metrics(fold_rets)
            if fm.n_trades > 0 and fm.total_return > 0.0:
                wf_pos += 1
        if wf_pos < t.s1_min_wf_positive_folds:
            failed.append(
                f"wf_positive_folds ({wf_pos}) < {t.s1_min_wf_positive_folds}"
            )

    ca_pfs: dict[str, float] = {}
    ca_pos_ratio = 0.0
    if cross_asset_returns is not None:
        if not cross_asset_returns:
            failed.append("cross_asset_returns_empty")
        else:
            pos_count = 0
            for sym, rets in cross_asset_returns.items():
                cm = compute_return_metrics(rets)
                ca_pfs[sym] = cm.profit_factor
                if (
                    cm.n_trades > 0
                    and cm.profit_factor >= t.s1_min_cross_asset_pf
                    and cm.total_return > 0.0
                ):
                    pos_count += 1
            ca_pos_ratio = float(pos_count) / float(len(cross_asset_returns))
            avg_ca_pf = sum(ca_pfs.values()) / float(len(ca_pfs))
            if ca_pos_ratio < t.s1_min_cross_asset_positive_ratio:
                failed.append(
                    f"cross_asset_positive_ratio ({ca_pos_ratio:.2f}) < "
                    f"{t.s1_min_cross_asset_positive_ratio:.2f}"
                )
            if avg_ca_pf < t.s1_min_cross_asset_pf:
                failed.append(
                    f"cross_asset_avg_pf ({avg_ca_pf:.3f}) < {t.s1_min_cross_asset_pf:.3f}"
                )

    return Stage1Report(
        passed=(len(failed) == 0),
        failed_checks=failed,
        oos_trades=oos_m.n_trades,
        oos_sharpe=oos_m.sharpe,
        oos_sortino=oos_m.sortino,
        oos_pf=oos_m.profit_factor,
        oos_max_dd=oos_m.max_drawdown,
        oos_total_return=oos_m.total_return,
        wf_folds_total=wf_total,
        wf_positive_folds=wf_pos,
        cross_asset_pfs=ca_pfs,
        cross_asset_positive_ratio=ca_pos_ratio,
    )


evaluate_stage1 = run_stage1


def run_stage2(
    oos_returns: Sequence[float] | np.ndarray,
    thresholds: ValidationThresholds | ValidationConfig | None = None,
    seed: int = 42,
    initial_capital: float = 100.0,
) -> Stage2Report:
    """Stage 2: Politis-Romano Stationary Block Bootstrap + trade/cost perturbation."""
    t = _coerce_thresholds(thresholds)
    failed: list[str] = []

    bs: BootstrapResult = stationary_block_bootstrap(
        returns=oos_returns,
        n_resamples=t.bootstrap_iterations,
        mean_block_len=t.bootstrap_mean_block_len,
        seed=seed,
        initial_capital=initial_capital,
    )
    pert: PerturbationResult = trade_perturbation_test(
        returns=oos_returns,
        n_iter=t.perturbation_iterations,
        slippage_jitter=t.perturbation_slippage_jitter,
        skip_prob=t.perturbation_skip_prob,
        seed=seed + 1,
        initial_capital=initial_capital,
        min_pf=t.s3_min_stress_pf,
        max_dd_limit=t.s2_max_p95_dd,
    )

    if bs.p05_ret < t.s2_min_p05_return:
        failed.append(f"bootstrap_p05_ret ({bs.p05_ret:.4f}) < {t.s2_min_p05_return:.4f}")
    if bs.p50_ret < t.s2_min_p50_return:
        failed.append(f"bootstrap_p50_ret ({bs.p50_ret:.4f}) < {t.s2_min_p50_return:.4f}")
    if bs.prob_positive < t.s2_min_prob_positive:
        failed.append(
            f"bootstrap_prob_positive ({bs.prob_positive:.3f}) < {t.s2_min_prob_positive:.3f}"
        )
    if bs.p95_dd > t.s2_max_p95_dd:
        failed.append(f"bootstrap_p95_dd ({bs.p95_dd:.3f}) > {t.s2_max_p95_dd:.3f}")
    if pert.pass_rate < t.s2_min_perturbation_pass_rate:
        failed.append(
            f"perturbation_pass_rate ({pert.pass_rate:.3f}) < "
            f"{t.s2_min_perturbation_pass_rate:.3f}"
        )

    return Stage2Report(
        passed=(len(failed) == 0),
        failed_checks=failed,
        bootstrap_p05_ret=bs.p05_ret,
        bootstrap_p50_ret=bs.p50_ret,
        bootstrap_p95_ret=bs.p95_ret,
        bootstrap_prob_positive=bs.prob_positive,
        bootstrap_p95_dd=bs.p95_dd,
        perturbation_pass_rate=pert.pass_rate,
        perturbation_p50_ret=pert.p50_ret,
        perturbation_p95_dd=pert.p95_dd,
    )


evaluate_stage2 = run_stage2


def run_stage3(
    oos_returns: Sequence[float] | np.ndarray,
    stress_returns: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    n_trials: int = 1,
    thresholds: ValidationThresholds | ValidationConfig | None = None,
    *,
    n_trials_effective: int | None = None,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    stress_max_drawdowns: Mapping[str, float] | None = None,
) -> Stage3Report:
    """Stage 3: 2x slippage, elevated fees, +1 latency stress + Deflated Sharpe Ratio."""
    t = _coerce_thresholds(thresholds)
    failed: list[str] = []
    eff_trials = max(1, int(n_trials_effective if n_trials_effective is not None else n_trials))

    stress_pfs: dict[str, float] = {}
    stress_dds: dict[str, float] = {}
    if stress_returns is not None:
        if not stress_returns:
            failed.append("stress_returns_empty")
        for scenario, rets in stress_returns.items():
            exp_dd = (
                stress_max_drawdowns.get(scenario)
                if stress_max_drawdowns is not None
                else None
            )
            sm = compute_return_metrics(rets, explicit_max_dd=exp_dd)
            stress_pfs[scenario] = sm.profit_factor
            stress_dds[scenario] = sm.max_drawdown
            if sm.n_trades == 0:
                failed.append(f"stress_{scenario}_zero_trades")
            if sm.profit_factor < t.s3_min_stress_pf:
                failed.append(
                    f"stress_{scenario}_pf ({sm.profit_factor:.3f}) < {t.s3_min_stress_pf:.3f}"
                )
            if sm.max_drawdown > t.s3_max_stress_dd:
                failed.append(
                    f"stress_{scenario}_dd ({sm.max_drawdown:.3f}) > {t.s3_max_stress_dd:.3f}"
                )

    dsr = deflated_sharpe_ratio(
        returns=oos_returns,
        n_trials=eff_trials,
        trial_sharpes=trial_sharpes,
    )
    if dsr < t.s3_min_dsr:
        failed.append(f"dsr ({dsr:.4f}) < {t.s3_min_dsr:.4f}")

    return Stage3Report(
        passed=(len(failed) == 0),
        failed_checks=failed,
        dsr=dsr,
        n_trials=eff_trials,
        stress_pfs=stress_pfs,
        stress_max_dds=stress_dds,
    )


evaluate_stage3 = run_stage3


def _candles_to_step_views(
    candles: Sequence[Candle1m],
    symbol: str,
    funding_interval_ms: int = 28_800_000,
    source_mode: str = "historical",
) -> list[MarketStepView]:
    aligner = TimeframeAligner()
    views: list[MarketStepView] = []
    src: Any = "synthetic" if source_mode == "synthetic" else "historical"
    for idx, candle in enumerate(candles):
        last_5m, partial_5m = aligner.push(candle)
        views.append(
            MarketStepView(
                step_idx=idx,
                symbol=symbol,
                candle_1m=candle,
                last_closed_5m=last_5m,
                partial_5m=partial_5m,
                is_funding_step=(candle.ts_ms % funding_interval_ms == 0),
                source_mode=src,
                regime_tag=None,
            )
        )
    return views


def build_offline_step_views(
    symbol: str,
    total_bars: int,
    config: ArenaConfig,
    seed: int = 42,
    offline: bool = True,
) -> list[MarketStepView]:
    """Load offline fixture (or cache) and extend causally via SyntheticMarketGenerator."""
    constraints = resolve_pair_constraints(symbol, config.sim)
    try:
        if offline:
            df = load_offline_fixture(symbol, fmt=config.data.cache_format)
        else:
            loader = CCXTHistoricalLoader(
                exchange_id=config.data.exchange_id,
                cache_dir=config.data.cache_dir,
                cache_format=config.data.cache_format,
                offline_fallback=True,
            )
            df = loader.load_or_fetch(symbol=symbol, timeframe="1m")
    except Exception:
        df = load_offline_fixture(symbol, fmt="parquet")

    base_candles = df_to_candles(df)
    if len(base_candles) >= total_bars:
        return _candles_to_step_views(
            base_candles[:total_bars],
            symbol=symbol,
            funding_interval_ms=constraints.funding_interval_ms,
            source_mode="historical",
        )

    aligner = TimeframeAligner()
    views: list[MarketStepView] = []
    for idx, candle in enumerate(base_candles):
        last_5m, partial_5m = aligner.push(candle)
        views.append(
            MarketStepView(
                step_idx=idx,
                symbol=symbol,
                candle_1m=candle,
                last_closed_5m=last_5m,
                partial_5m=partial_5m,
                is_funding_step=(candle.ts_ms % constraints.funding_interval_ms == 0),
                source_mode="historical",
                regime_tag=None,
            )
        )

    last_c = base_candles[-1] if base_candles else None
    start_ts = (last_c.ts_ms + 60_000) if last_c is not None else 1_736_917_200_000
    syn_params = config.data.synthetic
    if last_c is not None:
        syn_params = syn_params.model_copy(update={"base_price": last_c.close})
    syn_gen = SyntheticMarketGenerator(
        params=syn_params,
        seed=derive_seed(seed, "validation", symbol),
        symbol=symbol,
        start_ts_ms=start_ts,
        funding_interval_ms=constraints.funding_interval_ms,
    )
    while len(views) < total_bars:
        c, reg = syn_gen.next_bar()
        last_5m, partial_5m = aligner.push(c)
        views.append(
            MarketStepView(
                step_idx=len(views),
                symbol=symbol,
                candle_1m=c,
                last_closed_5m=last_5m,
                partial_5m=partial_5m,
                is_funding_step=(c.ts_ms % constraints.funding_interval_ms == 0),
                source_mode="synthetic",
                regime_tag=reg,
            )
        )
    return views


def validate_candidate(
    oos_returns: Sequence[float] | np.ndarray | None = None,
    fold_returns: Sequence[Sequence[float] | np.ndarray] | None = None,
    cross_asset_returns: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    stress_returns: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    n_trials: int = 1,
    thresholds: ValidationThresholds | ValidationConfig | None = None,
    seed: int = 42,
    *,
    n_trials_effective: int | None = None,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    agent: BaseAgent | None = None,
    config: ArenaConfig | None = None,
    step_views_by_symbol: Mapping[str, Sequence[MarketStepView]] | None = None,
    total_bars: int | None = None,
    offline: bool = True,
) -> FinalistValidationReport:
    """Run hermetic 3-stage validation on precomputed returns OR live BaseAgent replay."""
    t = _coerce_thresholds(thresholds)
    eff_trials = max(1, int(n_trials_effective if n_trials_effective is not None else n_trials))

    oos_max_dd: float | None = None
    stress_max_dds: dict[str, float] | None = None
    eff_total_bars = total_bars
    split_failure_msg: str | None = None

    if oos_returns is None:
        if agent is None:
            raise ValueError("Either oos_returns or agent must be provided to validate_candidate")
        cfg = config or ArenaConfig()
        primary_sym = cfg.sim.symbol
        if step_views_by_symbol is None:
            target_bars = max(2400, t.purged_embargo_candles + 1600)
            views_map: dict[str, list[MarketStepView]] = {
                primary_sym: build_offline_step_views(
                    symbol=primary_sym,
                    total_bars=target_bars,
                    config=cfg,
                    seed=seed,
                    offline=offline,
                )
            }
            for ca_sym in t.cross_asset_symbols:
                if ca_sym not in views_map:
                    views_map[ca_sym] = build_offline_step_views(
                        symbol=ca_sym,
                        total_bars=max(960, target_bars // 2),
                        config=cfg,
                        seed=seed,
                        offline=offline,
                    )
        else:
            views_map = {k: list(v) for k, v in step_views_by_symbol.items()}

        primary_views = views_map.get(primary_sym, [])
        eff_total_bars = len(primary_views)
        primary_constraints = resolve_pair_constraints(primary_sym, cfg.sim)

        oos_views: list[MarketStepView] = []
        try:
            # 1. Holdout OOS after purged embargo
            holdout = holdout_oos_split(
                total_bars=len(primary_views),
                oos_fraction=0.30,
                embargo=t.purged_embargo_candles,
            )
            oos_views = primary_views[holdout.test_start : holdout.test_end + 1]
            oos_replay = replay_agent_on_steps(
                agent=agent,
                step_views=oos_views,
                constraints=primary_constraints,
                sim_config=cfg.sim,
                features_config=cfg.features,
                latency_candles=cfg.sim.latency_candles,
            )
            oos_returns = oos_replay.trade_returns
            oos_max_dd = oos_replay.max_drawdown
        except ValueError as exc:
            split_failure_msg = str(exc)
            oos_returns = []
            oos_max_dd = 0.0

        # 2. Walk-Forward OOS folds
        computed_folds: list[list[float]] = []
        try:
            folds = walk_forward_splits(
                total_bars=len(primary_views),
                n_folds=t.walk_forward_folds,
                embargo=t.purged_embargo_candles,
            )
            for fold in folds:
                f_views = primary_views[fold.test_start : fold.test_end + 1]
                f_rep = replay_agent_on_steps(
                    agent=agent,
                    step_views=f_views,
                    constraints=primary_constraints,
                    sim_config=cfg.sim,
                    features_config=cfg.features,
                    latency_candles=cfg.sim.latency_candles,
                )
                computed_folds.append(f_rep.trade_returns)
        except ValueError as exc:
            if split_failure_msg is None:
                split_failure_msg = str(exc)
        fold_returns = computed_folds

        # 3. Cross-Asset OOS
        computed_ca: dict[str, list[float]] = {}
        for ca_sym in t.cross_asset_symbols:
            ca_views = views_map.get(ca_sym)
            if not ca_views:
                continue
            ca_constraints = resolve_pair_constraints(ca_sym, cfg.sim)
            ca_rep = replay_agent_on_steps(
                agent=agent,
                step_views=ca_views,
                constraints=ca_constraints,
                sim_config=cfg.sim,
                features_config=cfg.features,
                latency_candles=cfg.sim.latency_candles,
            )
            computed_ca[ca_sym] = ca_rep.trade_returns
        cross_asset_returns = computed_ca

        # 4. Stage 3 Stress Suite on OOS window
        if oos_views:
            base_micro = MicrostructureConfig.from_sim_config(
                cfg.sim, atr_period=cfg.features.atr_period
            )
            slip_rep = replay_agent_on_steps(
                agent=agent,
                step_views=oos_views,
                constraints=primary_constraints,
                sim_config=cfg.sim,
                features_config=cfg.features,
                micro_config=replace(base_micro, slippage_multiplier=t.stress_slippage_mult),
                latency_candles=cfg.sim.latency_candles,
            )
            fee_constraints = replace(
                primary_constraints,
                maker_fee=t.stress_maker_fee,
                taker_fee=t.stress_taker_fee,
            )
            fee_micro = replace(
                base_micro,
                maker_fee_override=t.stress_maker_fee,
                taker_fee_override=t.stress_taker_fee,
            )
            fee_rep = replay_agent_on_steps(
                agent=agent,
                step_views=oos_views,
                constraints=fee_constraints,
                sim_config=cfg.sim,
                features_config=cfg.features,
                micro_config=fee_micro,
                latency_candles=cfg.sim.latency_candles,
            )
            lat_rep = replay_agent_on_steps(
                agent=agent,
                step_views=oos_views,
                constraints=primary_constraints,
                sim_config=cfg.sim,
                features_config=cfg.features,
                micro_config=base_micro,
                latency_candles=cfg.sim.latency_candles + t.stress_latency_candles,
            )
            stress_returns = {
                "slippage_2x": slip_rep.trade_returns,
                "fees_2x": fee_rep.trade_returns,
                "latency_plus_1": lat_rep.trade_returns,
            }
            stress_max_dds = {
                "slippage_2x": slip_rep.max_drawdown,
                "fees_2x": fee_rep.max_drawdown,
                "latency_plus_1": lat_rep.max_drawdown,
            }
        else:
            stress_returns = {}
            stress_max_dds = {}
            if split_failure_msg is not None and not cross_asset_returns:
                cross_asset_returns = None

    s1 = run_stage1(
        oos_returns=oos_returns,
        fold_returns=fold_returns,
        cross_asset_returns=cross_asset_returns,
        thresholds=t,
        total_bars=eff_total_bars,
        embargo_candles=t.purged_embargo_candles,
        oos_max_drawdown=oos_max_dd,
    )
    if split_failure_msg is not None:
        s1 = s1.model_copy(
            update={
                "passed": False,
                "failed_checks": [f"insufficient_bars: {split_failure_msg}", *s1.failed_checks],
            }
        )
    s2 = run_stage2(
        oos_returns=oos_returns,
        thresholds=t,
        seed=seed,
    )
    s3 = run_stage3(
        oos_returns=oos_returns,
        stress_returns=stress_returns,
        n_trials=eff_trials,
        thresholds=t,
        trial_sharpes=trial_sharpes,
        stress_max_drawdowns=stress_max_dds,
    )

    all_failed = [
        *[f"stage1:{msg}" for msg in s1.failed_checks],
        *[f"stage2:{msg}" for msg in s2.failed_checks],
        *[f"stage3:{msg}" for msg in s3.failed_checks],
    ]
    return FinalistValidationReport(
        passed=(s1.passed and s2.passed and s3.passed),
        failed_checks=all_failed,
        bot_id=agent.bot_id if agent is not None else None,
        breed=agent.breed.value if agent is not None else None,
        dsr=s3.dsr,
        stage1=s1,
        stage2=s2,
        stage3=s3,
    )


run_validation_pipeline = validate_candidate
evaluate_candidate = validate_candidate


class ValidationPipeline:
    """Stateful coordinator for multi-candidate 3-stage validation (used by CLI & API)."""

    def __init__(
        self,
        config: ArenaConfig | None = None,
        thresholds: ValidationThresholds | None = None,
    ) -> None:
        self.config = config or ArenaConfig()
        self.thresholds = thresholds or ValidationThresholds.from_config(self.config.validation)

    def build_windows(
        self,
        total_bars: int = 2400,
        seed: int | None = None,
        offline: bool = True,
    ) -> dict[str, list[MarketStepView]]:
        eff_seed = self.config.seed if seed is None else int(seed)
        symbols = [self.config.sim.symbol, *self.thresholds.cross_asset_symbols]
        out: dict[str, list[MarketStepView]] = {}
        for idx, sym in enumerate(dict.fromkeys(symbols)):
            bars = total_bars if idx == 0 else max(960, total_bars // 2)
            out[sym] = build_offline_step_views(
                symbol=sym,
                total_bars=bars,
                config=self.config,
                seed=eff_seed,
                offline=offline,
            )
        return out

    def validate_agent(
        self,
        agent: BaseAgent,
        step_views_by_symbol: Mapping[str, Sequence[MarketStepView]] | None = None,
        n_trials: int = 1,
        seed: int | None = None,
        offline: bool = True,
    ) -> FinalistValidationReport:
        eff_seed = self.config.seed if seed is None else int(seed)
        return validate_candidate(
            agent=agent,
            config=self.config,
            thresholds=self.thresholds,
            step_views_by_symbol=step_views_by_symbol,
            n_trials=n_trials,
            seed=eff_seed,
            offline=offline,
        )


__all__ = [
    "FinalistValidationReport",
    "ReplayMetrics",
    "ReturnMetrics",
    "Stage1Report",
    "Stage2Report",
    "Stage3Report",
    "ValidationPipeline",
    "ValidationThresholds",
    "build_offline_step_views",
    "compute_return_metrics",
    "evaluate_candidate",
    "evaluate_stage1",
    "evaluate_stage2",
    "evaluate_stage3",
    "replay_agent_on_steps",
    "run_stage1",
    "run_stage2",
    "run_stage3",
    "run_validation_pipeline",
    "validate_candidate",
]
