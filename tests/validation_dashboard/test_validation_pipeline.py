"""Unit and integration tests for M4A 3-stage validation pipeline."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

from evotrade.breeds.registry import create_agent
from evotrade.core.config import ArenaConfig
from evotrade.core.types import AgentDecision, BreedType, OrderType, PositionSide, TimingGenes
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.microstructure import MicrostructureConfig
from evotrade.validation.bootstrap import (
    stationary_block_bootstrap,
    trade_perturbation_test,
)
from evotrade.validation.dsr import compute_dsr, deflated_sharpe_ratio
from evotrade.validation.pipeline import (
    ValidationPipeline,
    ValidationThresholds,
    build_offline_step_views,
    replay_agent_on_steps,
    run_stage1,
    run_stage2,
    run_stage3,
    validate_candidate,
)
from evotrade.validation.splits import (
    WalkForwardFold,
    holdout_oos_split,
    purged_walk_forward_splits,
    walk_forward_splits,
)


def test_walk_forward_and_holdout_splits_enforce_purged_embargo() -> None:
    folds = walk_forward_splits(total_bars=2400, n_folds=4, embargo=120)
    assert len(folds) == 4
    assert purged_walk_forward_splits(n_bars=2400, n_folds=4, embargo_candles=120) == folds

    prev_test_end = -1
    for idx, fold in enumerate(folds):
        assert fold.fold_idx == idx
        assert fold.test_start - fold.train_end >= 120
        assert fold[0][-1] == fold.train_end
        assert fold[1][0] == fold.test_start
        assert fold.test_start - (fold.train_end + 1) >= 120
        assert fold.test_start > prev_test_end
        prev_test_end = fold.test_end

    holdout = holdout_oos_split(total_bars=2400, oos_fraction=0.25, embargo=120)
    assert holdout.test_start - holdout.train_end >= 120
    assert holdout.test_size >= 600

    with pytest.raises(ValueError, match="embargo"):
        WalkForwardFold(
            fold_idx=0,
            train_start=0,
            train_end=100,
            test_start=150,
            test_end=300,
            embargo_candles=120,
        )

    with pytest.raises(ValueError, match="Insufficient total_bars"):
        walk_forward_splits(total_bars=200, n_folds=4, embargo=120)


def test_stationary_block_bootstrap_determinism_and_quantiles() -> None:
    strong = [0.006, 0.004, -0.001, 0.005, 0.003] * 40
    res_a = stationary_block_bootstrap(strong, n_resamples=1000, mean_block_len=30, seed=42)
    res_b = stationary_block_bootstrap(strong, n_resamples=1000, mean_block_len=30, seed=42)
    res_c = stationary_block_bootstrap(strong, n_resamples=1000, mean_block_len=30, seed=99)

    assert res_a == res_b
    assert res_a != res_c
    assert res_a["p50_ret"] == res_a.p50_ret
    assert "prob_positive" in res_a
    assert res_a.p50_ret >= 0.05
    assert res_a.prob_positive >= 0.80
    assert 0.0 <= res_a.p95_dd <= 0.35

    weak = [-0.006, -0.004, 0.001, -0.005] * 40
    res_weak = stationary_block_bootstrap(weak, n_resamples=400, mean_block_len=20, seed=42)
    assert res_weak.p50_ret < 0.0
    assert res_weak.prob_positive < 0.20

    empty = stationary_block_bootstrap([], n_resamples=50, mean_block_len=10, seed=42)
    assert empty.prob_positive == 0.0


def test_trade_perturbation_test_filters_fragile_returns() -> None:
    strong = [0.009, 0.007, -0.002, 0.008, 0.006] * 24
    fragile = [-0.004, 0.002, -0.005, 0.003] * 25

    p_strong = trade_perturbation_test(
        strong, n_iter=200, slippage_jitter=0.30, skip_prob=0.05, seed=7
    )
    p_fragile = trade_perturbation_test(
        fragile, n_iter=200, slippage_jitter=0.30, skip_prob=0.05, seed=7
    )
    assert p_strong.pass_rate >= 0.80
    assert p_fragile.pass_rate < 0.50


def test_deflated_sharpe_ratio_math_and_edge_cases() -> None:
    good = [0.008, 0.005, -0.002, 0.006] * 30
    marginal = [0.004, -0.0028, 0.0042, -0.0027] * 30

    assert compute_dsr is deflated_sharpe_ratio
    dsr_5 = deflated_sharpe_ratio(good, n_trials=5)
    dsr_10k = deflated_sharpe_ratio(good, n_trials=10_000)
    assert 0.0 <= dsr_10k <= dsr_5 <= 1.0
    assert dsr_5 >= 0.95

    dsr_marginal = deflated_sharpe_ratio(marginal, n_trials=10_000)
    assert dsr_marginal < 0.95

    # Zero variance and ultra-short series must stay finite in [0, 1]
    for degenerate in ([0.0] * 30, [0.01], []):
        val = deflated_sharpe_ratio(degenerate, n_trials=20)
        assert math.isfinite(val) and 0.0 <= val <= 1.0

    # Explicit cross-sectional trial Sharpe variance
    dsr_explicit = deflated_sharpe_ratio(good, n_trials=50, trial_sharpes=[0.1, 0.3, 0.2, 0.4])
    assert 0.0 <= dsr_explicit <= 1.0


def test_validation_thresholds_sync_and_stage_gating() -> None:
    cfg = ArenaConfig()
    thresh = ValidationThresholds.from_config(cfg.validation)
    assert thresh.embargo_candles == 120
    assert thresh.purged_embargo_candles == 120

    t_override = ValidationThresholds(purged_embargo_candles=150)
    assert t_override.embargo_candles == 150

    good = [0.009, 0.007, -0.002, 0.008, 0.006] * 24
    few = [0.02, 0.01, 0.03] * 8  # < 30 trades
    bad = [-0.01, 0.003, -0.012, 0.002] * 20

    s1_ok = run_stage1(
        oos_returns=good,
        fold_returns=[good[:30]] * 4,
        cross_asset_returns={"ETH/USDT": good[:40], "SOL/USDT": good[:40]},
        thresholds=thresh,
        total_bars=2400,
    )
    assert s1_ok.passed is True

    s1_few = run_stage1(
        oos_returns=few,
        fold_returns=[few[:6]] * 4,
        cross_asset_returns={"ETH/USDT": few, "SOL/USDT": few},
        thresholds=thresh,
    )
    assert s1_few.passed is False
    assert any("oos_trades" in c for c in s1_few.failed_checks)

    s2_bad = run_stage2(bad, thresholds=thresh, seed=42)
    assert s2_bad.passed is False

    s3_bad = run_stage3(
        oos_returns=good,
        stress_returns={"slippage_2x": bad, "fees_2x": good, "latency_plus_1": good},
        n_trials=5,
        thresholds=thresh,
    )
    assert s3_bad.passed is False

    full = validate_candidate(
        oos_returns=good,
        fold_returns=[good[:30]] * 4,
        cross_asset_returns={"ETH/USDT": good[:40], "SOL/USDT": good[:40]},
        stress_returns={"slippage_2x": good, "fees_2x": good, "latency_plus_1": good},
        n_trials=10,
        thresholds=thresh,
        seed=42,
    )
    assert full.passed is True
    dumped = full.model_dump()
    assert dumped["passed"] is True
    assert dumped["dsr"] >= 0.95


def test_causal_replay_stress_and_pipeline_agent_execution() -> None:
    cfg = ArenaConfig()
    views = build_offline_step_views("BTC/USDT", total_bars=400, config=cfg, seed=42, offline=True)
    constraints = resolve_pair_constraints("BTC/USDT", cfg.sim)

    class _AlwaysLongAgent:
        bot_id = "test_always_long"
        breed = BreedType.RULE_SPECIALIST
        timing_genes = TimingGenes(cooldown_candles=0, min_hold_candles=1, max_hold_candles=10)
        required_window = 16

        def decide(self, market_window: Any, agent_state: Any, c: Any) -> AgentDecision:
            _ = (market_window, agent_state, c)
            return AgentDecision(
                direction=PositionSide.LONG,
                size_pct=0.5,
                order_type=OrderType.MARKET,
                sl_atr_mult=3.0,
                tp_atr_mult=4.0,
            )

        def export_genome(self) -> dict[str, Any]:
            return {"breed": self.breed.value}

        @classmethod
        def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int = 42) -> Any:
            _ = (bot_id, genome, seed)
            return cls()

    agent = _AlwaysLongAgent()
    base_micro = MicrostructureConfig.from_sim_config(cfg.sim, atr_period=cfg.features.atr_period)

    m_base = replay_agent_on_steps(agent, views, constraints, cfg.sim, cfg.features, base_micro)
    m_slip = replay_agent_on_steps(
        agent,
        views,
        constraints,
        cfg.sim,
        cfg.features,
        replace(base_micro, slippage_multiplier=2.0),
    )
    m_lat = replay_agent_on_steps(
        agent,
        views,
        constraints,
        cfg.sim,
        cfg.features,
        base_micro,
        latency_candles=1,
    )

    assert len(m_base.equity_curve) == len(views)
    assert m_base.closed_trades > 0
    assert m_slip.total_return < m_base.total_return
    assert m_lat.equity_curve != m_base.equity_curve

    # Full agent replay validation pipeline (with random agent -> structured report)
    real_agent = create_agent(
        BreedType.LINEAR_LOGISTIC, bot_id="lin_val_0", seed=7, config=cfg.breeds
    )
    pipeline = ValidationPipeline(config=cfg)
    windows = pipeline.build_windows(total_bars=1800, seed=7, offline=True)
    report = pipeline.validate_agent(real_agent, step_views_by_symbol=windows, n_trials=5, seed=7)
    assert isinstance(report.passed, bool)
    assert 0.0 <= report.dsr <= 1.0
    assert report.bot_id == "lin_val_0"
    assert report.stage1.wf_folds_total == cfg.validation.walk_forward_folds
