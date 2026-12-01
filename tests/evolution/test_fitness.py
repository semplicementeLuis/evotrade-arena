"""Unit tests for evotrade.evolution.fitness (R3-F5)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from evotrade.breeds.gp_tree import GeneticProgrammingTree
from evotrade.core.config import BreedsConfig, EcologyConfig
from evotrade.evolution.fitness import (
    FitnessBreakdown,
    compute_fitness,
    compute_fitness_breakdown,
    rolling_fitness,
    score_fitness,
)


def test_fitness_aliases_match_compute_fitness() -> None:
    rets = [0.004, 0.003, -0.001, 0.005] * 12
    assert score_fitness(rets, 0.05) == compute_fitness(rets, 0.05)
    assert rolling_fitness(rets, 0.05) == compute_fitness(rets, 0.05)


def test_fitness_anti_gambling_lcb_shrinkage() -> None:
    steady = [0.004, 0.003, 0.005, -0.001] * 15  # 60 trades
    gambler_small = [0.08, -0.15, 0.12, -0.10, 0.15, -0.08] * 2  # 12 trades
    gambler_25 = [0.06, -0.05, 0.08, -0.06, 0.05] * 5  # 25 trades

    s_steady = compute_fitness(steady, max_drawdown=0.04, closed_trades=len(steady))
    s_gambler_small = compute_fitness(
        gambler_small, max_drawdown=0.30, closed_trades=len(gambler_small)
    )
    s_gambler_25 = compute_fitness(gambler_25, max_drawdown=0.45, closed_trades=len(gambler_25))

    assert s_steady > s_gambler_small
    assert s_steady > s_gambler_25


def test_fitness_quadratic_drawdown_penalty_curvature() -> None:
    rets = [0.004, 0.003, 0.005, -0.001] * 15
    s_low = compute_fitness(rets, max_drawdown=0.04, closed_trades=60)
    s_mid = compute_fitness(rets, max_drawdown=0.22, closed_trades=60)
    s_high = compute_fitness(rets, max_drawdown=0.40, closed_trades=60)

    assert s_low > s_mid > s_high
    drop_first = s_low - s_mid
    drop_second = s_mid - s_high
    assert drop_second > drop_first


def test_fitness_components_edge_cases_without_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)

        b_empty = compute_fitness_breakdown([], max_drawdown=0.0, closed_trades=0)
        b_one = compute_fitness_breakdown([0.01], max_drawdown=0.0, closed_trades=1)
        b_zero_var = compute_fitness_breakdown([0.0] * 30, max_drawdown=0.0, closed_trades=30)
        b_all_win = compute_fitness_breakdown([0.01] * 40, max_drawdown=0.0, closed_trades=40)
        b_all_loss = compute_fitness_breakdown([-0.01] * 40, max_drawdown=0.30, closed_trades=40)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []

    for b in (b_empty, b_one, b_zero_var, b_all_win, b_all_loss):
        assert isinstance(b, FitnessBreakdown)
        assert math.isfinite(b.score)
        assert math.isfinite(b.sortino)
        assert math.isfinite(b.calmar)
        assert math.isfinite(b.profit_factor)

    assert b_all_win.score > b_zero_var.score > b_all_loss.score


def test_fitness_nonfinite_inputs_sanitized() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        score = compute_fitness(
            [float("nan"), float("inf"), float("-inf"), 0.01, -0.005],
            max_drawdown=float("nan"),
            bloat_penalty=float("inf"),
        )
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert math.isfinite(score)


def test_fitness_gp_anti_bloat_penalty_integration() -> None:
    cfg = BreedsConfig(gp_max_depth=6, gp_max_nodes=63, gp_anti_bloat_lambda=0.01)
    eco = EcologyConfig()
    compact_genome = {
        "breed": "gp_tree",
        "version": 1,
        "required_window": 32,
        "num_features": 46,
        "timing": {"cooldown_candles": 0, "min_hold_candles": 1, "max_hold_candles": 30},
        "signal_tree": {"op": "feat", "feat_idx": 0, "lag": 0},
        "risk_tree": {"op": "const", "value": 0.1},
        "threshold": 0.2,
    }
    # Deep bloated tree with 15 nodes and depth 5
    deep_node: dict[str, object] = {"op": "feat", "feat_idx": 0, "lag": 0}
    for _ in range(5):
        deep_node = {
            "op": "add",
            "children": [deep_node, {"op": "const", "value": 0.01}],
        }
    bloated_genome = dict(compact_genome)
    bloated_genome["signal_tree"] = deep_node

    ag_compact = GeneticProgrammingTree("gp_compact", compact_genome, config=cfg)
    ag_bloated = GeneticProgrammingTree("gp_bloated", bloated_genome, config=cfg)
    assert ag_bloated.bloat_penalty() > ag_compact.bloat_penalty()

    rets = [0.005, 0.004, -0.001, 0.006] * 12
    f_compact = compute_fitness(
        rets,
        max_drawdown=0.05,
        closed_trades=48,
        bloat_penalty=ag_compact.bloat_penalty(),
        config=eco,
    )
    f_bloated = compute_fitness(
        rets,
        max_drawdown=0.05,
        closed_trades=48,
        bloat_penalty=ag_bloated.bloat_penalty(),
        config=eco,
    )
    assert f_compact > f_bloated


def test_fitness_numpy_arrays_float32_bool_rejection_and_no_overflow_warnings() -> None:
    arr_f32 = np.array([0.02, 0.03, -0.01, 0.02, 0.01] * 8, dtype=np.float32)
    arr_f64 = arr_f32.astype(np.float64)
    score_f32_arr = compute_fitness(arr_f32, max_drawdown=0.05)
    score_f32_list = compute_fitness(list(arr_f32), max_drawdown=0.05)
    score_f64_arr = compute_fitness(arr_f64, max_drawdown=0.05)

    assert math.isfinite(score_f32_arr)
    assert score_f32_arr == pytest.approx(score_f32_list, rel=1e-12, abs=1e-12)
    assert score_f32_arr == pytest.approx(score_f64_arr, rel=1e-6, abs=1e-6)
    assert score_f32_arr > 0.0

    # Boolean inputs (Python bool and np.bool_) must be rejected like empty returns
    empty_score = compute_fitness([], max_drawdown=0.05)
    assert compute_fitness([True, False], max_drawdown=0.05) == empty_score
    assert compute_fitness(np.array([True, False, True]), max_drawdown=0.05) == empty_score
    assert compute_fitness(np.empty(0, dtype=np.float32), max_drawdown=0.05) == empty_score

    # Extreme long positive series must not emit RuntimeWarning from np.prod overflow
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        extreme_score = compute_fitness([0.5] * 2000, max_drawdown=0.0, closed_trades=2000)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert math.isfinite(extreme_score)
    assert extreme_score > 0.0
