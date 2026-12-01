"""Breed 5: Evolvable Rule-Based Specialist (breakout, mean_reversion, momentum_scalp)."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from evotrade.breeds.base import (
    BaseAgentMixin,
    extract_taps_numpy,
    extract_taps_torch,
    normalize_agent_state_numpy,
    normalize_agent_states_torch,
    normalize_market_window_numpy,
    normalize_market_window_torch,
    postprocess_decision_scalar,
    postprocess_decisions_batch,
)
from evotrade.core.config import BreedsConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.core.rng import make_numpy_rng
from evotrade.core.types import (
    AgentDecision,
    BatchedDecisions,
    BreedType,
    PairConstraints,
    TimingGenes,
)
from evotrade.features.schema import F_MKT, F_STATE, FEATURE_INDEX

RULE_ARCHETYPES: tuple[str, ...] = ("breakout", "mean_reversion", "momentum_scalp")
CLAUSE_OPS: tuple[str, ...] = ("gt", "lt", "abs_gt")
_OP_TO_ID: dict[str, int] = {"gt": 0, "lt": 1, "abs_gt": 2}

_ARCHETYPE_FEATURE_POOLS: dict[str, tuple[str, ...]] = {
    "breakout": (
        "swing_high_dist_atr",
        "swing_low_dist_atr",
        "bb_width_20",
        "atr_ratio_short_long",
        "vol_rel_30",
        "closed_5m_ret_1",
        "partial_5m_range_atr",
        "adx_14",
    ),
    "mean_reversion": (
        "bb_pos_20",
        "rsi_14",
        "rsi_6",
        "vwap_z",
        "vwap_dist_atr",
        "stoch_k_14",
        "closed_5m_rsi_14",
        "ema_fast_dist_atr",
    ),
    "momentum_scalp": (
        "ret_1m_1",
        "ret_1m_3",
        "ema_cross_9_21_atr",
        "macd_hist_atr",
        "di_diff_14",
        "obv_delta_rel",
        "partial_5m_ret",
        "roc_atr_10",
    ),
}


def _sample_clause(
    rng: np.random.Generator,
    pool_indices: list[int],
    num_features: int,
    required_window: int,
) -> dict[str, Any]:
    if pool_indices and float(rng.random()) < 0.75:
        fi = int(rng.choice(pool_indices)) % num_features
    else:
        fi = int(rng.integers(0, num_features))
    op = str(rng.choice(CLAUSE_OPS))
    thresh = float(rng.uniform(0.05, 1.5)) if op == "abs_gt" else float(rng.uniform(-1.2, 1.2))
    return {
        "feat_idx": fi,
        "lag": int(rng.integers(0, min(required_window, 8))),
        "op": op,
        "threshold": round(thresh, 6),
        "weight": round(float(rng.uniform(0.2, 1.5)), 6),
    }


def default_rule_genome(
    seed: int,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic initial genome for RuleBasedSpecialist."""
    cfg = config or BreedsConfig()
    f_count = max(1, int(num_features or F_MKT))
    rng = make_numpy_rng(seed, "rule_specialist")
    req_win = int(cfg.default_window)
    num_clauses = int(cfg.rule_num_clauses)

    archetype = RULE_ARCHETYPES[int(seed) % len(RULE_ARCHETYPES)]
    if float(rng.random()) < 0.5:
        archetype = str(rng.choice(RULE_ARCHETYPES))

    pool_names = _ARCHETYPE_FEATURE_POOLS.get(archetype, ())
    pool_indices = [
        FEATURE_INDEX[n] for n in pool_names if n in FEATURE_INDEX and FEATURE_INDEX[n] < f_count
    ]

    long_clauses = [_sample_clause(rng, pool_indices, f_count, req_win) for _ in range(num_clauses)]
    short_clauses = [
        _sample_clause(rng, pool_indices, f_count, req_win) for _ in range(num_clauses)
    ]

    if archetype == "breakout":
        min_hold, max_hold, cooldown = (
            int(rng.integers(2, 6)),
            int(rng.integers(24, 90)),
            int(rng.integers(1, 6)),
        )
        sl_bias, tp_bias, order_bias = -0.3, 0.7, -0.8
    elif archetype == "mean_reversion":
        min_hold, max_hold, cooldown = (
            int(rng.integers(1, 5)),
            int(rng.integers(12, 45)),
            int(rng.integers(0, 5)),
        )
        sl_bias, tp_bias, order_bias = -0.6, -0.1, 0.4
    else:
        min_hold, max_hold, cooldown = 1, int(rng.integers(5, 25)), int(rng.integers(0, 3))
        sl_bias, tp_bias, order_bias = -0.8, -0.3, -0.4

    return {
        "breed": BreedType.RULE_SPECIALIST.value,
        "version": 1,
        "required_window": req_win,
        "num_features": f_count,
        "num_clauses": num_clauses,
        "archetype": archetype,
        "timing": {
            "cooldown_candles": cooldown,
            "min_hold_candles": min_hold,
            "max_hold_candles": max(min_hold, max_hold),
        },
        "long_clauses": long_clauses,
        "short_clauses": short_clauses,
        "long_threshold": round(float(rng.uniform(0.4, 1.5)), 6),
        "short_threshold": round(float(rng.uniform(0.4, 1.5)), 6),
        "risk_genes": {
            "size_bias": round(float(rng.uniform(-0.3, 0.8)), 6),
            "order_logit": round(float(order_bias + rng.normal(0.0, 0.2)), 6),
            "limit_logit": round(float(rng.uniform(-0.8, 0.4)), 6),
            "post_logit": round(float(rng.uniform(-0.8, 0.5)), 6),
            "sl_logit": round(float(sl_bias + rng.normal(0.0, 0.2)), 6),
            "tp_logit": round(float(tp_bias + rng.normal(0.0, 0.2)), 6),
        },
    }


def _eval_clauses_numpy(
    win: np.ndarray,
    feat_idx: np.ndarray,
    lags: np.ndarray,
    op_ids: np.ndarray,
    thresholds: np.ndarray,
    weights: np.ndarray,
) -> float:
    vals = extract_taps_numpy(win, feat_idx, lags)
    cond = np.zeros_like(vals, dtype=np.float32)
    gt_mask = op_ids == 0
    lt_mask = op_ids == 1
    abs_mask = op_ids == 2
    cond[gt_mask] = (vals[gt_mask] > thresholds[gt_mask]).astype(np.float32)
    cond[lt_mask] = (vals[lt_mask] < thresholds[lt_mask]).astype(np.float32)
    cond[abs_mask] = (np.abs(vals[abs_mask]) > thresholds[abs_mask]).astype(np.float32)
    return float(np.sum(cond * weights, dtype=np.float32))


class RuleBasedSpecialist(BaseAgentMixin):
    """Single-instance evolvable Rule-Based Specialist trading agent."""

    def __init__(
        self,
        bot_id: str,
        genome: dict[str, Any],
        config: BreedsConfig | None = None,
    ) -> None:
        cfg = config or BreedsConfig()
        t = genome.get("timing", {})
        min_hold = max(1, int(t.get("min_hold_candles", 1)))
        max_hold = max(min_hold, int(t.get("max_hold_candles", 60)))
        timing = TimingGenes(
            cooldown_candles=max(0, int(t.get("cooldown_candles", 0))),
            min_hold_candles=min_hold,
            max_hold_candles=max_hold,
        )
        req_win = max(16, int(genome.get("required_window", cfg.default_window)))
        self._init_base(
            bot_id=bot_id,
            breed=BreedType.RULE_SPECIALIST,
            timing_genes=timing,
            required_window=req_win,
            config=cfg,
        )
        self._num_features = max(1, int(genome.get("num_features", F_MKT)))
        arch = str(genome.get("archetype", "breakout"))
        self.archetype: str = arch if arch in RULE_ARCHETYPES else "breakout"

        self._long_raw = copy.deepcopy(list(genome["long_clauses"]))
        self._short_raw = copy.deepcopy(list(genome["short_clauses"]))
        if not self._long_raw or not self._short_raw:
            raise ValueError(
                "RuleBasedSpecialist requires non-empty long_clauses and short_clauses"
            )

        self._l_feat, self._l_lag, self._l_op, self._l_th, self._l_w = self._compile_clauses(
            self._long_raw
        )
        self._s_feat, self._s_lag, self._s_op, self._s_th, self._s_w = self._compile_clauses(
            self._short_raw
        )
        self._long_threshold = float(np.float32(genome.get("long_threshold", 0.8)))
        self._short_threshold = float(np.float32(genome.get("short_threshold", 0.8)))

        rg = genome.get("risk_genes", {})
        self._size_bias = float(np.float32(rg.get("size_bias", 0.0)))
        self._order_logit = float(np.float32(rg.get("order_logit", -0.5)))
        self._limit_logit = float(np.float32(rg.get("limit_logit", -0.2)))
        self._post_logit = float(np.float32(rg.get("post_logit", -0.5)))
        self._sl_logit = float(np.float32(rg.get("sl_logit", -0.4)))
        self._tp_logit = float(np.float32(rg.get("tp_logit", 0.2)))

    def _compile_clauses(
        self, clauses: list[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feat = np.array([int(c["feat_idx"]) % self._num_features for c in clauses], dtype=np.int64)
        lag = np.array(
            [max(0, min(self.required_window - 1, int(c["lag"]))) for c in clauses],
            dtype=np.int64,
        )
        op = np.array([_OP_TO_ID.get(str(c["op"]), 0) for c in clauses], dtype=np.int64)
        th = np.array([float(c["threshold"]) for c in clauses], dtype=np.float32)
        w = np.array([float(c["weight"]) for c in clauses], dtype=np.float32)
        return feat, lag, op, th, w

    @classmethod
    def from_genome(
        cls,
        bot_id: str,
        genome: dict[str, Any],
        seed: int = 0,
        config: BreedsConfig | None = None,
    ) -> RuleBasedSpecialist:
        _ = seed
        return cls(bot_id=bot_id, genome=genome, config=config)

    def export_genome(self) -> dict[str, Any]:
        return {
            "breed": self.breed.value,
            "version": 1,
            "required_window": int(self.required_window),
            "num_features": int(self._num_features),
            "num_clauses": int(len(self._long_raw)),
            "archetype": self.archetype,
            "timing": {
                "cooldown_candles": int(self.timing_genes.cooldown_candles),
                "min_hold_candles": int(self.timing_genes.min_hold_candles),
                "max_hold_candles": int(self.timing_genes.max_hold_candles),
            },
            "long_clauses": copy.deepcopy(self._long_raw),
            "short_clauses": copy.deepcopy(self._short_raw),
            "long_threshold": float(self._long_threshold),
            "short_threshold": float(self._short_threshold),
            "risk_genes": {
                "size_bias": float(self._size_bias),
                "order_logit": float(self._order_logit),
                "limit_logit": float(self._limit_logit),
                "post_logit": float(self._post_logit),
                "sl_logit": float(self._sl_logit),
                "tp_logit": float(self._tp_logit),
            },
        }

    def indicator_usage_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for fi in self._l_feat.tolist() + self._s_feat.tolist():
            counts[int(fi)] = counts.get(int(fi), 0) + 1
        return counts

    def decide(
        self,
        market_window: np.ndarray,
        agent_state: np.ndarray,
        constraints: PairConstraints,
    ) -> AgentDecision:
        _ = constraints
        win = normalize_market_window_numpy(market_window)
        state = normalize_agent_state_numpy(agent_state)
        l_score = np.float32(
            _eval_clauses_numpy(win, self._l_feat, self._l_lag, self._l_op, self._l_th, self._l_w)
        )
        s_score = np.float32(
            _eval_clauses_numpy(win, self._s_feat, self._s_lag, self._s_op, self._s_th, self._s_w)
        )
        l_th = np.float32(self._long_threshold)
        s_th = np.float32(self._short_threshold)

        if l_score > s_score and l_score >= l_th:
            raw_dir = 1
            conviction = float(l_score - s_score)
        elif s_score > l_score and s_score >= s_th:
            raw_dir = -1
            conviction = float(s_score - l_score)
        else:
            raw_dir = 0
            conviction = 0.0

        size_logit = float(np.float32(self._size_bias) + np.float32(0.5) * np.float32(conviction))
        return postprocess_decision_scalar(
            raw_dir=raw_dir,
            raw_size_logit=size_logit,
            raw_order_logit=self._order_logit,
            raw_limit_logit=self._limit_logit,
            raw_post_logit=self._post_logit,
            raw_sl_logit=self._sl_logit,
            raw_tp_logit=self._tp_logit,
            agent_state=state,
            timing=self.timing_genes,
            config=self.config,
        )


def _pad_clause_arrays(
    agents: list[RuleBasedSpecialist],
    is_long: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_size = len(agents)
    clauses_per = [
        (ag._l_feat, ag._l_lag, ag._l_op, ag._l_th, ag._l_w)
        if is_long
        else (ag._s_feat, ag._s_lag, ag._s_op, ag._s_th, ag._s_w)
        for ag in agents
    ]
    max_c = max(len(c[0]) for c in clauses_per)
    feat = np.zeros((b_size, max_c), dtype=np.int64)
    lag = np.zeros((b_size, max_c), dtype=np.int64)
    op = np.zeros((b_size, max_c), dtype=np.int64)
    th = np.zeros((b_size, max_c), dtype=np.float32)
    w = np.zeros((b_size, max_c), dtype=np.float32)

    for b, (cf, cl, co, ct, cw) in enumerate(clauses_per):
        n = len(cf)
        feat[b, :n] = cf
        lag[b, :n] = cl
        op[b, :n] = co
        th[b, :n] = ct
        w[b, :n] = cw

    return (
        torch.from_numpy(feat).to(device=device),
        torch.from_numpy(lag).to(device=device),
        torch.from_numpy(op).to(device=device),
        torch.from_numpy(th).to(device=device),
        torch.from_numpy(w).to(device=device),
    )


def _eval_clauses_torch(
    win: torch.Tensor,
    feat: torch.Tensor,
    lag: torch.Tensor,
    op: torch.Tensor,
    th: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    vals = extract_taps_torch(win, feat, lag)
    cond = torch.where(
        op == 0,
        (vals > th).to(dtype=torch.float32),
        torch.where(
            op == 1,
            (vals < th).to(dtype=torch.float32),
            (torch.abs(vals) > th).to(dtype=torch.float32),
        ),
    )
    return torch.sum(cond * w, dim=1)


class RuleSpecialistEvaluator:
    """Batched PyTorch evaluator for RuleBasedSpecialist."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        config: BreedsConfig | None = None,
    ) -> None:
        self.breed: BreedType = BreedType.RULE_SPECIALIST
        self.device: torch.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.config: BreedsConfig = config or BreedsConfig()

    def evaluate_batch(
        self,
        agents: Sequence[BaseAgent],
        market_window: torch.Tensor,
        agent_states: torch.Tensor,
        constraints: PairConstraints,
    ) -> BatchedDecisions:
        _ = constraints
        b_size = len(agents)
        if b_size == 0:
            return postprocess_decisions_batch(
                raw_dir=torch.zeros((0,), dtype=torch.int8, device=self.device),
                raw_size_logit=torch.zeros((0,), dtype=torch.float32, device=self.device),
                raw_order_logit=torch.zeros((0,), dtype=torch.float32, device=self.device),
                raw_limit_logit=torch.zeros((0,), dtype=torch.float32, device=self.device),
                raw_post_logit=torch.zeros((0,), dtype=torch.float32, device=self.device),
                raw_sl_logit=torch.zeros((0,), dtype=torch.float32, device=self.device),
                raw_tp_logit=torch.zeros((0,), dtype=torch.float32, device=self.device),
                agent_states=torch.zeros((0, F_STATE), dtype=torch.float32, device=self.device),
                min_hold_ratios=torch.zeros((0,), dtype=torch.float32, device=self.device),
                config=self.config,
            )

        win = normalize_market_window_torch(market_window, b_size, self.device)
        states = normalize_agent_states_torch(agent_states, b_size, self.device)

        rule_agents: list[RuleBasedSpecialist] = []
        for ag in agents:
            if not isinstance(ag, RuleBasedSpecialist):
                raise TypeError(
                    f"RuleSpecialistEvaluator expected RuleBasedSpecialist, got {type(ag)}"
                )
            rule_agents.append(ag)

        l_tensors = _pad_clause_arrays(rule_agents, is_long=True, device=self.device)
        s_tensors = _pad_clause_arrays(rule_agents, is_long=False, device=self.device)

        l_score = _eval_clauses_torch(win, *l_tensors)
        s_score = _eval_clauses_torch(win, *s_tensors)

        l_th = torch.tensor(
            [ag._long_threshold for ag in rule_agents], dtype=torch.float32, device=self.device
        )
        s_th = torch.tensor(
            [ag._short_threshold for ag in rule_agents], dtype=torch.float32, device=self.device
        )

        is_long = (l_score > s_score) & (l_score >= l_th)
        is_short = (s_score > l_score) & (s_score >= s_th)
        raw_dir = torch.where(
            is_long,
            torch.ones((b_size,), dtype=torch.int8, device=self.device),
            torch.where(
                is_short,
                -torch.ones((b_size,), dtype=torch.int8, device=self.device),
                torch.zeros((b_size,), dtype=torch.int8, device=self.device),
            ),
        )
        conviction = torch.where(
            is_long,
            l_score - s_score,
            torch.where(is_short, s_score - l_score, torch.zeros_like(l_score)),
        )

        size_bias = torch.tensor(
            [ag._size_bias for ag in rule_agents], dtype=torch.float32, device=self.device
        )
        order_logit = torch.tensor(
            [ag._order_logit for ag in rule_agents], dtype=torch.float32, device=self.device
        )
        limit_logit = torch.tensor(
            [ag._limit_logit for ag in rule_agents], dtype=torch.float32, device=self.device
        )
        post_logit = torch.tensor(
            [ag._post_logit for ag in rule_agents], dtype=torch.float32, device=self.device
        )
        sl_logit = torch.tensor(
            [ag._sl_logit for ag in rule_agents], dtype=torch.float32, device=self.device
        )
        tp_logit = torch.tensor(
            [ag._tp_logit for ag in rule_agents], dtype=torch.float32, device=self.device
        )
        min_hold_ratios = torch.tensor(
            [
                np.float32(ag.timing_genes.min_hold_candles)
                / np.float32(max(1, ag.timing_genes.max_hold_candles))
                for ag in rule_agents
            ],
            dtype=torch.float32,
            device=self.device,
        )

        return postprocess_decisions_batch(
            raw_dir=raw_dir,
            raw_size_logit=size_bias + 0.5 * conviction,
            raw_order_logit=order_logit,
            raw_limit_logit=limit_logit,
            raw_post_logit=post_logit,
            raw_sl_logit=sl_logit,
            raw_tp_logit=tp_logit,
            agent_states=states,
            min_hold_ratios=min_hold_ratios,
            config=self.config,
        )
