"""Breed 6: Hybrid Ensemble combining Linear, Symbolic Rule-Clause, and MLP heads."""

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
    normalize_weight_l1_columns,
    postprocess_decision_scalar,
    postprocess_decisions_batch,
    sanitize_dense_inputs_numpy,
    sanitize_dense_inputs_torch,
)
from evotrade.breeds.rule_specialist import (
    _OP_TO_ID,
    CLAUSE_OPS,
    _eval_clauses_numpy,
    _eval_clauses_torch,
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
from evotrade.features.schema import F_MKT, F_STATE

HYBRID_LIN_TAPS: int = 12
HYBRID_MLP_TAPS: int = 12
HYBRID_NUM_CLAUSES: int = 4
HYBRID_LIN_IN: int = HYBRID_LIN_TAPS + F_STATE
HYBRID_MLP_IN: int = HYBRID_MLP_TAPS + F_STATE
HYBRID_MLP_HIDDEN: int = 16
HYBRID_OUT_DIM: int = 9
_HYBRID_MAX_COL_L1: float = 5.0


def _softmax3_f32(logits: np.ndarray) -> np.ndarray:
    clean = np.where(
        np.isfinite(logits),
        np.clip(logits, np.float32(-1e4), np.float32(1e4)),
        np.float32(0.0),
    ).astype(np.float32)
    shifted = clean - np.max(clean)
    exps = np.exp(np.clip(shifted, np.float32(-20.0), np.float32(20.0)))
    denom = np.sum(exps)
    if not np.isfinite(denom) or denom <= np.float32(0.0):
        return np.full_like(clean, np.float32(1.0 / max(1, clean.shape[0])), dtype=np.float32)
    return np.asarray(exps / denom, dtype=np.float32)


def default_hybrid_genome(
    seed: int,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic initial HybridEnsemble genome."""
    cfg = config or BreedsConfig()
    f_count = max(1, int(num_features or F_MKT))
    rng = make_numpy_rng(seed, "hybrid_ensemble")
    req_win = int(cfg.default_window)

    lin_taps = [
        {"feat_idx": int(rng.integers(0, f_count)), "lag": int(rng.integers(0, req_win))}
        for _ in range(HYBRID_LIN_TAPS)
    ]
    mlp_taps = [
        {"feat_idx": int(rng.integers(0, f_count)), "lag": int(rng.integers(0, req_win))}
        for _ in range(HYBRID_MLP_TAPS)
    ]

    long_clauses = [
        {
            "feat_idx": int(rng.integers(0, f_count)),
            "lag": int(rng.integers(0, min(req_win, 10))),
            "op": str(rng.choice(CLAUSE_OPS)),
            "threshold": round(float(rng.uniform(-1.0, 1.0)), 6),
            "weight": round(float(rng.uniform(0.2, 1.4)), 6),
        }
        for _ in range(HYBRID_NUM_CLAUSES)
    ]
    short_clauses = [
        {
            "feat_idx": int(rng.integers(0, f_count)),
            "lag": int(rng.integers(0, min(req_win, 10))),
            "op": str(rng.choice(CLAUSE_OPS)),
            "threshold": round(float(rng.uniform(-1.0, 1.0)), 6),
            "weight": round(float(rng.uniform(0.2, 1.4)), 6),
        }
        for _ in range(HYBRID_NUM_CLAUSES)
    ]

    w_lin = rng.normal(0.0, 0.35, size=(HYBRID_LIN_IN, HYBRID_OUT_DIM)).astype(np.float32)
    b_lin = np.zeros(HYBRID_OUT_DIM, dtype=np.float32)
    b_lin[1] = np.float32(0.05)

    w1_mlp = rng.normal(0.0, 0.35, size=(HYBRID_MLP_IN, HYBRID_MLP_HIDDEN)).astype(np.float32)
    b1_mlp = rng.normal(0.0, 0.1, size=(HYBRID_MLP_HIDDEN,)).astype(np.float32)
    w2_mlp = rng.normal(0.0, 0.35, size=(HYBRID_MLP_HIDDEN, HYBRID_OUT_DIM)).astype(np.float32)
    b2_mlp = np.zeros(HYBRID_OUT_DIM, dtype=np.float32)
    b2_mlp[1] = np.float32(0.05)

    rule_bias = np.zeros(HYBRID_OUT_DIM, dtype=np.float32)
    rule_bias[4] = np.float32(-0.3)

    combiner_logits = rng.normal(0.0, 0.4, size=(3,)).astype(np.float32)

    min_hold = int(rng.integers(1, 8))
    max_hold = int(rng.integers(max(min_hold, 12), 96))
    cooldown = int(rng.integers(0, 8))

    return {
        "breed": BreedType.HYBRID_ENSEMBLE.value,
        "version": 1,
        "required_window": req_win,
        "num_features": f_count,
        "timing": {
            "cooldown_candles": cooldown,
            "min_hold_candles": min_hold,
            "max_hold_candles": max_hold,
        },
        "lin_taps": lin_taps,
        "mlp_taps": mlp_taps,
        "long_clauses": long_clauses,
        "short_clauses": short_clauses,
        "rule_threshold": round(float(rng.uniform(0.3, 1.2)), 6),
        "margin_threshold": round(float(rng.uniform(0.0, 0.25)), 6),
        "weights": {
            "w_lin": [[round(float(v), 6) for v in row] for row in w_lin.tolist()],
            "b_lin": [round(float(v), 6) for v in b_lin.tolist()],
            "w1_mlp": [[round(float(v), 6) for v in row] for row in w1_mlp.tolist()],
            "b1_mlp": [round(float(v), 6) for v in b1_mlp.tolist()],
            "w2_mlp": [[round(float(v), 6) for v in row] for row in w2_mlp.tolist()],
            "b2_mlp": [round(float(v), 6) for v in b2_mlp.tolist()],
            "rule_bias": [round(float(v), 6) for v in rule_bias.tolist()],
            "combiner_logits": [round(float(v), 6) for v in combiner_logits.tolist()],
        },
    }


class HybridEnsemble(BaseAgentMixin):
    """Single-instance Hybrid Ensemble blending Linear, Rule-Clause, and MLP heads."""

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
            breed=BreedType.HYBRID_ENSEMBLE,
            timing_genes=timing,
            required_window=req_win,
            config=cfg,
        )
        self._num_features = max(1, int(genome.get("num_features", F_MKT)))
        self._rule_threshold = float(np.float32(genome.get("rule_threshold", 0.6)))
        self._margin_threshold = float(np.float32(genome.get("margin_threshold", 0.05)))

        lin_taps = list(genome["lin_taps"])
        mlp_taps = list(genome["mlp_taps"])
        self._lin_feat = np.array(
            [int(tp["feat_idx"]) % self._num_features for tp in lin_taps], dtype=np.int64
        )
        self._lin_lag = np.array(
            [max(0, min(self.required_window - 1, int(tp["lag"]))) for tp in lin_taps],
            dtype=np.int64,
        )
        self._mlp_feat = np.array(
            [int(tp["feat_idx"]) % self._num_features for tp in mlp_taps], dtype=np.int64
        )
        self._mlp_lag = np.array(
            [max(0, min(self.required_window - 1, int(tp["lag"]))) for tp in mlp_taps],
            dtype=np.int64,
        )

        self._long_raw = copy.deepcopy(list(genome["long_clauses"]))
        self._short_raw = copy.deepcopy(list(genome["short_clauses"]))
        self._l_feat, self._l_lag, self._l_op, self._l_th, self._l_w = self._compile_clauses(
            self._long_raw
        )
        self._s_feat, self._s_lag, self._s_op, self._s_th, self._s_w = self._compile_clauses(
            self._short_raw
        )

        w_dict = genome["weights"]
        self._w_lin = np.asarray(w_dict["w_lin"], dtype=np.float32)
        self._b_lin = np.asarray(w_dict["b_lin"], dtype=np.float32)
        self._w1_mlp = np.asarray(w_dict["w1_mlp"], dtype=np.float32)
        self._b1_mlp = np.asarray(w_dict["b1_mlp"], dtype=np.float32)
        self._w2_mlp = np.asarray(w_dict["w2_mlp"], dtype=np.float32)
        self._b2_mlp = np.asarray(w_dict["b2_mlp"], dtype=np.float32)
        self._rule_bias = np.asarray(w_dict["rule_bias"], dtype=np.float32)
        self._combiner_logits = np.asarray(w_dict["combiner_logits"], dtype=np.float32)
        self._eff_w_lin = normalize_weight_l1_columns(self._w_lin, _HYBRID_MAX_COL_L1)
        self._eff_w1_mlp = normalize_weight_l1_columns(self._w1_mlp, _HYBRID_MAX_COL_L1)
        self._eff_w2_mlp = normalize_weight_l1_columns(self._w2_mlp, _HYBRID_MAX_COL_L1)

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
    ) -> HybridEnsemble:
        _ = seed
        return cls(bot_id=bot_id, genome=genome, config=config)

    def export_genome(self) -> dict[str, Any]:
        return {
            "breed": self.breed.value,
            "version": 1,
            "required_window": int(self.required_window),
            "num_features": int(self._num_features),
            "timing": {
                "cooldown_candles": int(self.timing_genes.cooldown_candles),
                "min_hold_candles": int(self.timing_genes.min_hold_candles),
                "max_hold_candles": int(self.timing_genes.max_hold_candles),
            },
            "lin_taps": [
                {"feat_idx": int(fi), "lag": int(lg)}
                for fi, lg in zip(self._lin_feat.tolist(), self._lin_lag.tolist(), strict=True)
            ],
            "mlp_taps": [
                {"feat_idx": int(fi), "lag": int(lg)}
                for fi, lg in zip(self._mlp_feat.tolist(), self._mlp_lag.tolist(), strict=True)
            ],
            "long_clauses": copy.deepcopy(self._long_raw),
            "short_clauses": copy.deepcopy(self._short_raw),
            "rule_threshold": float(self._rule_threshold),
            "margin_threshold": float(self._margin_threshold),
            "weights": {
                "w_lin": [[float(v) for v in row] for row in self._w_lin.tolist()],
                "b_lin": [float(v) for v in self._b_lin.tolist()],
                "w1_mlp": [[float(v) for v in row] for row in self._w1_mlp.tolist()],
                "b1_mlp": [float(v) for v in self._b1_mlp.tolist()],
                "w2_mlp": [[float(v) for v in row] for row in self._w2_mlp.tolist()],
                "b2_mlp": [float(v) for v in self._b2_mlp.tolist()],
                "rule_bias": [float(v) for v in self._rule_bias.tolist()],
                "combiner_logits": [float(v) for v in self._combiner_logits.tolist()],
            },
        }

    def indicator_usage_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        all_idx = (
            self._lin_feat.tolist()
            + self._mlp_feat.tolist()
            + self._l_feat.tolist()
            + self._s_feat.tolist()
        )
        for fi in all_idx:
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

        # Head 1: Linear
        x_lin = sanitize_dense_inputs_numpy(
            np.concatenate(
                [extract_taps_numpy(win, self._lin_feat, self._lin_lag), state], axis=0
            ).astype(np.float32)
        )
        out_lin = (x_lin @ self._eff_w_lin + self._b_lin).astype(np.float32)

        # Head 2: Symbolic Rule-Clause
        l_score = np.float32(
            _eval_clauses_numpy(win, self._l_feat, self._l_lag, self._l_op, self._l_th, self._l_w)
        )
        s_score = np.float32(
            _eval_clauses_numpy(win, self._s_feat, self._s_lag, self._s_op, self._s_th, self._s_w)
        )
        out_rule = self._rule_bias.copy()
        out_rule[0] += s_score
        out_rule[1] += np.float32(self._rule_threshold)
        out_rule[2] += l_score
        out_rule[3] += np.float32(0.5) * np.abs(l_score - s_score)

        # Head 3: MLP
        x_mlp = sanitize_dense_inputs_numpy(
            np.concatenate(
                [extract_taps_numpy(win, self._mlp_feat, self._mlp_lag), state], axis=0
            ).astype(np.float32)
        )
        h_mlp = np.tanh(x_mlp @ self._eff_w1_mlp + self._b1_mlp).astype(np.float32)
        out_mlp = (h_mlp @ self._eff_w2_mlp + self._b2_mlp).astype(np.float32)

        w_comb = _softmax3_f32(self._combiner_logits)
        logits = (w_comb[0] * out_lin + w_comb[1] * out_rule + w_comb[2] * out_mlp).astype(
            np.float32
        )

        dir_logits = np.nan_to_num(
            np.array(
                [logits[0], logits[1] + np.float32(self._margin_threshold), logits[2]],
                dtype=np.float32,
            ),
            nan=0.0,
            posinf=1e4,
            neginf=-1e4,
        )
        raw_dir = int(np.argmax(dir_logits)) - 1

        return postprocess_decision_scalar(
            raw_dir=raw_dir,
            raw_size_logit=float(logits[3]),
            raw_order_logit=float(logits[4]),
            raw_limit_logit=float(logits[5]),
            raw_post_logit=float(logits[6]),
            raw_sl_logit=float(logits[7]),
            raw_tp_logit=float(logits[8]),
            agent_state=state,
            timing=self.timing_genes,
            config=self.config,
        )


def _pad_clause_arrays(
    agents: list[HybridEnsemble],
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
    max_c = max((len(c[0]) for c in clauses_per), default=0)
    feat = np.zeros((b_size, max_c), dtype=np.int64)
    lag = np.zeros((b_size, max_c), dtype=np.int64)
    op = np.zeros((b_size, max_c), dtype=np.int64)
    th = np.zeros((b_size, max_c), dtype=np.float32)
    w = np.zeros((b_size, max_c), dtype=np.float32)

    for b, (cf, cl, co, ct, cw) in enumerate(clauses_per):
        n = len(cf)
        if n > 0:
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


class HybridEnsembleEvaluator:
    """Batched PyTorch evaluator for HybridEnsemble."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        config: BreedsConfig | None = None,
    ) -> None:
        self.breed: BreedType = BreedType.HYBRID_ENSEMBLE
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

        h_agents: list[HybridEnsemble] = []
        for ag in agents:
            if not isinstance(ag, HybridEnsemble):
                raise TypeError(f"HybridEnsembleEvaluator expected HybridEnsemble, got {type(ag)}")
            h_agents.append(ag)

        lin_f = torch.from_numpy(np.stack([a._lin_feat for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.long
        )
        lin_l = torch.from_numpy(np.stack([a._lin_lag for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.long
        )
        mlp_f = torch.from_numpy(np.stack([a._mlp_feat for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.long
        )
        mlp_l = torch.from_numpy(np.stack([a._mlp_lag for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.long
        )

        # Head 1: Linear
        w_lin = torch.from_numpy(np.stack([a._eff_w_lin for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        b_lin = torch.from_numpy(np.stack([a._b_lin for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        x_lin = sanitize_dense_inputs_torch(
            torch.cat([extract_taps_torch(win, lin_f, lin_l), states], dim=1)
        )
        out_lin = torch.bmm(x_lin.unsqueeze(1), w_lin).squeeze(1) + b_lin

        # Head 2: Symbolic Rule-Clause
        lf, ll, lo, lt, lw = _pad_clause_arrays(h_agents, is_long=True, device=self.device)
        sf, sl, so, st, sw = _pad_clause_arrays(h_agents, is_long=False, device=self.device)

        l_score = _eval_clauses_torch(win, lf, ll, lo, lt, lw)
        s_score = _eval_clauses_torch(win, sf, sl, so, st, sw)
        rule_th = torch.tensor(
            [a._rule_threshold for a in h_agents], dtype=torch.float32, device=self.device
        )
        out_rule = torch.from_numpy(np.stack([a._rule_bias for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        out_rule[:, 0] = out_rule[:, 0] + s_score
        out_rule[:, 1] = out_rule[:, 1] + rule_th
        out_rule[:, 2] = out_rule[:, 2] + l_score
        out_rule[:, 3] = out_rule[:, 3] + 0.5 * torch.abs(l_score - s_score)

        # Head 3: MLP
        w1_mlp = torch.from_numpy(np.stack([a._eff_w1_mlp for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        b1_mlp = torch.from_numpy(np.stack([a._b1_mlp for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        w2_mlp = torch.from_numpy(np.stack([a._eff_w2_mlp for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        b2_mlp = torch.from_numpy(np.stack([a._b2_mlp for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        x_mlp = sanitize_dense_inputs_torch(
            torch.cat([extract_taps_torch(win, mlp_f, mlp_l), states], dim=1)
        )
        h_mlp = torch.tanh(torch.bmm(x_mlp.unsqueeze(1), w1_mlp).squeeze(1) + b1_mlp)
        out_mlp = torch.bmm(h_mlp.unsqueeze(1), w2_mlp).squeeze(1) + b2_mlp

        comb_logits = torch.from_numpy(np.stack([a._combiner_logits for a in h_agents], axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        comb_logits = torch.where(
            torch.isfinite(comb_logits),
            torch.clamp(comb_logits, -1e4, 1e4),
            torch.zeros_like(comb_logits),
        )
        comb_logits = comb_logits - torch.max(comb_logits, dim=1, keepdim=True).values
        comb_exp = torch.exp(torch.clamp(comb_logits, -20.0, 20.0))
        w_comb = comb_exp / torch.sum(comb_exp, dim=1, keepdim=True)

        logits = w_comb[:, 0:1] * out_lin + w_comb[:, 1:2] * out_rule + w_comb[:, 2:3] * out_mlp

        margin_b = torch.tensor(
            [a._margin_threshold for a in h_agents], dtype=torch.float32, device=self.device
        )
        min_hold_ratios = torch.tensor(
            [
                np.float32(a.timing_genes.min_hold_candles)
                / np.float32(max(1, a.timing_genes.max_hold_candles))
                for a in h_agents
            ],
            dtype=torch.float32,
            device=self.device,
        )
        dir_logits = torch.nan_to_num(
            torch.stack([logits[:, 0], logits[:, 1] + margin_b, logits[:, 2]], dim=1),
            nan=0.0,
            posinf=1e4,
            neginf=-1e4,
        )
        raw_dir = (torch.argmax(dir_logits, dim=1) - 1).to(dtype=torch.int8)

        return postprocess_decisions_batch(
            raw_dir=raw_dir,
            raw_size_logit=logits[:, 3],
            raw_order_logit=logits[:, 4],
            raw_limit_logit=logits[:, 5],
            raw_post_logit=logits[:, 6],
            raw_sl_logit=logits[:, 7],
            raw_tp_logit=logits[:, 8],
            agent_states=states,
            min_hold_ratios=min_hold_ratios,
            config=self.config,
        )
