"""Breed 4: Mixture of Experts with regime gating network switching K specialized experts."""

from __future__ import annotations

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

MOE_GATE_TAPS: int = 8
MOE_EXP_TAPS: int = 16
MOE_GATE_DIM: int = MOE_GATE_TAPS + F_STATE
MOE_EXP_IN_DIM: int = MOE_EXP_TAPS + F_STATE
MOE_EXP_HIDDEN: int = 12
MOE_OUT_DIM: int = 9
_MOE_GATE_MAX_COL_L1: float = 2.5
_MOE_EXP_MAX_COL_L1: float = 5.0

_REGIME_GATE_FEATURES: tuple[str, ...] = (
    "atr_pct",
    "atr_ratio_short_long",
    "adx_14",
    "di_diff_14",
    "bb_width_20",
    "closed_5m_atr_pct",
    "closed_5m_ret_1",
    "vol_z_30",
)


def _softmax_f32(logits: np.ndarray) -> np.ndarray:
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


def default_moe_genome(
    seed: int,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic initial MixtureOfExperts genome."""
    cfg = config or BreedsConfig()
    f_count = max(1, int(num_features or F_MKT))
    rng = make_numpy_rng(seed, "mixture_of_experts")
    req_win = int(cfg.default_window)
    num_experts = int(cfg.moe_num_experts)

    regime_pool = [
        FEATURE_INDEX[n]
        for n in _REGIME_GATE_FEATURES
        if n in FEATURE_INDEX and FEATURE_INDEX[n] < f_count
    ]
    gate_taps: list[dict[str, int]] = []
    for i in range(MOE_GATE_TAPS):
        if regime_pool and i < len(regime_pool):
            fi = regime_pool[i]
        else:
            fi = int(rng.integers(0, f_count))
        gate_taps.append({"feat_idx": int(fi), "lag": int(rng.integers(0, min(req_win, 5)))})

    exp_feat = rng.integers(0, f_count, size=MOE_EXP_TAPS)
    exp_lag = rng.integers(0, req_win, size=MOE_EXP_TAPS)
    exp_taps = [
        {"feat_idx": int(fi), "lag": int(lg)} for fi, lg in zip(exp_feat, exp_lag, strict=True)
    ]

    w_gate = rng.normal(0.0, 0.45, size=(MOE_GATE_DIM, num_experts)).astype(np.float32)
    b_gate = rng.normal(0.0, 0.15, size=(num_experts,)).astype(np.float32)

    w1_exp = rng.normal(0.0, 0.35, size=(num_experts, MOE_EXP_IN_DIM, MOE_EXP_HIDDEN)).astype(
        np.float32
    )
    b1_exp = rng.normal(0.0, 0.1, size=(num_experts, MOE_EXP_HIDDEN)).astype(np.float32)
    w2_exp = rng.normal(0.0, 0.35, size=(num_experts, MOE_EXP_HIDDEN, MOE_OUT_DIM)).astype(
        np.float32
    )
    b2_exp = np.zeros((num_experts, MOE_OUT_DIM), dtype=np.float32)
    b2_exp[:, 1] = np.float32(0.05)
    b2_exp[:, 4] = np.float32(-0.4)

    min_hold = int(rng.integers(1, 8))
    max_hold = int(rng.integers(max(min_hold, 12), 96))
    cooldown = int(rng.integers(0, 8))

    return {
        "breed": BreedType.MIXTURE_OF_EXPERTS.value,
        "version": 1,
        "required_window": req_win,
        "num_features": f_count,
        "num_experts": num_experts,
        "temperature": round(float(rng.uniform(0.5, 1.5)), 6),
        "margin_threshold": round(float(rng.uniform(0.0, 0.25)), 6),
        "timing": {
            "cooldown_candles": cooldown,
            "min_hold_candles": min_hold,
            "max_hold_candles": max_hold,
        },
        "gate_taps": gate_taps,
        "exp_taps": exp_taps,
        "weights": {
            "w_gate": [[round(float(v), 6) for v in row] for row in w_gate.tolist()],
            "b_gate": [round(float(v), 6) for v in b_gate.tolist()],
            "w1_exp": [
                [[round(float(v), 6) for v in col] for col in mat] for mat in w1_exp.tolist()
            ],
            "b1_exp": [[round(float(v), 6) for v in row] for row in b1_exp.tolist()],
            "w2_exp": [
                [[round(float(v), 6) for v in col] for col in mat] for mat in w2_exp.tolist()
            ],
            "b2_exp": [[round(float(v), 6) for v in row] for row in b2_exp.tolist()],
        },
    }


class MixtureOfExperts(BaseAgentMixin):
    """Single-instance Mixture of Experts trading agent."""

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
            breed=BreedType.MIXTURE_OF_EXPERTS,
            timing_genes=timing,
            required_window=req_win,
            config=cfg,
        )
        self._num_features = max(1, int(genome.get("num_features", F_MKT)))
        self._temperature = float(np.float32(max(0.1, float(genome.get("temperature", 1.0)))))
        self._margin_threshold = float(np.float32(genome.get("margin_threshold", 0.05)))

        g_taps = list(genome["gate_taps"])
        e_taps = list(genome["exp_taps"])
        if len(g_taps) != MOE_GATE_TAPS or len(e_taps) != MOE_EXP_TAPS:
            raise ValueError("Invalid tap count in MixtureOfExperts genome")

        self._gate_feat_idx = np.array(
            [int(tp["feat_idx"]) % self._num_features for tp in g_taps], dtype=np.int64
        )
        self._gate_lags = np.array(
            [max(0, min(self.required_window - 1, int(tp["lag"]))) for tp in g_taps],
            dtype=np.int64,
        )
        self._exp_feat_idx = np.array(
            [int(tp["feat_idx"]) % self._num_features for tp in e_taps], dtype=np.int64
        )
        self._exp_lags = np.array(
            [max(0, min(self.required_window - 1, int(tp["lag"]))) for tp in e_taps],
            dtype=np.int64,
        )

        w_dict = genome["weights"]
        self._w_gate = np.asarray(w_dict["w_gate"], dtype=np.float32)
        self._b_gate = np.asarray(w_dict["b_gate"], dtype=np.float32)
        self._w1_exp = np.asarray(w_dict["w1_exp"], dtype=np.float32)
        self._b1_exp = np.asarray(w_dict["b1_exp"], dtype=np.float32)
        self._w2_exp = np.asarray(w_dict["w2_exp"], dtype=np.float32)
        self._b2_exp = np.asarray(w_dict["b2_exp"], dtype=np.float32)
        self.num_experts: int = int(self._b_gate.shape[0])
        self._eff_w_gate = normalize_weight_l1_columns(
            self._w_gate, _MOE_GATE_MAX_COL_L1 * min(1.0, self._temperature)
        )
        self._eff_w1_exp = normalize_weight_l1_columns(self._w1_exp, _MOE_EXP_MAX_COL_L1)
        self._eff_w2_exp = normalize_weight_l1_columns(self._w2_exp, _MOE_EXP_MAX_COL_L1)

    @classmethod
    def from_genome(
        cls,
        bot_id: str,
        genome: dict[str, Any],
        seed: int = 0,
        config: BreedsConfig | None = None,
    ) -> MixtureOfExperts:
        _ = seed
        return cls(bot_id=bot_id, genome=genome, config=config)

    def export_genome(self) -> dict[str, Any]:
        return {
            "breed": self.breed.value,
            "version": 1,
            "required_window": int(self.required_window),
            "num_features": int(self._num_features),
            "num_experts": int(self.num_experts),
            "temperature": float(self._temperature),
            "margin_threshold": float(self._margin_threshold),
            "timing": {
                "cooldown_candles": int(self.timing_genes.cooldown_candles),
                "min_hold_candles": int(self.timing_genes.min_hold_candles),
                "max_hold_candles": int(self.timing_genes.max_hold_candles),
            },
            "gate_taps": [
                {"feat_idx": int(fi), "lag": int(lg)}
                for fi, lg in zip(
                    self._gate_feat_idx.tolist(), self._gate_lags.tolist(), strict=True
                )
            ],
            "exp_taps": [
                {"feat_idx": int(fi), "lag": int(lg)}
                for fi, lg in zip(self._exp_feat_idx.tolist(), self._exp_lags.tolist(), strict=True)
            ],
            "weights": {
                "w_gate": [[float(v) for v in row] for row in self._w_gate.tolist()],
                "b_gate": [float(v) for v in self._b_gate.tolist()],
                "w1_exp": [[[float(v) for v in c] for c in m] for m in self._w1_exp.tolist()],
                "b1_exp": [[float(v) for v in row] for row in self._b1_exp.tolist()],
                "w2_exp": [[[float(v) for v in c] for c in m] for m in self._w2_exp.tolist()],
                "b2_exp": [[float(v) for v in row] for row in self._b2_exp.tolist()],
            },
        }

    def indicator_usage_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for fi in self._gate_feat_idx.tolist() + self._exp_feat_idx.tolist():
            counts[int(fi)] = counts.get(int(fi), 0) + 1
        return counts

    def compute_gate_weights(
        self, market_window: np.ndarray, agent_state: np.ndarray
    ) -> np.ndarray:
        """Compute regime-gating probability weights (K,) over experts."""
        win = normalize_market_window_numpy(market_window)
        state = normalize_agent_state_numpy(agent_state)
        g_taps = extract_taps_numpy(win, self._gate_feat_idx, self._gate_lags)
        x_gate = sanitize_dense_inputs_numpy(
            np.concatenate([g_taps, state], axis=0).astype(np.float32)
        )
        gate_logits = (
            (x_gate @ self._eff_w_gate + self._b_gate) / np.float32(self._temperature)
        ).astype(np.float32)
        return _softmax_f32(gate_logits)

    def decide(
        self,
        market_window: np.ndarray,
        agent_state: np.ndarray,
        constraints: PairConstraints,
    ) -> AgentDecision:
        _ = constraints
        win = normalize_market_window_numpy(market_window)
        state = normalize_agent_state_numpy(agent_state)

        g_taps = extract_taps_numpy(win, self._gate_feat_idx, self._gate_lags)
        x_gate = sanitize_dense_inputs_numpy(
            np.concatenate([g_taps, state], axis=0).astype(np.float32)
        )
        gate_logits = (
            (x_gate @ self._eff_w_gate + self._b_gate) / np.float32(self._temperature)
        ).astype(np.float32)
        gate_probs = _softmax_f32(gate_logits)

        e_taps = extract_taps_numpy(win, self._exp_feat_idx, self._exp_lags)
        x_exp = sanitize_dense_inputs_numpy(
            np.concatenate([e_taps, state], axis=0).astype(np.float32)
        )
        # (K, H) = einsum("d,kdh->kh")
        h = np.tanh(np.einsum("d,kdh->kh", x_exp, self._eff_w1_exp) + self._b1_exp).astype(
            np.float32
        )
        exp_out = (np.einsum("kh,kho->ko", h, self._eff_w2_exp) + self._b2_exp).astype(np.float32)
        logits = np.einsum("k,ko->o", gate_probs, exp_out).astype(np.float32)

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


class MixtureOfExpertsEvaluator:
    """Batched PyTorch evaluator for MixtureOfExperts."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        config: BreedsConfig | None = None,
    ) -> None:
        self.breed: BreedType = BreedType.MIXTURE_OF_EXPERTS
        self.device: torch.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.config: BreedsConfig = config or BreedsConfig()
        self._cache: dict[tuple[str, str], tuple[torch.Tensor, ...]] = {}

    def _compile_agent(self, agent: MixtureOfExperts) -> tuple[torch.Tensor, ...]:
        key = (agent.bot_id, agent.genome_hash)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if len(self._cache) >= 4096:
            self._cache.clear()
        compiled = (
            torch.from_numpy(agent._gate_feat_idx).to(device=self.device, dtype=torch.long),
            torch.from_numpy(agent._gate_lags).to(device=self.device, dtype=torch.long),
            torch.from_numpy(agent._exp_feat_idx).to(device=self.device, dtype=torch.long),
            torch.from_numpy(agent._exp_lags).to(device=self.device, dtype=torch.long),
            torch.from_numpy(agent._eff_w_gate).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(agent._b_gate).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(agent._eff_w1_exp).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(agent._b1_exp).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(agent._eff_w2_exp).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(agent._b2_exp).to(device=self.device, dtype=torch.float32),
            torch.tensor(agent._temperature, device=self.device, dtype=torch.float32),
            torch.tensor(agent._margin_threshold, device=self.device, dtype=torch.float32),
            torch.tensor(
                np.float32(agent.timing_genes.min_hold_candles)
                / np.float32(max(1, agent.timing_genes.max_hold_candles)),
                device=self.device,
                dtype=torch.float32,
            ),
        )
        self._cache[key] = compiled
        return compiled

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

        compiled_list = []
        for ag in agents:
            if not isinstance(ag, MixtureOfExperts):
                raise TypeError(
                    f"MixtureOfExpertsEvaluator expected MixtureOfExperts, got {type(ag)}"
                )
            compiled_list.append(self._compile_agent(ag))

        k_counts = [int(c[5].shape[0]) for c in compiled_list]
        k_max = max(k_counts)
        homogeneous = all(k == k_max for k in k_counts)

        g_feat = torch.stack([c[0] for c in compiled_list], dim=0)
        g_lag = torch.stack([c[1] for c in compiled_list], dim=0)
        e_feat = torch.stack([c[2] for c in compiled_list], dim=0)
        e_lag = torch.stack([c[3] for c in compiled_list], dim=0)
        if homogeneous:
            w_gate = torch.stack([c[4] for c in compiled_list], dim=0)
            b_gate = torch.stack([c[5] for c in compiled_list], dim=0)
            w1_exp = torch.stack([c[6] for c in compiled_list], dim=0)
            b1_exp = torch.stack([c[7] for c in compiled_list], dim=0)
            w2_exp = torch.stack([c[8] for c in compiled_list], dim=0)
            b2_exp = torch.stack([c[9] for c in compiled_list], dim=0)
            valid_mask: torch.Tensor | None = None
        else:
            w_gate = torch.zeros(
                (b_size, MOE_GATE_DIM, k_max), device=self.device, dtype=torch.float32
            )
            b_gate = torch.zeros((b_size, k_max), device=self.device, dtype=torch.float32)
            w1_exp = torch.zeros(
                (b_size, k_max, MOE_EXP_IN_DIM, MOE_EXP_HIDDEN),
                device=self.device,
                dtype=torch.float32,
            )
            b1_exp = torch.zeros(
                (b_size, k_max, MOE_EXP_HIDDEN), device=self.device, dtype=torch.float32
            )
            w2_exp = torch.zeros(
                (b_size, k_max, MOE_EXP_HIDDEN, MOE_OUT_DIM),
                device=self.device,
                dtype=torch.float32,
            )
            b2_exp = torch.zeros(
                (b_size, k_max, MOE_OUT_DIM), device=self.device, dtype=torch.float32
            )
            valid_mask = torch.zeros((b_size, k_max), device=self.device, dtype=torch.bool)
            for idx, c in enumerate(compiled_list):
                k = k_counts[idx]
                w_gate[idx, :, :k] = c[4]
                b_gate[idx, :k] = c[5]
                w1_exp[idx, :k] = c[6]
                b1_exp[idx, :k] = c[7]
                w2_exp[idx, :k] = c[8]
                b2_exp[idx, :k] = c[9]
                valid_mask[idx, :k] = True

        temp_b = torch.stack([c[10] for c in compiled_list], dim=0).unsqueeze(1)
        margin_b = torch.stack([c[11] for c in compiled_list], dim=0)
        min_hold_b = torch.stack([c[12] for c in compiled_list], dim=0)

        g_taps = extract_taps_torch(win, g_feat, g_lag)
        x_gate = sanitize_dense_inputs_torch(torch.cat([g_taps, states], dim=1))
        gate_logits = (torch.bmm(x_gate.unsqueeze(1), w_gate).squeeze(1) + b_gate) / temp_b
        gate_logits = torch.where(
            torch.isfinite(gate_logits),
            torch.clamp(gate_logits, -1e4, 1e4),
            torch.zeros_like(gate_logits),
        )
        if valid_mask is not None:
            gate_logits = gate_logits.masked_fill(~valid_mask, -1e9)
        gate_logits = gate_logits - torch.max(gate_logits, dim=1, keepdim=True).values
        gate_exps = torch.exp(torch.clamp(gate_logits, -20.0, 20.0))
        if valid_mask is not None:
            gate_exps = gate_exps * valid_mask.to(dtype=gate_exps.dtype)
        gate_probs = gate_exps / torch.sum(gate_exps, dim=1, keepdim=True).clamp(min=1e-12)

        e_taps = extract_taps_torch(win, e_feat, e_lag)
        x_exp = sanitize_dense_inputs_torch(torch.cat([e_taps, states], dim=1))
        h = torch.tanh(torch.einsum("bd,bkdh->bkh", x_exp, w1_exp) + b1_exp)
        exp_out = torch.einsum("bkh,bkho->bko", h, w2_exp) + b2_exp
        logits = torch.einsum("bk,bko->bo", gate_probs, exp_out)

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
            min_hold_ratios=min_hold_b,
            config=self.config,
        )
