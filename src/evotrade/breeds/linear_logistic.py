"""Breed 1: Linear/Logistic Scorer with evolvable scale-free market taps."""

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
from evotrade.features.schema import F_MKT, F_STATE

LINEAR_NUM_TAPS: int = 16
LINEAR_INPUT_DIM: int = LINEAR_NUM_TAPS + F_STATE
LINEAR_OUTPUT_DIM: int = 9
_LINEAR_MAX_COL_L1: float = 6.0


def _parse_timing(raw: dict[str, Any]) -> TimingGenes:
    t = raw.get("timing", {})
    cooldown = max(0, int(t.get("cooldown_candles", 0)))
    min_hold = max(1, int(t.get("min_hold_candles", 1)))
    max_hold = max(min_hold, int(t.get("max_hold_candles", 60)))
    return TimingGenes(
        cooldown_candles=cooldown,
        min_hold_candles=min_hold,
        max_hold_candles=max_hold,
    )


def default_linear_genome(
    seed: int,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic initial genome for LinearLogisticScorer."""
    cfg = config or BreedsConfig()
    f_count = max(1, int(num_features or F_MKT))
    rng = make_numpy_rng(seed, "linear_logistic")
    req_win = int(cfg.default_window)

    feat_idx = rng.integers(0, f_count, size=LINEAR_NUM_TAPS)
    lags = rng.integers(0, req_win, size=LINEAR_NUM_TAPS)
    taps = [{"feat_idx": int(fi), "lag": int(lg)} for fi, lg in zip(feat_idx, lags, strict=True)]

    w = rng.normal(0.0, 0.35, size=(LINEAR_INPUT_DIM, LINEAR_OUTPUT_DIM)).astype(np.float32)
    b = np.zeros(LINEAR_OUTPUT_DIM, dtype=np.float32)
    b[1] = np.float32(0.05)  # slight initial flat prior
    b[3] = np.float32(0.0)
    b[4] = np.float32(-0.4)  # market default bias
    b[7] = np.float32(-0.5)
    b[8] = np.float32(0.0)

    min_hold = int(rng.integers(1, 8))
    max_hold = int(rng.integers(max(min_hold, 12), 96))
    cooldown = int(rng.integers(0, 8))

    return {
        "breed": BreedType.LINEAR_LOGISTIC.value,
        "version": 1,
        "required_window": req_win,
        "num_features": f_count,
        "timing": {
            "cooldown_candles": cooldown,
            "min_hold_candles": min_hold,
            "max_hold_candles": max_hold,
        },
        "taps": taps,
        "weights": [[round(float(val), 6) for val in row] for row in w.tolist()],
        "bias": [round(float(val), 6) for val in b.tolist()],
        "margin_threshold": round(float(rng.uniform(0.0, 0.25)), 6),
    }


class LinearLogisticScorer(BaseAgentMixin):
    """Single-instance Linear/Logistic scoring agent over scale-free taps + state."""

    def __init__(
        self,
        bot_id: str,
        genome: dict[str, Any],
        config: BreedsConfig | None = None,
    ) -> None:
        cfg = config or BreedsConfig()
        timing = _parse_timing(genome)
        req_win = max(16, int(genome.get("required_window", cfg.default_window)))
        self._init_base(
            bot_id=bot_id,
            breed=BreedType.LINEAR_LOGISTIC,
            timing_genes=timing,
            required_window=req_win,
            config=cfg,
        )
        self._num_features = max(1, int(genome.get("num_features", F_MKT)))
        taps = list(genome["taps"])
        if len(taps) != LINEAR_NUM_TAPS:
            raise ValueError(f"Expected {LINEAR_NUM_TAPS} taps, got {len(taps)}")
        self._tap_feat_idx = np.array(
            [int(t["feat_idx"]) % self._num_features for t in taps], dtype=np.int64
        )
        self._tap_lags = np.array(
            [max(0, min(self.required_window - 1, int(t["lag"]))) for t in taps],
            dtype=np.int64,
        )
        self._weights = np.asarray(genome["weights"], dtype=np.float32)
        if self._weights.shape != (LINEAR_INPUT_DIM, LINEAR_OUTPUT_DIM):
            raise ValueError(
                f"Expected weights shape {(LINEAR_INPUT_DIM, LINEAR_OUTPUT_DIM)}, "
                f"got {self._weights.shape}"
            )
        self._bias = np.asarray(genome["bias"], dtype=np.float32)
        if self._bias.shape != (LINEAR_OUTPUT_DIM,):
            raise ValueError(f"Expected bias shape {(LINEAR_OUTPUT_DIM,)}, got {self._bias.shape}")
        self._eff_weights = normalize_weight_l1_columns(self._weights, _LINEAR_MAX_COL_L1)
        self._margin_threshold = float(np.float32(genome.get("margin_threshold", 0.05)))

    @classmethod
    def from_genome(
        cls,
        bot_id: str,
        genome: dict[str, Any],
        seed: int = 0,
        config: BreedsConfig | None = None,
    ) -> LinearLogisticScorer:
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
            "taps": [
                {"feat_idx": int(fi), "lag": int(lg)}
                for fi, lg in zip(self._tap_feat_idx.tolist(), self._tap_lags.tolist(), strict=True)
            ],
            "weights": [[float(v) for v in row] for row in self._weights.tolist()],
            "bias": [float(v) for v in self._bias.tolist()],
            "margin_threshold": float(self._margin_threshold),
        }

    def indicator_usage_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for fi in self._tap_feat_idx.tolist():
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
        taps = extract_taps_numpy(win, self._tap_feat_idx, self._tap_lags)
        x = sanitize_dense_inputs_numpy(np.concatenate([taps, state], axis=0).astype(np.float32))
        logits = (x @ self._eff_weights + self._bias).astype(np.float32)

        dir_logits = np.nan_to_num(
            np.array(
                [
                    logits[0],
                    logits[1] + np.float32(self._margin_threshold),
                    logits[2],
                ],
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


class LinearLogisticEvaluator:
    """Batched PyTorch evaluator for LinearLogisticScorer with exact single-vs-batch parity."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        config: BreedsConfig | None = None,
    ) -> None:
        self.breed: BreedType = BreedType.LINEAR_LOGISTIC
        self.device: torch.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.config: BreedsConfig = config or BreedsConfig()
        self._cache: dict[tuple[str, str], tuple[torch.Tensor, ...]] = {}

    def _compile_agent(self, agent: LinearLogisticScorer) -> tuple[torch.Tensor, ...]:
        key = (agent.bot_id, agent.genome_hash)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if len(self._cache) >= 4096:
            self._cache.clear()
        feat_idx = torch.from_numpy(agent._tap_feat_idx).to(device=self.device, dtype=torch.long)
        lags = torch.from_numpy(agent._tap_lags).to(device=self.device, dtype=torch.long)
        w = torch.from_numpy(agent._eff_weights).to(device=self.device, dtype=torch.float32)
        b = torch.from_numpy(agent._bias).to(device=self.device, dtype=torch.float32)
        margin = torch.tensor(agent._margin_threshold, device=self.device, dtype=torch.float32)
        min_hold_ratio = torch.tensor(
            np.float32(agent.timing_genes.min_hold_candles)
            / np.float32(max(1, agent.timing_genes.max_hold_candles)),
            device=self.device,
            dtype=torch.float32,
        )
        compiled = (feat_idx, lags, w, b, margin, min_hold_ratio)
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
            if not isinstance(ag, LinearLogisticScorer):
                raise TypeError(
                    f"LinearLogisticEvaluator expected LinearLogisticScorer, got {type(ag)}"
                )
            compiled_list.append(self._compile_agent(ag))

        feat_idx_b = torch.stack([c[0] for c in compiled_list], dim=0)
        lags_b = torch.stack([c[1] for c in compiled_list], dim=0)
        w_b = torch.stack([c[2] for c in compiled_list], dim=0)
        b_b = torch.stack([c[3] for c in compiled_list], dim=0)
        margin_b = torch.stack([c[4] for c in compiled_list], dim=0)
        min_hold_b = torch.stack([c[5] for c in compiled_list], dim=0)

        taps = extract_taps_torch(win, feat_idx_b, lags_b)
        x = sanitize_dense_inputs_torch(torch.cat([taps, states], dim=1))
        logits = torch.bmm(x.unsqueeze(1), w_b).squeeze(1) + b_b

        dir_logits = torch.nan_to_num(
            torch.stack(
                [logits[:, 0], logits[:, 1] + margin_b, logits[:, 2]],
                dim=1,
            ),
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
