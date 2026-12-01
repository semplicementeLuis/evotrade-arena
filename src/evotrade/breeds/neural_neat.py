"""Breed 3: NEAT-like DAG Neural Network with batched PyTorch bmm tiers (cpu/mps/cuda)."""

from __future__ import annotations

import copy
import math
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

NEAT_NUM_TAPS: int = 16
NEAT_INPUT_DIM: int = NEAT_NUM_TAPS + F_STATE
NEAT_OUTPUT_DIM: int = 9
NEAT_HIDDEN_TIERS: tuple[int, ...] = (1, 2, 3)
NEAT_ACTIVATIONS: tuple[str, ...] = ("tanh", "relu", "sin", "sigmoid")
_ACT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(NEAT_ACTIVATIONS)}
_TAU_F32: np.float32 = np.float32(2.0 * np.pi)
_NEAT_RELU_BOUND: float = 1.0
_NEAT_MAX_COL_L1: float = 3.0


def _apply_activations_numpy(z: np.ndarray, act_ids: np.ndarray) -> np.ndarray:
    if z.shape[0] == 0:
        return z
    out = np.empty_like(z, dtype=np.float32)
    z_clip = np.clip(z, np.float32(-20.0), np.float32(20.0))
    relu_lim = np.float32(_NEAT_RELU_BOUND)
    for i in range(z.shape[0]):
        aid = int(act_ids[i])
        val = z[i]
        if aid == 0:  # tanh
            out[i] = np.tanh(val)
        elif aid == 1:  # relu (bounded for float32 CPU/MPS parity)
            out[i] = np.clip(val, np.float32(0.0), relu_lim)
        elif aid == 2:  # sin (consistent float32 range reduction modulo 2*pi)
            z_red = np.float32(val - _TAU_F32 * np.round(val / _TAU_F32))
            out[i] = np.sin(z_red)
        else:  # sigmoid
            out[i] = np.float32(1.0) / (np.float32(1.0) + np.exp(-z_clip[i]))
    return out


def default_neat_genome(
    seed: int,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic initial NEAT DAG genome respecting neural_max_hidden."""
    cfg = config or BreedsConfig()
    f_count = max(1, int(num_features or F_MKT))
    rng = make_numpy_rng(seed, "neural_neat")
    req_win = int(cfg.default_window)
    max_hid = max(4, int(cfg.neural_max_hidden))

    feat_idx = rng.integers(0, f_count, size=NEAT_NUM_TAPS)
    lags = rng.integers(0, req_win, size=NEAT_NUM_TAPS)
    taps = [{"feat_idx": int(fi), "lag": int(lg)} for fi, lg in zip(feat_idx, lags, strict=True)]

    # Allocate initial hidden nodes across tiers 1, 2, 3 cleanly within neural_max_hidden
    h_per_tier = max(2, min(8, max_hid // 4))
    nodes: list[dict[str, Any]] = []
    # Tier 0: inputs (id 0..21)
    for nid in range(NEAT_INPUT_DIM):
        nodes.append({"id": nid, "tier": 0, "bias": 0.0, "act": "linear"})

    next_id = NEAT_INPUT_DIM
    tier_ids: dict[int, list[int]] = {0: list(range(NEAT_INPUT_DIM))}
    for tier in NEAT_HIDDEN_TIERS:
        tier_ids[tier] = []
        for _ in range(h_per_tier):
            if next_id - NEAT_INPUT_DIM >= max_hid:
                break
            nodes.append(
                {
                    "id": next_id,
                    "tier": tier,
                    "bias": round(float(rng.normal(0.0, 0.15)), 6),
                    "act": str(rng.choice(NEAT_ACTIVATIONS)),
                }
            )
            tier_ids[tier].append(next_id)
            next_id += 1

    out_start = next_id
    tier_ids[4] = []
    for k in range(NEAT_OUTPUT_DIM):
        bias_init = 0.05 if k == 1 else (-0.4 if k == 4 else 0.0)
        nodes.append(
            {
                "id": out_start + k,
                "tier": 4,
                "bias": round(float(bias_init + rng.normal(0.0, 0.05)), 6),
                "act": "linear",
            }
        )
        tier_ids[4].append(out_start + k)

    # Sparse DAG connections strictly from lower tier -> higher tier
    connections: list[dict[str, Any]] = []
    innov = 1
    for dst_tier in (1, 2, 3, 4):
        src_pool = [nid for st in range(dst_tier) for nid in tier_ids[st]]
        for dst in tier_ids[dst_tier]:
            fan_in = min(len(src_pool), 6 if dst_tier < 4 else 8)
            chosen_srcs = rng.choice(src_pool, size=fan_in, replace=False)
            for src in chosen_srcs:
                connections.append(
                    {
                        "src": int(src),
                        "dst": int(dst),
                        "weight": round(float(rng.normal(0.0, 0.45)), 6),
                        "enabled": True,
                        "innovation": innov,
                    }
                )
                innov += 1

    min_hold = int(rng.integers(1, 8))
    max_hold = int(rng.integers(max(min_hold, 12), 96))
    cooldown = int(rng.integers(0, 8))

    genome: dict[str, Any] = {
        "breed": BreedType.NEURAL_NEAT.value,
        "version": 1,
        "required_window": req_win,
        "num_features": f_count,
        "next_node_id": out_start + NEAT_OUTPUT_DIM,
        "next_innovation": innov,
        "timing": {
            "cooldown_candles": cooldown,
            "min_hold_candles": min_hold,
            "max_hold_candles": max_hold,
        },
        "taps": taps,
        "nodes": nodes,
        "connections": connections,
        "margin_threshold": round(float(rng.uniform(0.0, 0.25)), 6),
    }
    agent = NeuralNEAT(bot_id="init", genome=genome, config=cfg)
    return agent.export_genome()


class NeuralNEAT(BaseAgentMixin):
    """NEAT-like DAG neural agent with batched tiered PyTorch evaluation."""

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
            breed=BreedType.NEURAL_NEAT,
            timing_genes=timing,
            required_window=req_win,
            config=cfg,
        )
        self._num_features = max(1, int(genome.get("num_features", F_MKT)))
        taps = list(genome["taps"])
        if len(taps) != NEAT_NUM_TAPS:
            raise ValueError(f"Expected {NEAT_NUM_TAPS} taps, got {len(taps)}")
        self._tap_feat_idx = np.array(
            [int(tp["feat_idx"]) % self._num_features for tp in taps], dtype=np.int64
        )
        self._tap_lags = np.array(
            [max(0, min(self.required_window - 1, int(tp["lag"]))) for tp in taps],
            dtype=np.int64,
        )
        self._margin_threshold = float(np.float32(genome.get("margin_threshold", 0.05)))

        raw_nodes = copy.deepcopy(list(genome["nodes"]))
        raw_conns = copy.deepcopy(list(genome["connections"]))

        # Partition nodes by tier; cap hidden nodes to neural_max_hidden
        input_nodes = sorted(
            [n for n in raw_nodes if int(n["tier"]) == 0], key=lambda n: int(n["id"])
        )
        out_nodes = sorted(
            [n for n in raw_nodes if int(n["tier"]) == 4], key=lambda n: int(n["id"])
        )
        if len(input_nodes) != NEAT_INPUT_DIM:
            raise ValueError(f"Expected {NEAT_INPUT_DIM} tier-0 nodes, got {len(input_nodes)}")
        if len(out_nodes) != NEAT_OUTPUT_DIM:
            raise ValueError(f"Expected {NEAT_OUTPUT_DIM} tier-4 nodes, got {len(out_nodes)}")

        hidden_nodes = [n for n in raw_nodes if int(n["tier"]) in NEAT_HIDDEN_TIERS]
        if len(hidden_nodes) > cfg.neural_max_hidden:
            hidden_nodes = sorted(hidden_nodes, key=lambda n: (int(n["tier"]), int(n["id"])))[
                : cfg.neural_max_hidden
            ]

        self._nodes: list[dict[str, Any]] = input_nodes + hidden_nodes + out_nodes
        node_tier_map: dict[int, int] = {int(n["id"]): int(n["tier"]) for n in self._nodes}

        # Filter connections strictly enforcing DAG (src_tier < dst_tier)
        valid_conns: list[dict[str, Any]] = []
        for c in raw_conns:
            src, dst = int(c["src"]), int(c["dst"])
            if (
                src in node_tier_map
                and dst in node_tier_map
                and node_tier_map[src] < node_tier_map[dst]
            ):
                w = float(c.get("weight", 0.0))
                if not math.isfinite(w):
                    w = 0.0
                valid_conns.append(
                    {
                        "src": src,
                        "dst": dst,
                        "weight": w,
                        "enabled": bool(c.get("enabled", True)),
                        "innovation": int(c.get("innovation", 0)),
                    }
                )
        self._connections = valid_conns
        self._next_node_id = max(
            int(genome.get("next_node_id", 0)),
            max((int(n["id"]) for n in self._nodes), default=0) + 1,
        )
        self._next_innovation = max(
            int(genome.get("next_innovation", 1)),
            max((int(c["innovation"]) for c in self._connections), default=0) + 1,
        )

        # Compile dense float32 tier matrices
        tier_node_lists: dict[int, list[dict[str, Any]]] = {
            0: input_nodes,
            1: sorted([n for n in hidden_nodes if int(n["tier"]) == 1], key=lambda n: int(n["id"])),
            2: sorted([n for n in hidden_nodes if int(n["tier"]) == 2], key=lambda n: int(n["id"])),
            3: sorted([n for n in hidden_nodes if int(n["tier"]) == 3], key=lambda n: int(n["id"])),
            4: out_nodes,
        }
        self._tier_sizes: dict[int, int] = {t_id: len(lst) for t_id, lst in tier_node_lists.items()}

        # Build cumulative slot offset map for src lookups
        col_offset: dict[int, int] = {}
        running_dim = 0
        for t_id in (0, 1, 2, 3):
            for local_idx, nd in enumerate(tier_node_lists[t_id]):
                col_offset[int(nd["id"])] = running_dim + local_idx
            running_dim += len(tier_node_lists[t_id])

        # Local dst row map within each destination tier
        dst_local: dict[int, tuple[int, int]] = {}
        for t_id in (1, 2, 3, 4):
            for local_idx, nd in enumerate(tier_node_lists[t_id]):
                dst_local[int(nd["id"])] = (t_id, local_idx)

        self._tier_weights: dict[int, np.ndarray] = {}
        self._tier_bias: dict[int, np.ndarray] = {}
        self._tier_act_ids: dict[int, np.ndarray] = {}

        cum_in = len(tier_node_lists[0])
        for t_id in (1, 2, 3, 4):
            h_t = len(tier_node_lists[t_id])
            w_mat = np.zeros((cum_in, h_t), dtype=np.float32)
            b_vec = np.array(
                [float(nd.get("bias", 0.0)) for nd in tier_node_lists[t_id]], dtype=np.float32
            )
            a_ids = np.array(
                [_ACT_TO_ID.get(str(nd.get("act", "tanh")), 0) for nd in tier_node_lists[t_id]],
                dtype=np.int64,
            )
            self._tier_weights[t_id] = w_mat
            self._tier_bias[t_id] = b_vec
            self._tier_act_ids[t_id] = a_ids
            cum_in += h_t

        for c in self._connections:
            if not c["enabled"]:
                continue
            src = int(c["src"])
            dst = int(c["dst"])
            t_id, local_dst = dst_local[dst]
            src_col = col_offset[src]
            self._tier_weights[t_id][src_col, local_dst] += np.float32(c["weight"])

        self._eff_tier_weights: dict[int, np.ndarray] = {
            t_id: normalize_weight_l1_columns(self._tier_weights[t_id], _NEAT_MAX_COL_L1)
            for t_id in (1, 2, 3, 4)
        }

    @classmethod
    def from_genome(
        cls,
        bot_id: str,
        genome: dict[str, Any],
        seed: int = 0,
        config: BreedsConfig | None = None,
    ) -> NeuralNEAT:
        _ = seed
        return cls(bot_id=bot_id, genome=genome, config=config)

    def export_genome(self) -> dict[str, Any]:
        return {
            "breed": self.breed.value,
            "version": 1,
            "required_window": int(self.required_window),
            "num_features": int(self._num_features),
            "next_node_id": int(self._next_node_id),
            "next_innovation": int(self._next_innovation),
            "timing": {
                "cooldown_candles": int(self.timing_genes.cooldown_candles),
                "min_hold_candles": int(self.timing_genes.min_hold_candles),
                "max_hold_candles": int(self.timing_genes.max_hold_candles),
            },
            "taps": [
                {"feat_idx": int(fi), "lag": int(lg)}
                for fi, lg in zip(self._tap_feat_idx.tolist(), self._tap_lags.tolist(), strict=True)
            ],
            "nodes": copy.deepcopy(self._nodes),
            "connections": copy.deepcopy(self._connections),
            "margin_threshold": float(self._margin_threshold),
            "weights": {
                f"tier_{t_id}": [
                    [float(v) for v in row] for row in self._tier_weights[t_id].tolist()
                ]
                for t_id in (1, 2, 3, 4)
            },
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

        for t_id in (1, 2, 3):
            w_t = self._eff_tier_weights[t_id]
            if w_t.shape[1] == 0:
                continue
            z = (x @ w_t + self._tier_bias[t_id]).astype(np.float32)
            h = _apply_activations_numpy(z, self._tier_act_ids[t_id])
            x = np.concatenate([x, h], axis=0).astype(np.float32)

        logits = (x @ self._eff_tier_weights[4] + self._tier_bias[4]).astype(np.float32)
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


def _apply_activations_torch(z: torch.Tensor, act_mask: torch.Tensor) -> torch.Tensor:
    """Apply per-node activation mask (B, H, 4) to z (B, H) in float32."""
    z_clip = torch.clamp(z, -20.0, 20.0)
    tau_f = float(_TAU_F32)
    z_red = z - tau_f * torch.round(z / tau_f)
    cand = torch.stack(
        [
            torch.tanh(z),
            torch.clamp(z, 0.0, _NEAT_RELU_BOUND),
            torch.sin(z_red),
            torch.sigmoid(z_clip),
        ],
        dim=-1,
    )
    return torch.sum(cand * act_mask, dim=-1)


class NeuralNEATEvaluator:
    """Batched PyTorch torch.bmm evaluator for NeuralNEAT across cpu/mps/cuda."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        config: BreedsConfig | None = None,
    ) -> None:
        self.breed: BreedType = BreedType.NEURAL_NEAT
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

        neat_agents: list[NeuralNEAT] = []
        for ag in agents:
            if not isinstance(ag, NeuralNEAT):
                raise TypeError(f"NeuralNEATEvaluator expected NeuralNEAT, got {type(ag)}")
            neat_agents.append(ag)

        feat_idx_b = torch.from_numpy(
            np.stack([ag._tap_feat_idx for ag in neat_agents], axis=0)
        ).to(device=self.device, dtype=torch.long)
        lags_b = torch.from_numpy(np.stack([ag._tap_lags for ag in neat_agents], axis=0)).to(
            device=self.device, dtype=torch.long
        )

        taps = extract_taps_torch(win, feat_idx_b, lags_b)
        x = sanitize_dense_inputs_torch(torch.cat([taps, states], dim=1))

        max_h = {
            t_id: max((ag._tier_sizes[t_id] for ag in neat_agents), default=0) for t_id in (1, 2, 3)
        }

        # Cumulative input offset for each agent inside padded tensor
        # Padded widths: D_in, max_h[1], max_h[2], max_h[3]
        cum_pad_dim = NEAT_INPUT_DIM + max_h[1] + max_h[2] + max_h[3]

        for t_id in (1, 2, 3):
            ht = max_h[t_id]
            if ht == 0:
                continue
            in_dim_pad = NEAT_INPUT_DIM + sum(max_h[prev] for prev in range(1, t_id))
            w_pad = np.zeros((b_size, in_dim_pad, ht), dtype=np.float32)
            b_pad = np.zeros((b_size, ht), dtype=np.float32)
            act_mask = np.zeros((b_size, ht, 4), dtype=np.float32)

            for b, ag in enumerate(neat_agents):
                local_h = ag._tier_sizes[t_id]
                if local_h == 0:
                    continue
                w_local = ag._eff_tier_weights[t_id]
                # Copy slices from each prior tier cleanly to its padded column range
                src_pos = 0
                pad_pos = 0
                for prev_t in range(0, t_id):
                    prev_local = ag._tier_sizes[prev_t]
                    prev_pad = NEAT_INPUT_DIM if prev_t == 0 else max_h[prev_t]
                    if prev_local > 0:
                        w_pad[b, pad_pos : pad_pos + prev_local, :local_h] = w_local[
                            src_pos : src_pos + prev_local, :
                        ]
                    src_pos += prev_local
                    pad_pos += prev_pad
                b_pad[b, :local_h] = ag._tier_bias[t_id]
                for hi, aid in enumerate(ag._tier_act_ids[t_id].tolist()):
                    act_mask[b, hi, int(aid) % 4] = 1.0

            w_t = torch.from_numpy(w_pad).to(device=self.device, dtype=torch.float32)
            b_t = torch.from_numpy(b_pad).to(device=self.device, dtype=torch.float32)
            m_t = torch.from_numpy(act_mask).to(device=self.device, dtype=torch.float32)

            z_t = torch.bmm(x.unsqueeze(1), w_t).squeeze(1) + b_t
            h_t = _apply_activations_torch(z_t, m_t)
            x = torch.cat([x, h_t], dim=1)

        # Output Tier 4
        w4_pad = np.zeros((b_size, cum_pad_dim, NEAT_OUTPUT_DIM), dtype=np.float32)
        b4_pad = np.zeros((b_size, NEAT_OUTPUT_DIM), dtype=np.float32)
        for b, ag in enumerate(neat_agents):
            w_local = ag._eff_tier_weights[4]
            src_pos = 0
            pad_pos = 0
            for prev_t in (0, 1, 2, 3):
                prev_local = ag._tier_sizes[prev_t]
                prev_pad = NEAT_INPUT_DIM if prev_t == 0 else max_h[prev_t]
                if prev_local > 0:
                    w4_pad[b, pad_pos : pad_pos + prev_local, :] = w_local[
                        src_pos : src_pos + prev_local, :
                    ]
                src_pos += prev_local
                pad_pos += prev_pad
            b4_pad[b, :] = ag._tier_bias[4]

        w4_t = torch.from_numpy(w4_pad).to(device=self.device, dtype=torch.float32)
        b4_t = torch.from_numpy(b4_pad).to(device=self.device, dtype=torch.float32)
        logits = torch.bmm(x.unsqueeze(1), w4_t).squeeze(1) + b4_t

        margin_b = torch.tensor(
            [ag._margin_threshold for ag in neat_agents], dtype=torch.float32, device=self.device
        )
        min_hold_ratios = torch.tensor(
            [
                np.float32(ag.timing_genes.min_hold_candles)
                / np.float32(max(1, ag.timing_genes.max_hold_candles))
                for ag in neat_agents
            ],
            dtype=torch.float32,
            device=self.device,
        )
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
            min_hold_ratios=min_hold_ratios,
            config=self.config,
        )
