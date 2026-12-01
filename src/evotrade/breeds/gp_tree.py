"""Breed 2: Genetic Programming Expression Trees with protected ops & anti-bloat."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from evotrade.breeds.base import (
    BaseAgentMixin,
    normalize_agent_state_numpy,
    normalize_agent_states_torch,
    normalize_market_window_numpy,
    normalize_market_window_torch,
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

# Opcode mapping for compiled topological register VM (used identically in NumPy & Torch)
OP_FEAT: int = 0
OP_STATE: int = 1
OP_CONST: int = 2
OP_NEG: int = 3
OP_ABS: int = 4
OP_TANH: int = 5
OP_SIN: int = 6
OP_COS: int = 7
OP_ADD: int = 8
OP_SUB: int = 9
OP_MUL: int = 10
OP_PDIV: int = 11
OP_MAX: int = 12
OP_MIN: int = 13
OP_IF_POS: int = 14
OP_NOOP: int = 15

UNARY_OPS: tuple[str, ...] = ("neg", "abs", "tanh", "sin", "cos")
BINARY_OPS: tuple[str, ...] = ("add", "sub", "mul", "pdiv", "max", "min")
TERNARY_OPS: tuple[str, ...] = ("if_pos",)
LEAF_OPS: tuple[str, ...] = ("feat", "state", "const")

_OP_NAME_TO_ID: dict[str, int] = {
    "feat": OP_FEAT,
    "state": OP_STATE,
    "const": OP_CONST,
    "neg": OP_NEG,
    "abs": OP_ABS,
    "tanh": OP_TANH,
    "sin": OP_SIN,
    "cos": OP_COS,
    "add": OP_ADD,
    "sub": OP_SUB,
    "mul": OP_MUL,
    "pdiv": OP_PDIV,
    "max": OP_MAX,
    "min": OP_MIN,
    "if_pos": OP_IF_POS,
}

_MAX_VAL: float = 10.0
_PDIV_EPS: float = 1e-6
_TAU_F32: np.float32 = np.float32(2.0 * np.pi)


def anti_bloat_penalty(
    depth: int,
    num_nodes: int,
    max_depth: int = 6,
    max_nodes: int = 63,
    lambda_bloat: float = 0.002,
) -> float:
    """Compute non-negative anti-bloat penalty penalizing depth & node count."""
    d = max(0, int(depth))
    n = max(0, int(num_nodes))
    lam = max(0.0, float(lambda_bloat))
    excess_d = max(0, d - max(1, int(max_depth)))
    excess_n = max(0, n - max(1, int(max_nodes)))
    return float(lam * (n + 0.5 * (d * d) + 10.0 * excess_n + 5.0 * (excess_d * excess_d)))


compute_bloat_penalty = anti_bloat_penalty
complexity_penalty = anti_bloat_penalty


def tree_stats(node: dict[str, Any]) -> tuple[int, int]:
    """Return (depth, num_nodes) of a GP expression tree."""
    children = node.get("children")
    if not children:
        return 1, 1
    max_child_d = 0
    total_n = 1
    for ch in children:
        cd, cn = tree_stats(ch)
        if cd > max_child_d:
            max_child_d = cd
        total_n += cn
    return 1 + max_child_d, total_n


def random_leaf(
    rng: np.random.Generator,
    num_features: int,
    required_window: int,
) -> dict[str, Any]:
    """Sample a valid terminal leaf node."""
    choice = float(rng.random())
    if choice < 0.72:
        return {
            "op": "feat",
            "feat_idx": int(rng.integers(0, max(1, num_features))),
            "lag": int(rng.integers(0, max(1, required_window))),
        }
    if choice < 0.86:
        return {
            "op": "state",
            "state_idx": int(rng.integers(0, F_STATE)),
        }
    return {
        "op": "const",
        "value": round(float(rng.uniform(-2.0, 2.0)), 6),
    }


def random_gp_tree(
    rng: np.random.Generator,
    max_depth: int,
    num_features: int,
    required_window: int,
    current_depth: int = 1,
    grow: bool = True,
) -> dict[str, Any]:
    """Generate a random bounded GP AST node."""
    if current_depth >= max_depth or (grow and current_depth >= 2 and float(rng.random()) < 0.40):
        return random_leaf(rng, num_features=num_features, required_window=required_window)

    p = float(rng.random())
    if p < 0.28:
        op = str(rng.choice(UNARY_OPS))
        return {
            "op": op,
            "children": [
                random_gp_tree(
                    rng, max_depth, num_features, required_window, current_depth + 1, grow
                )
            ],
        }
    if p < 0.85:
        op = str(rng.choice(BINARY_OPS))
        return {
            "op": op,
            "children": [
                random_gp_tree(
                    rng, max_depth, num_features, required_window, current_depth + 1, grow
                ),
                random_gp_tree(
                    rng, max_depth, num_features, required_window, current_depth + 1, grow
                ),
            ],
        }
    return {
        "op": "if_pos",
        "children": [
            random_gp_tree(rng, max_depth, num_features, required_window, current_depth + 1, grow),
            random_gp_tree(rng, max_depth, num_features, required_window, current_depth + 1, grow),
            random_gp_tree(rng, max_depth, num_features, required_window, current_depth + 1, grow),
        ],
    }


def enforce_tree_bounds(
    node: dict[str, Any],
    max_depth: int,
    max_nodes: int,
    num_features: int,
    required_window: int,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Return a sanitized deep copy of node guaranteed <= max_depth and <= max_nodes."""

    def _sanitize_depth(cur: dict[str, Any], depth: int) -> dict[str, Any]:
        op = str(cur.get("op", "const"))
        if op in LEAF_OPS or depth >= max_depth:
            if op == "feat":
                return {
                    "op": "feat",
                    "feat_idx": int(cur.get("feat_idx", 0)) % max(1, num_features),
                    "lag": max(0, min(required_window - 1, int(cur.get("lag", 0)))),
                }
            if op == "state":
                return {
                    "op": "state",
                    "state_idx": int(cur.get("state_idx", 0)) % F_STATE,
                }
            if op == "const":
                val = float(cur.get("value", 0.0))
                if not math.isfinite(val):
                    val = 0.0
                return {"op": "const", "value": round(max(-100.0, min(100.0, val)), 6)}
            # Depth limit reached on non-leaf: replace with leaf
            if rng is not None:
                return random_leaf(rng, num_features=num_features, required_window=required_window)
            return {"op": "const", "value": 0.0}

        raw_children = list(cur.get("children", []))
        if op in UNARY_OPS:
            c0 = (
                _sanitize_depth(raw_children[0], depth + 1)
                if raw_children
                else {"op": "const", "value": 0.0}
            )
            return {"op": op, "children": [c0]}
        if op in BINARY_OPS:
            c0 = (
                _sanitize_depth(raw_children[0], depth + 1)
                if len(raw_children) > 0
                else {"op": "const", "value": 0.0}
            )
            c1 = (
                _sanitize_depth(raw_children[1], depth + 1)
                if len(raw_children) > 1
                else {"op": "const", "value": 1.0}
            )
            return {"op": op, "children": [c0, c1]}
        if op in TERNARY_OPS:
            c0 = (
                _sanitize_depth(raw_children[0], depth + 1)
                if len(raw_children) > 0
                else {"op": "const", "value": 0.0}
            )
            c1 = (
                _sanitize_depth(raw_children[1], depth + 1)
                if len(raw_children) > 1
                else {"op": "const", "value": 0.0}
            )
            c2 = (
                _sanitize_depth(raw_children[2], depth + 1)
                if len(raw_children) > 2
                else {"op": "const", "value": 0.0}
            )
            return {"op": "if_pos", "children": [c0, c1, c2]}
        return {"op": "const", "value": 0.0}

    pruned = _sanitize_depth(copy.deepcopy(node), 1)
    _, total = tree_stats(pruned)
    # Trim deepest/largest subtrees until node count fits max_nodes
    while total > max_nodes:
        # Collapse the deepest internal node whose children are all leaves (or shallowest excess)
        collapsed = _collapse_one_deep_internal(pruned)
        if not collapsed:
            pruned = {"op": "const", "value": 0.0}
            break
        _, total = tree_stats(pruned)
    return pruned


def _collapse_one_deep_internal(root: dict[str, Any]) -> bool:
    """Replace one deepest internal node with one of its terminal leaves."""
    best_parent: dict[str, Any] | None = None
    best_idx: int = -1
    best_depth: int = -1

    def _walk(cur: dict[str, Any], parent: dict[str, Any] | None, idx: int, depth: int) -> None:
        nonlocal best_parent, best_idx, best_depth
        children = cur.get("children")
        if not children:
            return
        if parent is not None and depth >= best_depth:
            best_parent = parent
            best_idx = idx
            best_depth = depth
        for ci, ch in enumerate(children):
            _walk(ch, cur, ci, depth + 1)

    _walk(root, None, -1, 1)
    if best_parent is None:
        return False
    target = best_parent["children"][best_idx]
    # Find leftmost leaf inside target
    leaf = target
    while leaf.get("children"):
        leaf = leaf["children"][0]
    best_parent["children"][best_idx] = copy.deepcopy(leaf)
    return True


def collect_tree_feature_counts(node: dict[str, Any], counts: dict[int, int]) -> None:
    """Count feature index references inside a GP AST."""
    if node.get("op") == "feat":
        fi = int(node.get("feat_idx", 0))
        counts[fi] = counts.get(fi, 0) + 1
    for ch in node.get("children", []):
        collect_tree_feature_counts(ch, counts)


def _compile_ast_postorder(node: dict[str, Any]) -> list[tuple[int, int, int, int, float]]:
    """Compile a GP AST into topological register instructions.

    Each instruction tuple: (op_id, a0, a1, a2, const_val).
    For OP_FEAT: a0=feat_idx, a1=lag.
    For OP_STATE: a0=state_idx.
    For OP_CONST: const_val=float.
    For unary/binary/ternary: a0, a1, a2 are register indices < current_pc.
    """
    instrs: list[tuple[int, int, int, int, float]] = []

    def _emit(cur: dict[str, Any]) -> int:
        op = str(cur.get("op", "const"))
        op_id = _OP_NAME_TO_ID.get(op, OP_CONST)
        if op_id == OP_FEAT:
            reg = len(instrs)
            instrs.append((OP_FEAT, int(cur["feat_idx"]), int(cur["lag"]), 0, 0.0))
            return reg
        if op_id == OP_STATE:
            reg = len(instrs)
            instrs.append((OP_STATE, int(cur["state_idx"]), 0, 0, 0.0))
            return reg
        if op_id == OP_CONST:
            reg = len(instrs)
            instrs.append((OP_CONST, 0, 0, 0, float(cur.get("value", 0.0))))
            return reg
        children = cur.get("children", [])
        c_regs = [_emit(ch) for ch in children]
        reg = len(instrs)
        a0 = c_regs[0] if len(c_regs) > 0 else 0
        a1 = c_regs[1] if len(c_regs) > 1 else 0
        a2 = c_regs[2] if len(c_regs) > 2 else 0
        instrs.append((op_id, a0, a1, a2, 0.0))
        return reg

    _emit(node)
    return instrs


def _eval_instrs_numpy(
    instrs: list[tuple[int, int, int, int, float]],
    market_window: np.ndarray,
    agent_state: np.ndarray,
) -> float:
    """Evaluate compiled topological register instructions in strict float32."""
    t_len, f_len = market_window.shape
    regs = np.zeros(len(instrs), dtype=np.float32)
    lim = np.float32(_MAX_VAL)
    eps = np.float32(_PDIV_EPS)

    for pc, (op_id, a0, a1, a2, cval) in enumerate(instrs):
        if op_id == OP_FEAT:
            row = max(0, min(t_len - 1, t_len - 1 - a1))
            col = a0 % f_len
            val = np.float32(market_window[row, col])
        elif op_id == OP_STATE:
            val = np.float32(agent_state[a0 % F_STATE])
        elif op_id == OP_CONST:
            val = np.float32(cval)
        elif op_id == OP_NEG:
            val = -regs[a0]
        elif op_id == OP_ABS:
            val = np.abs(regs[a0])
        elif op_id == OP_TANH:
            val = np.tanh(regs[a0])
        elif op_id == OP_SIN:
            x_red = np.float32(regs[a0] - _TAU_F32 * np.round(regs[a0] / _TAU_F32))
            val = np.sin(x_red)
        elif op_id == OP_COS:
            x_red = np.float32(regs[a0] - _TAU_F32 * np.round(regs[a0] / _TAU_F32))
            val = np.cos(x_red)
        elif op_id == OP_ADD:
            val = regs[a0] + regs[a1]
        elif op_id == OP_SUB:
            val = regs[a0] - regs[a1]
        elif op_id == OP_MUL:
            val = regs[a0] * regs[a1]
        elif op_id == OP_PDIV:
            denom = regs[a1]
            val = regs[a0] / denom if np.abs(denom) > eps else np.float32(0.0)
        elif op_id == OP_MAX:
            val = np.maximum(regs[a0], regs[a1])
        elif op_id == OP_MIN:
            val = np.minimum(regs[a0], regs[a1])
        elif op_id == OP_IF_POS:
            val = regs[a1] if regs[a0] > np.float32(0.0) else regs[a2]
        else:
            val = regs[a0] if pc > 0 else np.float32(0.0)

        val = np.float32(0.0) if not np.isfinite(val) else np.clip(val, -lim, lim)
        regs[pc] = val

    return float(regs[-1])


def default_gp_genome(
    seed: int,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic initial bounded GP genome."""
    cfg = config or BreedsConfig()
    f_count = max(1, int(num_features or F_MKT))
    rng = make_numpy_rng(seed, "gp_tree")
    req_win = int(cfg.default_window)
    max_d = int(cfg.gp_max_depth)
    max_n = int(cfg.gp_max_nodes)

    sig_budget = max(7, (max_n * 3) // 4)
    risk_budget = max(3, max_n - sig_budget)
    sig_raw = random_gp_tree(
        rng, max_depth=min(max_d, 4), num_features=f_count, required_window=req_win, grow=True
    )
    risk_raw = random_gp_tree(
        rng, max_depth=min(max_d, 3), num_features=f_count, required_window=req_win, grow=True
    )
    signal_tree = enforce_tree_bounds(sig_raw, max_d, sig_budget, f_count, req_win, rng)
    risk_tree = enforce_tree_bounds(risk_raw, max_d, risk_budget, f_count, req_win, rng)

    min_hold = int(rng.integers(1, 8))
    max_hold = int(rng.integers(max(min_hold, 12), 96))
    cooldown = int(rng.integers(0, 8))

    return {
        "breed": BreedType.GP_TREE.value,
        "version": 1,
        "required_window": req_win,
        "num_features": f_count,
        "timing": {
            "cooldown_candles": cooldown,
            "min_hold_candles": min_hold,
            "max_hold_candles": max_hold,
        },
        "signal_tree": signal_tree,
        "risk_tree": risk_tree,
        "threshold": round(float(rng.uniform(0.05, 0.50)), 6),
        "risk_genes": {
            "size_bias": round(float(rng.uniform(-0.5, 0.8)), 6),
            "size_gain": round(float(rng.uniform(0.1, 0.8)), 6),
            "order_logit": round(float(rng.uniform(-1.0, 0.8)), 6),
            "limit_logit": round(float(rng.uniform(-1.0, 0.5)), 6),
            "post_logit": round(float(rng.uniform(-1.0, 0.5)), 6),
            "sl_logit": round(float(rng.uniform(-1.0, 0.5)), 6),
            "tp_logit": round(float(rng.uniform(-0.5, 1.0)), 6),
        },
    }


class GeneticProgrammingTree(BaseAgentMixin):
    """Single-instance GP expression tree agent with hard depth/node caps."""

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
            breed=BreedType.GP_TREE,
            timing_genes=timing,
            required_window=req_win,
            config=cfg,
        )
        self._num_features = max(1, int(genome.get("num_features", F_MKT)))
        max_d = int(cfg.gp_max_depth)
        max_n = int(cfg.gp_max_nodes)
        sig_budget = max(5, (max_n * 3) // 4)
        risk_budget = max(1, max_n - sig_budget)

        self._signal_tree = enforce_tree_bounds(
            genome["signal_tree"], max_d, sig_budget, self._num_features, self.required_window
        )
        raw_risk = genome.get("risk_tree", {"op": "const", "value": 0.0})
        self._risk_tree = enforce_tree_bounds(
            raw_risk, max_d, risk_budget, self._num_features, self.required_window
        )

        sig_d, sig_n = tree_stats(self._signal_tree)
        risk_d, risk_n = tree_stats(self._risk_tree)
        self.tree_depth: int = max(sig_d, risk_d)
        self.tree_nodes: int = sig_n + risk_n

        self._threshold = float(np.float32(max(0.0, float(genome.get("threshold", 0.2)))))
        rg = genome.get("risk_genes", {})
        self._size_bias = float(np.float32(rg.get("size_bias", 0.0)))
        self._size_gain = float(np.float32(rg.get("size_gain", 0.4)))
        self._order_logit = float(np.float32(rg.get("order_logit", -0.5)))
        self._limit_logit = float(np.float32(rg.get("limit_logit", -0.2)))
        self._post_logit = float(np.float32(rg.get("post_logit", -0.5)))
        self._sl_logit = float(np.float32(rg.get("sl_logit", -0.4)))
        self._tp_logit = float(np.float32(rg.get("tp_logit", 0.2)))

        self._signal_instrs = _compile_ast_postorder(self._signal_tree)
        self._risk_instrs = _compile_ast_postorder(self._risk_tree)

    @classmethod
    def from_genome(
        cls,
        bot_id: str,
        genome: dict[str, Any],
        seed: int = 0,
        config: BreedsConfig | None = None,
    ) -> GeneticProgrammingTree:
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
            "signal_tree": copy.deepcopy(self._signal_tree),
            "risk_tree": copy.deepcopy(self._risk_tree),
            "threshold": float(self._threshold),
            "risk_genes": {
                "size_bias": float(self._size_bias),
                "size_gain": float(self._size_gain),
                "order_logit": float(self._order_logit),
                "limit_logit": float(self._limit_logit),
                "post_logit": float(self._post_logit),
                "sl_logit": float(self._sl_logit),
                "tp_logit": float(self._tp_logit),
            },
        }

    def bloat_penalty(self, lambda_bloat: float | None = None) -> float:
        lam = self.config.gp_anti_bloat_lambda if lambda_bloat is None else float(lambda_bloat)
        return anti_bloat_penalty(
            depth=self.tree_depth,
            num_nodes=self.tree_nodes,
            max_depth=self.config.gp_max_depth,
            max_nodes=self.config.gp_max_nodes,
            lambda_bloat=lam,
        )

    def indicator_usage_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        collect_tree_feature_counts(self._signal_tree, counts)
        collect_tree_feature_counts(self._risk_tree, counts)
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
        win_vm = sanitize_dense_inputs_numpy(win)
        state_vm = sanitize_dense_inputs_numpy(state)
        sig_val = np.float32(_eval_instrs_numpy(self._signal_instrs, win_vm, state_vm))
        risk_val = np.float32(_eval_instrs_numpy(self._risk_instrs, win_vm, state_vm))
        thresh = np.float32(self._threshold)

        if sig_val > thresh:
            raw_dir = 1
        elif sig_val < -thresh:
            raw_dir = -1
        else:
            raw_dir = 0

        mod = np.tanh(risk_val)
        size_logit = float(
            np.float32(self._size_bias) + np.float32(self._size_gain) * np.abs(np.tanh(sig_val))
        )
        sl_logit = float(np.float32(self._sl_logit) + np.float32(0.35) * mod)
        tp_logit = float(np.float32(self._tp_logit) + np.float32(0.35) * mod)

        return postprocess_decision_scalar(
            raw_dir=raw_dir,
            raw_size_logit=size_logit,
            raw_order_logit=self._order_logit,
            raw_limit_logit=self._limit_logit,
            raw_post_logit=self._post_logit,
            raw_sl_logit=sl_logit,
            raw_tp_logit=tp_logit,
            agent_state=state,
            timing=self.timing_genes,
            config=self.config,
        )


def _pad_instrs(
    instr_lists: list[list[tuple[int, int, int, int, float]]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch of postorder instruction lists into fixed-shape device tensors."""
    b_size = len(instr_lists)
    max_len = max(len(lst) for lst in instr_lists)
    op_arr = np.full((b_size, max_len), OP_NOOP, dtype=np.int64)
    a0_arr = np.zeros((b_size, max_len), dtype=np.int64)
    a1_arr = np.zeros((b_size, max_len), dtype=np.int64)
    a2_arr = np.zeros((b_size, max_len), dtype=np.int64)
    c_arr = np.zeros((b_size, max_len), dtype=np.float32)
    out_idx = np.zeros((b_size,), dtype=np.int64)

    for b, lst in enumerate(instr_lists):
        out_idx[b] = len(lst) - 1
        for pc, (op_id, x0, x1, x2, cval) in enumerate(lst):
            op_arr[b, pc] = op_id
            a0_arr[b, pc] = x0
            a1_arr[b, pc] = x1
            a2_arr[b, pc] = x2
            c_arr[b, pc] = np.float32(cval)

    return (
        torch.from_numpy(op_arr).to(device=device),
        torch.from_numpy(a0_arr).to(device=device),
        torch.from_numpy(a1_arr).to(device=device),
        torch.from_numpy(a2_arr).to(device=device),
        torch.from_numpy(c_arr).to(device=device),
        torch.from_numpy(out_idx).to(device=device),
    )


def _eval_instrs_torch(
    op_t: torch.Tensor,
    a0_t: torch.Tensor,
    a1_t: torch.Tensor,
    a2_t: torch.Tensor,
    c_t: torch.Tensor,
    out_idx_t: torch.Tensor,
    win: torch.Tensor,
    states: torch.Tensor,
) -> torch.Tensor:
    """Evaluate padded register instructions across batch B on target torch device."""
    b_size, max_len = op_t.shape
    _, t_len, f_len = win.shape
    device = win.device
    win_flat = win.reshape(b_size, t_len * f_len)
    regs = torch.zeros((b_size, max_len), dtype=torch.float32, device=device)
    batch_idx = torch.arange(b_size, device=device, dtype=torch.long)

    zero = torch.zeros((b_size,), dtype=torch.float32, device=device)
    tau_f = float(_TAU_F32)

    for pc in range(max_len):
        op_pc = op_t[:, pc]
        a0 = a0_t[:, pc]
        a1 = a1_t[:, pc]
        a2 = a2_t[:, pc]

        # Leaf values
        row = torch.clamp(t_len - 1 - a1, min=0, max=t_len - 1)
        col = torch.remainder(a0, f_len)
        feat_val = win_flat[batch_idx, row * f_len + col]
        state_val = states[batch_idx, torch.remainder(a0, F_STATE)]
        const_val = c_t[:, pc]

        r0 = regs[batch_idx, torch.clamp(a0, min=0, max=max_len - 1)]
        r1 = regs[batch_idx, torch.clamp(a1, min=0, max=max_len - 1)]
        r2 = regs[batch_idx, torch.clamp(a2, min=0, max=max_len - 1)]
        r0_red = r0 - tau_f * torch.round(r0 / tau_f)

        pdiv_val = torch.where(
            torch.abs(r1) > _PDIV_EPS,
            r0 / torch.where(torch.abs(r1) > _PDIV_EPS, r1, torch.ones_like(r1)),
            zero,
        )
        if_val = torch.where(r0 > 0.0, r1, r2)

        val = zero
        val = torch.where(op_pc == OP_FEAT, feat_val, val)
        val = torch.where(op_pc == OP_STATE, state_val, val)
        val = torch.where(op_pc == OP_CONST, const_val, val)
        val = torch.where(op_pc == OP_NEG, -r0, val)
        val = torch.where(op_pc == OP_ABS, torch.abs(r0), val)
        val = torch.where(op_pc == OP_TANH, torch.tanh(r0), val)
        val = torch.where(op_pc == OP_SIN, torch.sin(r0_red), val)
        val = torch.where(op_pc == OP_COS, torch.cos(r0_red), val)
        val = torch.where(op_pc == OP_ADD, r0 + r1, val)
        val = torch.where(op_pc == OP_SUB, r0 - r1, val)
        val = torch.where(op_pc == OP_MUL, r0 * r1, val)
        val = torch.where(op_pc == OP_PDIV, pdiv_val, val)
        val = torch.where(op_pc == OP_MAX, torch.maximum(r0, r1), val)
        val = torch.where(op_pc == OP_MIN, torch.minimum(r0, r1), val)
        val = torch.where(op_pc == OP_IF_POS, if_val, val)

        val = torch.where(torch.isfinite(val), torch.clamp(val, -_MAX_VAL, _MAX_VAL), zero)
        regs[:, pc] = val

    return regs[batch_idx, out_idx_t]


class GPTreeEvaluator:
    """Batched PyTorch register-VM evaluator for GeneticProgrammingTree."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        config: BreedsConfig | None = None,
    ) -> None:
        self.breed: BreedType = BreedType.GP_TREE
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
        win_vm = sanitize_dense_inputs_torch(win)
        states_vm = sanitize_dense_inputs_torch(states)

        gp_agents: list[GeneticProgrammingTree] = []
        for ag in agents:
            if not isinstance(ag, GeneticProgrammingTree):
                raise TypeError(f"GPTreeEvaluator expected GeneticProgrammingTree, got {type(ag)}")
            gp_agents.append(ag)

        sig_tensors = _pad_instrs([ag._signal_instrs for ag in gp_agents], self.device)
        risk_tensors = _pad_instrs([ag._risk_instrs for ag in gp_agents], self.device)

        sig_val = _eval_instrs_torch(*sig_tensors, win=win_vm, states=states_vm)
        risk_val = _eval_instrs_torch(*risk_tensors, win=win_vm, states=states_vm)

        thresh = torch.tensor(
            [ag._threshold for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        size_bias = torch.tensor(
            [ag._size_bias for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        size_gain = torch.tensor(
            [ag._size_gain for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        order_logit = torch.tensor(
            [ag._order_logit for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        limit_logit = torch.tensor(
            [ag._limit_logit for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        post_logit = torch.tensor(
            [ag._post_logit for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        sl_base = torch.tensor(
            [ag._sl_logit for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        tp_base = torch.tensor(
            [ag._tp_logit for ag in gp_agents], dtype=torch.float32, device=self.device
        )
        min_hold_ratios = torch.tensor(
            [
                np.float32(ag.timing_genes.min_hold_candles)
                / np.float32(max(1, ag.timing_genes.max_hold_candles))
                for ag in gp_agents
            ],
            dtype=torch.float32,
            device=self.device,
        )

        raw_dir = torch.where(
            sig_val > thresh,
            torch.ones((b_size,), dtype=torch.int8, device=self.device),
            torch.where(
                sig_val < -thresh,
                -torch.ones((b_size,), dtype=torch.int8, device=self.device),
                torch.zeros((b_size,), dtype=torch.int8, device=self.device),
            ),
        )

        mod = torch.tanh(risk_val)
        size_logit = size_bias + size_gain * torch.abs(torch.tanh(sig_val))
        sl_logit = sl_base + 0.35 * mod
        tp_logit = tp_base + 0.35 * mod

        return postprocess_decisions_batch(
            raw_dir=raw_dir,
            raw_size_logit=size_logit,
            raw_order_logit=order_logit,
            raw_limit_logit=limit_logit,
            raw_post_logit=post_logit,
            raw_sl_logit=sl_logit,
            raw_tp_logit=tp_logit,
            agent_states=states,
            min_hold_ratios=min_hold_ratios,
            config=self.config,
        )
