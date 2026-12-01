"""Shared base mixin, state encoding, timing gates, tap extraction, and action postprocessing."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from evotrade.core.config import BreedsConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.core.types import (
    AccountState,
    AgentDecision,
    BatchedDecisions,
    BreedType,
    OrderType,
    PositionSide,
    TimingGenes,
)
from evotrade.features.schema import F_MKT, F_STATE, FEATURE_NAMES


def _safe_float(val: float, default: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else default


def _sigmoid_f32(x: float) -> float:
    x_clamped = max(-20.0, min(20.0, float(x)))
    return float(np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(-x_clamped))))


def encode_agent_state(
    account: AccountState,
    timing: TimingGenes,
    current_price: float,
    causal_atr: float,
    eps: float = 1e-8,
) -> np.ndarray:
    """Encode an AccountState + TimingGenes into a finite (6,) float32 state vector."""
    vec = np.zeros(F_STATE, dtype=np.float32)
    side = int(account.position_side)
    vec[0] = np.float32(side)

    if side != 0:
        cp = _safe_float(current_price, 0.0)
        atr = _safe_float(causal_atr, 0.0)
        bal = _safe_float(account.wallet_balance, 0.0)
        eq = _safe_float(account.equity, bal)
        wb = max(bal, eps * max(abs(bal), abs(eq), 1e-30), 1e-30)

        entry_px = _safe_float(account.entry_price, 0.0)
        pos_qty = _safe_float(account.position_qty, 0.0)
        if cp > 0.0 and entry_px > 0.0 and pos_qty > 0.0:
            raw_pnl = side * pos_qty * (cp - entry_px) / wb
        else:
            raw_pnl = (eq - bal) / wb
        vec[1] = np.float32(max(-1.0, min(5.0, _safe_float(raw_pnl))))

        atr_denom = max(atr, eps * max(cp, 1e-30), 1e-30)
        if account.sl_price is not None and math.isfinite(account.sl_price) and cp > 0.0:
            dist_sl = side * (cp - float(account.sl_price)) / atr_denom
            vec[4] = np.float32(max(-10.0, min(10.0, _safe_float(dist_sl))))
        if account.tp_price is not None and math.isfinite(account.tp_price) and cp > 0.0:
            dist_tp = side * (float(account.tp_price) - cp) / atr_denom
            vec[5] = np.float32(max(-10.0, min(10.0, _safe_float(dist_tp))))

    max_hold = max(1, int(timing.max_hold_candles))
    vec[2] = np.float32(min(1.0, max(0, int(account.hold_candles)) / float(max_hold)))
    if timing.cooldown_candles > 0:
        vec[3] = np.float32(
            min(1.0, max(0, int(account.cooldown_remaining)) / float(timing.cooldown_candles))
        )
    else:
        vec[3] = np.float32(0.0)
    return vec


def encode_agent_states_batch(
    accounts: Sequence[AccountState],
    timings: Sequence[TimingGenes],
    current_price: float,
    causal_atr: float,
    device: torch.device | str = "cpu",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Batch-encode sequences of AccountState and TimingGenes into (B, 6) float32 tensor."""
    if len(accounts) != len(timings):
        raise ValueError(f"accounts length ({len(accounts)}) != timings length ({len(timings)})")
    if not accounts:
        return torch.zeros((0, F_STATE), dtype=torch.float32, device=device)
    rows = np.stack(
        [
            encode_agent_state(acc, tg, current_price=current_price, causal_atr=causal_atr, eps=eps)
            for acc, tg in zip(accounts, timings, strict=True)
        ],
        axis=0,
    )
    return torch.from_numpy(rows).to(device=device, dtype=torch.float32)


def enforce_timing_decision(
    decision: AgentDecision,
    account: AccountState,
    timing: TimingGenes,
) -> AgentDecision:
    """Apply TimingGenes constraints directly against an AccountState."""
    side = account.position_side
    new_dir = decision.direction
    if side != PositionSide.FLAT:
        if account.hold_candles >= timing.max_hold_candles:
            new_dir = PositionSide.FLAT
        elif account.hold_candles < timing.min_hold_candles:
            new_dir = side
    elif account.cooldown_remaining > 0:
        new_dir = PositionSide.FLAT

    if new_dir == decision.direction:
        return decision
    if new_dir == PositionSide.FLAT:
        return AgentDecision(
            direction=PositionSide.FLAT,
            size_pct=0.0,
            order_type=OrderType.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=decision.sl_atr_mult,
            tp_atr_mult=decision.tp_atr_mult,
        )
    return AgentDecision(
        direction=new_dir,
        size_pct=decision.size_pct,
        order_type=decision.order_type,
        limit_offset_atr=decision.limit_offset_atr,
        post_only=decision.post_only,
        sl_atr_mult=decision.sl_atr_mult,
        tp_atr_mult=decision.tp_atr_mult,
    )


_TIMING_EPS_F32 = np.float32(1e-7)
_TIMING_MAX_HOLD_THRESH_F32 = np.float32(1.0) - _TIMING_EPS_F32


def postprocess_decision_scalar(
    raw_dir: int,
    raw_size_logit: float,
    raw_order_logit: float,
    raw_limit_logit: float,
    raw_post_logit: float,
    raw_sl_logit: float,
    raw_tp_logit: float,
    agent_state: np.ndarray,
    timing: TimingGenes,
    config: BreedsConfig | None = None,
) -> AgentDecision:
    """Convert raw float32 logits + agent_state + TimingGenes into a valid AgentDecision."""
    cfg = config or BreedsConfig()
    pos_val = np.float32(
        float(agent_state[0]) if agent_state.shape[0] > 0 and math.isfinite(agent_state[0]) else 0.0
    )
    hold_norm = np.float32(
        float(agent_state[2]) if agent_state.shape[0] > 2 and math.isfinite(agent_state[2]) else 0.0
    )
    cooldown_norm = np.float32(
        float(agent_state[3]) if agent_state.shape[0] > 3 and math.isfinite(agent_state[3]) else 0.0
    )

    pos_active = bool(abs(pos_val) >= np.float32(0.5))
    pos_sign = 1 if pos_val >= np.float32(0.5) else (-1 if pos_val <= np.float32(-0.5) else 0)
    min_hold_ratio = np.float32(timing.min_hold_candles) / np.float32(
        max(1, timing.max_hold_candles)
    )

    dir_int = int(raw_dir)
    if dir_int > 0:
        dir_int = 1
    elif dir_int < 0:
        dir_int = -1
    else:
        dir_int = 0

    if pos_active and hold_norm >= _TIMING_MAX_HOLD_THRESH_F32:
        dir_int = 0
    elif pos_active and hold_norm < np.float32(min_hold_ratio - _TIMING_EPS_F32):
        dir_int = pos_sign
    elif (not pos_active) and cooldown_norm > _TIMING_EPS_F32:
        dir_int = 0

    min_sl = float(np.float32(cfg.min_sl_atr_mult))
    max_sl = float(np.float32(cfg.max_sl_atr_mult))
    min_tp = float(np.float32(cfg.min_tp_atr_mult))
    max_tp = float(np.float32(cfg.max_tp_atr_mult))
    max_lim = float(np.float32(cfg.max_limit_offset_atr))

    sl_sig = _sigmoid_f32(_safe_float(raw_sl_logit, 0.0))
    tp_sig = _sigmoid_f32(_safe_float(raw_tp_logit, 0.0))
    sl_mult = float(np.float32(min_sl) + np.float32(max_sl - min_sl) * np.float32(sl_sig))
    tp_mult = float(np.float32(min_tp) + np.float32(max_tp - min_tp) * np.float32(tp_sig))

    if dir_int == 0:
        return AgentDecision(
            direction=PositionSide.FLAT,
            size_pct=0.0,
            order_type=OrderType.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=sl_mult,
            tp_atr_mult=tp_mult,
        )

    size_sig = _sigmoid_f32(_safe_float(raw_size_logit, 0.0))
    size_pct = float(np.float32(0.10) + np.float32(0.90) * np.float32(size_sig))
    is_limit = _safe_float(raw_order_logit, -1.0) > 0.0
    if is_limit:
        lim_sig = _sigmoid_f32(_safe_float(raw_limit_logit, 0.0))
        limit_offset = float(np.float32(max_lim) * np.float32(lim_sig))
        post_only = _safe_float(raw_post_logit, -1.0) > 0.0
        order_type = OrderType.LIMIT
    else:
        limit_offset = 0.0
        post_only = False
        order_type = OrderType.MARKET

    return AgentDecision(
        direction=PositionSide(dir_int),
        size_pct=max(0.0, min(1.0, size_pct)),
        order_type=order_type,
        limit_offset_atr=max(0.0, limit_offset),
        post_only=post_only,
        sl_atr_mult=max(min_sl, sl_mult),
        tp_atr_mult=max(min_tp, tp_mult),
    )


def postprocess_decisions_batch(
    raw_dir: torch.Tensor,
    raw_size_logit: torch.Tensor,
    raw_order_logit: torch.Tensor,
    raw_limit_logit: torch.Tensor,
    raw_post_logit: torch.Tensor,
    raw_sl_logit: torch.Tensor,
    raw_tp_logit: torch.Tensor,
    agent_states: torch.Tensor,
    min_hold_ratios: torch.Tensor,
    config: BreedsConfig | None = None,
) -> BatchedDecisions:
    """Vectorized float32 post-processing matching postprocess_decision_scalar identically."""
    cfg = config or BreedsConfig()
    device = raw_dir.device
    b_size = raw_dir.shape[0]
    if b_size == 0:
        return BatchedDecisions(
            direction=torch.zeros((0,), dtype=torch.int8, device=device),
            size_pct=torch.zeros((0,), dtype=torch.float32, device=device),
            order_type=torch.zeros((0,), dtype=torch.int8, device=device),
            limit_offset_atr=torch.zeros((0,), dtype=torch.float32, device=device),
            post_only=torch.zeros((0,), dtype=torch.bool, device=device),
            sl_atr_mult=torch.zeros((0,), dtype=torch.float32, device=device),
            tp_atr_mult=torch.zeros((0,), dtype=torch.float32, device=device),
        )

    states = torch.nan_to_num(agent_states.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pos_val = states[:, 0]
    hold_norm = states[:, 2]
    cooldown_norm = states[:, 3]

    pos_active = torch.abs(pos_val) >= 0.5
    pos_sign = torch.where(
        pos_val >= 0.5,
        torch.ones((b_size,), dtype=torch.int8, device=device),
        torch.where(
            pos_val <= -0.5,
            -torch.ones((b_size,), dtype=torch.int8, device=device),
            torch.zeros((b_size,), dtype=torch.int8, device=device),
        ),
    )

    timing_eps = float(_TIMING_EPS_F32)
    max_hold_thresh = float(_TIMING_MAX_HOLD_THRESH_F32)
    dir_t = torch.clamp(raw_dir.to(dtype=torch.int8), -1, 1)
    max_hold_hit = pos_active & (hold_norm >= max_hold_thresh)
    min_hold_lock = pos_active & (~max_hold_hit) & (hold_norm < (min_hold_ratios - timing_eps))
    cooldown_active = (~pos_active) & (cooldown_norm > timing_eps)

    zero_i8 = torch.zeros((b_size,), dtype=torch.int8, device=device)
    dir_t = torch.where(max_hold_hit, zero_i8, dir_t)
    dir_t = torch.where(min_hold_lock, pos_sign, dir_t)
    dir_t = torch.where((~max_hold_hit) & (~min_hold_lock) & cooldown_active, zero_i8, dir_t)

    def _sig(x: torch.Tensor) -> torch.Tensor:
        clean = torch.nan_to_num(x.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return torch.sigmoid(torch.clamp(clean, -20.0, 20.0))

    min_sl = float(cfg.min_sl_atr_mult)
    max_sl = float(cfg.max_sl_atr_mult)
    min_tp = float(cfg.min_tp_atr_mult)
    max_tp = float(cfg.max_tp_atr_mult)
    max_lim = float(cfg.max_limit_offset_atr)

    sl_mult = min_sl + (max_sl - min_sl) * _sig(raw_sl_logit)
    tp_mult = min_tp + (max_tp - min_tp) * _sig(raw_tp_logit)

    active = dir_t != 0
    size_raw = 0.10 + 0.90 * _sig(raw_size_logit)
    size_pct = torch.where(active, torch.clamp(size_raw, 0.0, 1.0), torch.zeros_like(size_raw))

    order_clean = torch.nan_to_num(
        raw_order_logit.to(dtype=torch.float32), nan=-1.0, posinf=-1.0, neginf=-1.0
    )
    post_clean = torch.nan_to_num(
        raw_post_logit.to(dtype=torch.float32), nan=-1.0, posinf=-1.0, neginf=-1.0
    )
    is_limit = active & (order_clean > 0.0)
    order_type = torch.where(
        is_limit,
        torch.ones((b_size,), dtype=torch.int8, device=device),
        zero_i8,
    )
    lim_raw = max_lim * _sig(raw_limit_logit)
    limit_offset = torch.where(is_limit, torch.clamp(lim_raw, min=0.0), torch.zeros_like(lim_raw))
    post_only = is_limit & (post_clean > 0.0)

    return BatchedDecisions(
        direction=dir_t,
        size_pct=size_pct,
        order_type=order_type,
        limit_offset_atr=limit_offset,
        post_only=post_only,
        sl_atr_mult=sl_mult,
        tp_atr_mult=tp_mult,
    )


def normalize_market_window_numpy(market_window: np.ndarray) -> np.ndarray:
    """Validate and return a (W, F_MKT) float32 NumPy view/array."""
    arr = np.asarray(market_window, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2D market_window (W, F), got shape {arr.shape}")
    return arr


def normalize_agent_state_numpy(agent_state: np.ndarray) -> np.ndarray:
    """Validate and return a (6,) float32 NumPy array."""
    arr = np.asarray(agent_state, dtype=np.float32).reshape(-1)
    if arr.shape[0] != F_STATE:
        raise ValueError(f"Expected agent_state length {F_STATE}, got {arr.shape[0]}")
    return arr


DENSE_SOFTSIGN_SCALE: float = 2.0


def sanitize_dense_inputs_numpy(
    x: np.ndarray, scale: float = DENSE_SOFTSIGN_SCALE
) -> np.ndarray:
    """Replace non-finite inputs with 0 and map smoothly to (-1, 1) via algebraic softsign."""
    clean = np.where(np.isfinite(x), x, np.float32(0.0)).astype(np.float32)
    s = np.float32(scale)
    return (clean / (s + np.abs(clean))).astype(np.float32)


def sanitize_dense_inputs_torch(
    x: torch.Tensor, scale: float = DENSE_SOFTSIGN_SCALE
) -> torch.Tensor:
    """Replace non-finite inputs with 0 and map smoothly to (-1, 1) via algebraic softsign."""
    x_f32 = x.to(dtype=torch.float32)
    clean = torch.where(torch.isfinite(x_f32), x_f32, torch.zeros_like(x_f32))
    return clean / (scale + torch.abs(clean))


def normalize_weight_l1_columns(w: np.ndarray, max_l1: float) -> np.ndarray:
    """Scale each output column so its L1 norm does not exceed max_l1."""
    if w.size == 0:
        return w.astype(np.float32, copy=True)
    w_f32 = np.where(np.isfinite(w), w, np.float32(0.0)).astype(np.float32)
    col_l1 = np.sum(np.abs(w_f32), axis=-2, keepdims=True, dtype=np.float32)
    scale = np.maximum(np.float32(1.0), col_l1 / np.float32(max_l1))
    return np.asarray(w_f32 / scale, dtype=np.float32)


def normalize_market_window_torch(
    market_window: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Accept 2D (W, F) shared slice or 3D (B, W, F) per-agent windows on device."""
    t = market_window.to(device=device, dtype=torch.float32)
    if t.ndim == 2:
        return t.unsqueeze(0).expand(batch_size, -1, -1)
    if t.ndim == 3:
        if t.shape[0] != batch_size:
            raise ValueError(
                f"market_window batch dimension ({t.shape[0]}) != len(agents) ({batch_size})"
            )
        return t
    raise ValueError(f"Expected 2D (W, F) or 3D (B, W, F) market_window, got {tuple(t.shape)}")


def normalize_agent_states_torch(
    agent_states: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Validate (B, 6) float32 tensor on target device."""
    t = agent_states.to(device=device, dtype=torch.float32)
    if t.ndim != 2 or t.shape[0] != batch_size or t.shape[1] != F_STATE:
        raise ValueError(
            f"Expected agent_states shape ({batch_size}, {F_STATE}), got {tuple(t.shape)}"
        )
    return t


def extract_taps_numpy(
    market_window: np.ndarray,
    feat_idx: np.ndarray,
    lags: np.ndarray,
) -> np.ndarray:
    """Extract (K,) float32 taps from (W, F) market_window using lag from latest bar."""
    t_len, f_len = market_window.shape
    rows = np.clip(t_len - 1 - lags, 0, t_len - 1)
    cols = np.remainder(feat_idx, f_len)
    return np.asarray(market_window[rows, cols], dtype=np.float32)


def extract_taps_torch(
    market_window: torch.Tensor,
    feat_idx: torch.Tensor,
    lags: torch.Tensor,
) -> torch.Tensor:
    """Vectorized gather of (B, K) float32 taps from (B, W, F) market_window."""
    b_size, t_len, f_len = market_window.shape
    rows = torch.clamp(t_len - 1 - lags, min=0, max=t_len - 1)
    cols = torch.remainder(feat_idx, f_len)
    flat_idx = rows * f_len + cols
    return torch.gather(market_window.reshape(b_size, t_len * f_len), dim=1, index=flat_idx)


def compute_canonical_genome_hash(genome: dict[str, Any]) -> str:
    """Compute a deterministic BLAKE2b digest for an exported genome dictionary."""
    payload = json.dumps(genome, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


class BaseAgentMixin:
    """Common metadata, genome hashing, bloat hook, and indicator usage introspection."""

    bot_id: str
    breed: BreedType
    timing_genes: TimingGenes
    required_window: int
    config: BreedsConfig

    def _init_base(
        self,
        bot_id: str,
        breed: BreedType,
        timing_genes: TimingGenes,
        required_window: int,
        config: BreedsConfig | None = None,
    ) -> None:
        self.bot_id = bot_id
        self.breed = breed
        self.timing_genes = timing_genes
        self.required_window = max(1, int(required_window))
        self.config = config or BreedsConfig()
        self._cached_genome_hash: str | None = None

    def export_genome(self) -> dict[str, Any]:
        raise NotImplementedError

    @property
    def genome_hash(self) -> str:
        if self._cached_genome_hash is None:
            self._cached_genome_hash = compute_canonical_genome_hash(self.export_genome())
        return self._cached_genome_hash

    def bloat_penalty(self, lambda_bloat: float | None = None) -> float:
        """Return architectural complexity penalty (non-zero for GP trees)."""
        _ = lambda_bloat
        return 0.0

    def used_feature_indices(self) -> tuple[int, ...]:
        """Return sorted unique market feature column indices referenced by this agent."""
        return tuple(sorted(self.indicator_usage_counts().keys()))

    def indicator_usage_counts(self) -> dict[int, int]:
        """Return mapping from market feature index -> reference count."""
        return {}


def aggregate_indicator_usage(
    agents: Sequence[BaseAgent],
    feature_names: Sequence[str] | None = FEATURE_NAMES,
) -> dict[str, int]:
    """Aggregate indicator reference counts across a collection of agents."""
    counts: dict[str, int] = {}
    num_names = len(feature_names) if feature_names is not None else 0
    for agent in agents:
        if hasattr(agent, "indicator_usage_counts"):
            raw_counts = agent.indicator_usage_counts()
            for idx, cnt in raw_counts.items():
                norm_idx = int(idx) % max(1, F_MKT)
                key = (
                    feature_names[norm_idx]
                    if feature_names is not None and norm_idx < num_names
                    else str(norm_idx)
                )
                counts[key] = counts.get(key, 0) + int(cnt)
        elif hasattr(agent, "used_feature_indices"):
            for idx in agent.used_feature_indices():
                norm_idx = int(idx) % max(1, F_MKT)
                key = (
                    feature_names[norm_idx]
                    if feature_names is not None and norm_idx < num_names
                    else str(norm_idx)
                )
                counts[key] = counts.get(key, 0) + 1
    return counts
