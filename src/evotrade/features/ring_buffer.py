"""Immutable causal feature ring-buffer and unified live/sim FeaturePipeline."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

from evotrade.core.config import FeaturesConfig, resolve_torch_device
from evotrade.core.types import Candle1m, MarketStepView
from evotrade.features.indicators import CausalIndicatorEngine
from evotrade.features.schema import (
    F_MKT,
    FEATURE_NAMES,
    FEATURE_SCHEMA_HASH,
)
from evotrade.sim.timeframe import TimeframeAligner


def _coerce_device(device: torch.device | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return resolve_torch_device("auto")
    if device == "cpu":
        return resolve_torch_device("cpu")
    if device == "mps":
        return resolve_torch_device("mps")
    if device == "cuda":
        return resolve_torch_device("cuda")
    return torch.device(device)


class FeatureRingBuffer:
    """Fixed-capacity causal feature ring-buffer exposing read-only NumPy & cloned Torch views."""

    def __init__(
        self,
        capacity: int = 2048,
        device: torch.device | str = "cpu",
        config: FeaturesConfig | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"FeatureRingBuffer.capacity must be >= 1, got {capacity}")
        self.capacity: int = int(capacity)
        self.num_features: int = F_MKT
        self.schema_hash: str = FEATURE_SCHEMA_HASH
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self.device: torch.device = _coerce_device(device)
        self._config: FeaturesConfig = config or FeaturesConfig()

        self._engine = CausalIndicatorEngine(config=self._config)
        self._np_buf: np.ndarray = np.zeros((self.capacity, self.num_features), dtype=np.float32)
        self._tensor_buf: torch.Tensor = torch.zeros(
            (self.capacity, self.num_features),
            dtype=torch.float32,
            device=self.device,
        )
        self._atr_buf: np.ndarray = np.zeros((self.capacity, 2), dtype=np.float64)
        self._total_pushed: int = 0

    @property
    def total_pushed(self) -> int:
        return self._total_pushed

    @property
    def atr(self) -> float:
        return self._engine.atr

    @property
    def atr_pct(self) -> float:
        return self._engine.atr_pct

    def reset(self) -> None:
        """Clear ring buffer storage and indicator engine state."""
        self._engine.reset()
        self._np_buf.fill(0.0)
        self._tensor_buf.zero_()
        self._atr_buf.fill(0.0)
        self._total_pushed = 0

    def push_step(self, step_view: MarketStepView) -> int:
        """Compute causal features for step_view once and append to the ring buffer."""
        vec = self._engine.update(step_view)
        idx = self._total_pushed
        slot = idx % self.capacity
        self._np_buf[slot] = vec
        self._tensor_buf[slot].copy_(torch.from_numpy(vec))
        self._atr_buf[slot, 0] = self._engine.atr
        self._atr_buf[slot, 1] = self._engine.atr_pct
        self._total_pushed += 1
        return idx

    def _resolve_window_bounds(self, step_idx: int, window_len: int) -> tuple[int, int, int]:
        if window_len < 1 or window_len > self.capacity:
            raise ValueError(
                f"window_len must be in [1, {self.capacity}], got {window_len}"
            )
        if self._total_pushed == 0:
            raise IndexError("FeatureRingBuffer is empty")
        oldest_retained = max(0, self._total_pushed - self.capacity)
        if step_idx < oldest_retained or step_idx >= self._total_pushed:
            raise IndexError(
                f"step_idx {step_idx} out of retained range [{oldest_retained}, "
                f"{self._total_pushed - 1}]"
            )
        raw_start = step_idx - window_len + 1
        if raw_start < oldest_retained:
            if oldest_retained > 0:
                raise IndexError(
                    f"Requested window [{raw_start}, {step_idx}] exceeds retained start "
                    f"{oldest_retained}"
                )
            left_pad = -raw_start
            start_logical = 0
        else:
            left_pad = 0
            start_logical = raw_start
        return start_logical, step_idx, left_pad

    def get_causal_numpy(self, step_idx: int, window_len: int) -> np.ndarray:
        """Return a read-only (window_len, F_MKT) float32 NumPy array ending at step_idx."""
        start_logical, end_logical, left_pad = self._resolve_window_bounds(step_idx, window_len)
        out = np.zeros((window_len, self.num_features), dtype=np.float32)
        count = end_logical - start_logical + 1
        start_slot = start_logical % self.capacity
        end_slot = end_logical % self.capacity
        if start_slot <= end_slot:
            out[left_pad : left_pad + count] = self._np_buf[start_slot : end_slot + 1]
        else:
            first_len = self.capacity - start_slot
            out[left_pad : left_pad + first_len] = self._np_buf[start_slot:]
            out[left_pad + first_len : left_pad + count] = self._np_buf[: end_slot + 1]
        out.setflags(write=False)
        return out

    def get_causal_tensor(self, step_idx: int, window_len: int) -> torch.Tensor:
        """Return a cloned (window_len, F_MKT) float32 tensor on self.device ending at step_idx."""
        start_logical, end_logical, left_pad = self._resolve_window_bounds(step_idx, window_len)
        out = torch.zeros(
            (window_len, self.num_features),
            dtype=torch.float32,
            device=self.device,
        )
        count = end_logical - start_logical + 1
        start_slot = start_logical % self.capacity
        end_slot = end_logical % self.capacity
        if start_slot <= end_slot:
            out[left_pad : left_pad + count].copy_(self._tensor_buf[start_slot : end_slot + 1])
        else:
            first_len = self.capacity - start_slot
            out[left_pad : left_pad + first_len].copy_(self._tensor_buf[start_slot:])
            out[left_pad + first_len : left_pad + count].copy_(self._tensor_buf[: end_slot + 1])
        return out

    def get_causal_atr(self, step_idx: int) -> tuple[float, float]:
        """Return (atr, atr_pct) recorded causally at step_idx."""
        if self._total_pushed == 0:
            raise IndexError("FeatureRingBuffer is empty")
        oldest_retained = max(0, self._total_pushed - self.capacity)
        if step_idx < oldest_retained or step_idx >= self._total_pushed:
            raise IndexError(
                f"step_idx {step_idx} out of retained range [{oldest_retained}, "
                f"{self._total_pushed - 1}]"
            )
        slot = step_idx % self.capacity
        return float(self._atr_buf[slot, 0]), float(self._atr_buf[slot, 1])


class FeaturePipeline:
    """Unified causal feature pipeline shared across sim, ecology, validation, and live trading."""

    def __init__(
        self,
        capacity: int = 2048,
        device: torch.device | str = "cpu",
        config: FeaturesConfig | None = None,
    ) -> None:
        self._config: FeaturesConfig = config or FeaturesConfig()
        self._ring = FeatureRingBuffer(capacity=capacity, device=device, config=self._config)
        self._aligner = TimeframeAligner()

        self.capacity: int = self._ring.capacity
        self.num_features: int = self._ring.num_features
        self.schema_hash: str = self._ring.schema_hash
        self.feature_names: tuple[str, ...] = self._ring.feature_names
        self.device: torch.device = self._ring.device

    @classmethod
    def from_config(
        cls,
        config: FeaturesConfig,
        device: torch.device | str = "cpu",
    ) -> FeaturePipeline:
        """Construct FeaturePipeline from a validated FeaturesConfig."""
        return cls(capacity=config.ring_buffer_capacity, device=device, config=config)

    @property
    def total_pushed(self) -> int:
        return self._ring.total_pushed

    @property
    def atr(self) -> float:
        return self._ring.atr

    @property
    def atr_pct(self) -> float:
        return self._ring.atr_pct

    def verify_schema_hash(self, expected_hash: str) -> None:
        """Raise ValueError if this pipeline's schema_hash differs from expected_hash."""
        if self.schema_hash != expected_hash:
            raise ValueError(
                f"Feature schema hash mismatch: pipeline={self.schema_hash!r}, "
                f"expected={expected_hash!r}"
            )

    def reset(self) -> None:
        """Reset both timeframe aligner and ring buffer."""
        self._aligner.reset()
        self._ring.reset()

    def push_step(self, step_view: MarketStepView) -> int:
        """Push a pre-aligned MarketStepView into the ring buffer."""
        return self._ring.push_step(step_view)

    def push_candle(
        self,
        candle: Candle1m,
        symbol: str = "BTC/USDT",
        source_mode: Literal["historical", "synthetic"] = "historical",
        is_funding_step: bool | None = None,
        funding_interval_ms: int = 28_800_000,
    ) -> tuple[int, MarketStepView]:
        """Align a single closed 1m candle and push its causal MarketStepView."""
        last_5m, partial_5m = self._aligner.push(candle)
        funding_flag = (
            is_funding_step
            if is_funding_step is not None
            else (candle.ts_ms % funding_interval_ms == 0)
        )
        step_idx = self._ring.total_pushed
        step_view = MarketStepView(
            step_idx=step_idx,
            symbol=symbol,
            candle_1m=candle,
            last_closed_5m=last_5m,
            partial_5m=partial_5m,
            is_funding_step=funding_flag,
            source_mode=source_mode,
        )
        pushed_idx = self._ring.push_step(step_view)
        return pushed_idx, step_view

    def get_causal_numpy(self, step_idx: int, window_len: int) -> np.ndarray:
        return self._ring.get_causal_numpy(step_idx, window_len)

    def get_causal_tensor(self, step_idx: int, window_len: int) -> torch.Tensor:
        return self._ring.get_causal_tensor(step_idx, window_len)

    def get_causal_atr(self, step_idx: int) -> tuple[float, float]:
        return self._ring.get_causal_atr(step_idx)
