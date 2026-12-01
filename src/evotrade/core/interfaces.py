"""Runtime-checkable Protocols defining boundaries between M1, M2, M3, and M4."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch

from evotrade.core.types import (
    AccountState,
    AgentDecision,
    BatchedDecisions,
    BreedType,
    MarketStepView,
    PairConstraints,
    StepExecutionReport,
    TimingGenes,
)


@runtime_checkable
class DataFeed(Protocol):
    """Non-repeating market step stream yielding strictly causal MarketStepView objects."""

    symbol: str
    mode: Literal["hybrid", "historical_only", "synthetic_only"]

    def reset(self, seed: int | None = None) -> None: ...

    def next_step(self) -> MarketStepView: ...

    def peek_step_idx(self) -> int: ...

    def __iter__(self) -> Iterator[MarketStepView]: ...

    def __next__(self) -> MarketStepView: ...


@runtime_checkable
class FeatureRingBuffer(Protocol):
    """Causal scale-free feature buffer computed once per step and read-only for <= t."""

    capacity: int
    num_features: int
    schema_hash: str
    device: torch.device

    def push_step(self, step_view: MarketStepView) -> int: ...

    def get_causal_numpy(self, step_idx: int, window_len: int) -> np.ndarray: ...

    def get_causal_tensor(self, step_idx: int, window_len: int) -> torch.Tensor: ...


@runtime_checkable
class BaseAgent(Protocol):
    """Single-instance trading agent interface used in unit tests and live paper trading."""

    bot_id: str
    breed: BreedType
    timing_genes: TimingGenes
    required_window: int

    def decide(
        self,
        market_window: np.ndarray,
        agent_state: np.ndarray,
        constraints: PairConstraints,
    ) -> AgentDecision: ...

    def export_genome(self) -> dict[str, Any]: ...

    @classmethod
    def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int) -> BaseAgent: ...


@runtime_checkable
class BatchedBreedEvaluator(Protocol):
    """Vectorized batched evaluator across all living bots of a given breed."""

    breed: BreedType
    device: torch.device

    def evaluate_batch(
        self,
        agents: Sequence[BaseAgent],
        market_window: torch.Tensor,
        agent_states: torch.Tensor,
        constraints: PairConstraints,
    ) -> BatchedDecisions: ...


@runtime_checkable
class SimulatorProtocol(Protocol):
    """Shared protocol satisfied by both scalar SimulatorEngine and BatchedSimulatorEngine."""

    constraints: PairConstraints

    def initial_account(self) -> AccountState: ...

    def step_single(
        self,
        account: AccountState,
        decision: AgentDecision,
        timing: TimingGenes,
        current_step: MarketStepView,
        next_step: MarketStepView,
        causal_atr_t: float,
        causal_atr_pct_t: float,
        bot_id: str = "",
    ) -> tuple[AccountState, StepExecutionReport]: ...

    def step_batch(
        self,
        accounts: Sequence[AccountState],
        decisions: BatchedDecisions | Sequence[AgentDecision],
        timings: Sequence[TimingGenes],
        current_step: MarketStepView,
        next_step: MarketStepView,
        causal_atr_t: float,
        causal_atr_pct_t: float,
        bot_ids: Sequence[str] | None = None,
    ) -> tuple[list[AccountState], list[StepExecutionReport]]: ...
