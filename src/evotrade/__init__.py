"""EvoTrade Arena — Modular neuroevolution and genetic algorithms trading platform."""

from evotrade.core.config import ArenaConfig, load_config
from evotrade.core.types import (
    DEFAULT_PAIR_CONSTRAINTS,
    AccountState,
    AgentDecision,
    BatchedDecisions,
    BreedType,
    Candle1m,
    Candle5m,
    DeathReason,
    MarketStepView,
    OrderType,
    PairConstraints,
    PaperTradingMode,
    PartialCandle5m,
    PositionSide,
    RegimeTag,
    StepExecutionReport,
    TimingGenes,
    TradeEvent,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ArenaConfig",
    "load_config",
    "AccountState",
    "AgentDecision",
    "BatchedDecisions",
    "BreedType",
    "Candle1m",
    "Candle5m",
    "DeathReason",
    "DEFAULT_PAIR_CONSTRAINTS",
    "MarketStepView",
    "OrderType",
    "PairConstraints",
    "PaperTradingMode",
    "PartialCandle5m",
    "PositionSide",
    "RegimeTag",
    "StepExecutionReport",
    "TimingGenes",
    "TradeEvent",
]
