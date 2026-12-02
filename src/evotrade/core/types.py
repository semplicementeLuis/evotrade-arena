"""Locked foundational types, enums, and domain dataclasses for EvoTrade Arena."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Literal

import torch


class RegimeTag(StrEnum):
    """Market regime tags used by synthetic generation and Cryobank."""

    BULL_TREND = "bull_trend"
    BEAR_TREND = "bear_trend"
    SIDEWAYS = "sideways"
    HIGH_VOL_CRASH = "high_vol_crash"


class BreedType(StrEnum):
    """Six heterogeneous agent architectures competing in the ecosystem."""

    LINEAR_LOGISTIC = "linear_logistic"
    GP_TREE = "gp_tree"
    NEURAL_NEAT = "neural_neat"
    MIXTURE_OF_EXPERTS = "mixture_of_experts"
    RULE_SPECIALIST = "rule_specialist"
    HYBRID_ENSEMBLE = "hybrid_ensemble"


class PositionSide(IntEnum):
    """Perpetual futures net position side."""

    SHORT = -1
    FLAT = 0
    LONG = 1


class OrderType(StrEnum):
    """Supported execution order types."""

    MARKET = "market"
    LIMIT = "limit"


class DeathReason(StrEnum):
    """Terminal mortality causes tracked by the ecology engine."""

    CRITICAL_DRAWDOWN = "critical_drawdown"
    LIQUIDATION = "liquidation"
    BANKRUPTCY_MIN_NOTIONAL = "bankruptcy_min_notional"
    METABOLIC_DECAY = "metabolic_decay"
    CRYOBANK_DISPLACEMENT = "cryobank_displacement"


class PaperTradingMode(StrEnum):
    """Supported paper-trading execution modes for exported finalists."""

    LIVE_PUBLIC_DRY_RUN = "dry_run"
    BINANCE_TESTNET = "binance_testnet"
    BINANCE_DEMO = "binance_demo"
    BYBIT_DEMO = "bybit_demo"
    BYBIT_TESTNET = "bybit_testnet"


TradeEventType = Literal[
    "open",
    "close",
    "sl",
    "tp",
    "liquidation",
    "funding",
    "rejected_limit",
    "rejected_min_notional",
]


@dataclass(frozen=True, slots=True)
class Candle1m:
    """Closed 1-minute OHLCV bar with causal funding and spread metadata."""

    ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    funding_rate: float = 0.0
    spread_bps: float = 2.0
    interval_ms: int = 60_000

    def __post_init__(self) -> None:
        if self.ts_ms < 0:
            raise ValueError(f"Candle1m.ts_ms must be >= 0, got {self.ts_ms}")
        if self.interval_ms <= 0:
            raise ValueError(f"Candle1m.interval_ms must be > 0, got {self.interval_ms}")
        if self.open <= 0.0 or self.low <= 0.0 or self.close <= 0.0:
            raise ValueError("Candle1m OHLC prices must be strictly positive")
        if self.high < self.low:
            raise ValueError(f"Candle1m high ({self.high}) < low ({self.low})")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError("Candle1m high/low must bound open/close")
        if self.volume < 0.0:
            raise ValueError(f"Candle1m.volume must be >= 0, got {self.volume}")
        if self.spread_bps < 0.0:
            raise ValueError(f"Candle1m.spread_bps must be >= 0, got {self.spread_bps}")
        if not (
            math.isfinite(self.open)
            and math.isfinite(self.high)
            and math.isfinite(self.low)
            and math.isfinite(self.close)
            and math.isfinite(self.volume)
            and math.isfinite(self.funding_rate)
            and math.isfinite(self.spread_bps)
        ):
            raise ValueError("Candle1m fields must all be finite")

    @property
    def close_ts_ms(self) -> int:
        return self.ts_ms + self.interval_ms


@dataclass(frozen=True, slots=True)
class Candle5m:
    """Strictly closed higher-timeframe (5x base bar, default 5m) OHLCV bar."""

    ts_ms: int
    close_ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    interval_ms: int = 300_000

    def __post_init__(self) -> None:
        if self.ts_ms < 0:
            raise ValueError(f"Candle5m.ts_ms must be >= 0, got {self.ts_ms}")
        if self.interval_ms <= 0:
            raise ValueError(f"Candle5m.interval_ms must be > 0, got {self.interval_ms}")
        if self.close_ts_ms != self.ts_ms + self.interval_ms:
            raise ValueError(
                f"Candle5m.close_ts_ms ({self.close_ts_ms}) must equal ts_ms + {self.interval_ms}"
            )
        if self.open <= 0.0 or self.low <= 0.0 or self.close <= 0.0:
            raise ValueError("Candle5m OHLC prices must be strictly positive")
        if self.high < self.low:
            raise ValueError(f"Candle5m high ({self.high}) < low ({self.low})")
        if self.volume < 0.0:
            raise ValueError(f"Candle5m.volume must be >= 0, got {self.volume}")


@dataclass(frozen=True, slots=True)
class PartialCandle5m:
    """Explicitly causal partial intra-5m candle accumulated up to current 1m step."""

    bucket_ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    elapsed_minutes: int
    progress: float
    is_5m_close: bool

    def __post_init__(self) -> None:
        if not (1 <= self.elapsed_minutes <= 5):
            raise ValueError(
                f"PartialCandle5m.elapsed_minutes must be in 1..5, got {self.elapsed_minutes}"
            )
        if not (0.0 < self.progress <= 1.0):
            raise ValueError(f"PartialCandle5m.progress must be in (0, 1], got {self.progress}")
        if self.high < self.low:
            raise ValueError("PartialCandle5m high < low")


@dataclass(frozen=True, slots=True)
class MarketStepView:
    """Strictly causal market snapshot exposed at step t."""

    step_idx: int
    symbol: str
    candle_1m: Candle1m
    last_closed_5m: Candle5m | None
    partial_5m: PartialCandle5m
    is_funding_step: bool
    source_mode: Literal["historical", "synthetic"]
    regime_tag: RegimeTag | None = None

    def __post_init__(self) -> None:
        if self.step_idx < 0:
            raise ValueError(f"MarketStepView.step_idx must be >= 0, got {self.step_idx}")
        if (
            self.last_closed_5m is not None
            and self.last_closed_5m.close_ts_ms > self.candle_1m.close_ts_ms
        ):
            raise ValueError(
                "Causal violation: last_closed_5m.close_ts_ms "
                f"({self.last_closed_5m.close_ts_ms}) > candle_1m.close_ts_ms "
                f"({self.candle_1m.close_ts_ms})"
            )


@dataclass(frozen=True, slots=True)
class PairConstraints:
    """Exchange lot-size, tick-size, leverage, fee, and funding constraints."""

    symbol: str
    step_size: float
    tick_size: float
    min_notional: float = 5.0
    max_leverage: float = 3.0
    maint_margin_rate: float = 0.005
    maker_fee: float = 0.0002
    taker_fee: float = 0.00055
    funding_interval_ms: int = 28_800_000

    def __post_init__(self) -> None:
        if not (1.0 <= self.max_leverage <= 3.0):
            raise ValueError(
                f"PairConstraints.max_leverage must be in [1.0, 3.0], got {self.max_leverage}"
            )
        if self.step_size <= 0.0 or not math.isfinite(self.step_size):
            raise ValueError(f"step_size must be > 0, got {self.step_size}")
        if self.tick_size <= 0.0 or not math.isfinite(self.tick_size):
            raise ValueError(f"tick_size must be > 0, got {self.tick_size}")
        if self.min_notional <= 0.0 or not math.isfinite(self.min_notional):
            raise ValueError(f"min_notional must be > 0, got {self.min_notional}")
        if not (0.0 <= self.maint_margin_rate < 0.5):
            raise ValueError(f"maint_margin_rate must be in [0, 0.5), got {self.maint_margin_rate}")
        if self.maker_fee < 0.0 or self.taker_fee < 0.0:
            raise ValueError("Fees must be non-negative")
        if self.funding_interval_ms <= 0:
            raise ValueError("funding_interval_ms must be > 0")

    def round_qty(self, raw_qty: float) -> float:
        """Floor raw base-asset quantity to nearest exchange step_size."""
        if raw_qty <= 0.0 or not math.isfinite(raw_qty):
            return 0.0
        steps = math.floor(raw_qty / self.step_size + 1e-12)
        if steps <= 0:
            return 0.0
        return round(steps * self.step_size, 10)

    def round_price(self, raw_price: float) -> float:
        """Round price to nearest exchange tick_size."""
        if raw_price <= 0.0 or not math.isfinite(raw_price):
            return 0.0
        ticks = round(raw_price / self.tick_size)
        if ticks <= 0:
            return round(self.tick_size, 10)
        return round(ticks * self.tick_size, 10)

    def is_valid_order(self, qty: float, price: float) -> bool:
        """Return True iff rounded qty satisfies step_size and min_notional."""
        if qty < self.step_size or price <= 0.0:
            return False
        if not (math.isfinite(qty) and math.isfinite(price)):
            return False
        return (qty * price) + 1e-12 >= self.min_notional


DEFAULT_PAIR_CONSTRAINTS: dict[str, PairConstraints] = {
    "BTC/USDT": PairConstraints(
        symbol="BTC/USDT",
        step_size=0.001,
        tick_size=0.1,
        min_notional=5.0,
        max_leverage=3.0,
    ),
    "ETH/USDT": PairConstraints(
        symbol="ETH/USDT",
        step_size=0.001,
        tick_size=0.01,
        min_notional=5.0,
        max_leverage=3.0,
    ),
    "SOL/USDT": PairConstraints(
        symbol="SOL/USDT",
        step_size=0.01,
        tick_size=0.001,
        min_notional=5.0,
        max_leverage=3.0,
    ),
}


@dataclass(frozen=True, slots=True)
class TimingGenes:
    """Evolvable trade cadence and holding-horizon genes."""

    cooldown_candles: int = 0
    min_hold_candles: int = 1
    max_hold_candles: int = 60

    def __post_init__(self) -> None:
        if self.cooldown_candles < 0:
            raise ValueError(f"cooldown_candles must be >= 0, got {self.cooldown_candles}")
        if self.min_hold_candles < 1:
            raise ValueError(f"min_hold_candles must be >= 1, got {self.min_hold_candles}")
        if self.max_hold_candles < self.min_hold_candles:
            raise ValueError(
                f"max_hold_candles ({self.max_hold_candles}) < "
                f"min_hold_candles ({self.min_hold_candles})"
            )


@dataclass(frozen=True, slots=True)
class AgentDecision:
    """Single-agent trading decision produced at closed candle t for t+1."""

    direction: PositionSide
    size_pct: float
    order_type: OrderType = OrderType.MARKET
    limit_offset_atr: float = 0.0
    post_only: bool = False
    sl_atr_mult: float = 2.0
    tp_atr_mult: float = 3.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.size_pct) and 0.0 <= self.size_pct <= 1.0):
            raise ValueError(f"size_pct must be finite and in [0.0, 1.0], got {self.size_pct}")
        if not math.isfinite(self.limit_offset_atr) or self.limit_offset_atr < 0.0:
            raise ValueError(
                f"limit_offset_atr must be finite and >= 0.0, got {self.limit_offset_atr}"
            )
        if not math.isfinite(self.sl_atr_mult) or self.sl_atr_mult <= 0.0:
            raise ValueError(f"sl_atr_mult must be finite and > 0.0, got {self.sl_atr_mult}")
        if not math.isfinite(self.tp_atr_mult) or self.tp_atr_mult <= 0.0:
            raise ValueError(f"tp_atr_mult must be finite and > 0.0, got {self.tp_atr_mult}")


@dataclass(frozen=True, slots=True)
class BatchedDecisions:
    """Vectorized trading decisions across B bots (shape (B,) tensors)."""

    direction: torch.Tensor
    size_pct: torch.Tensor
    order_type: torch.Tensor
    limit_offset_atr: torch.Tensor
    post_only: torch.Tensor
    sl_atr_mult: torch.Tensor
    tp_atr_mult: torch.Tensor


@dataclass(slots=True)
class AccountState:
    """Mutable per-bot isolated USDT-M perpetual account state."""

    wallet_balance: float = 100.0
    equity: float = 100.0
    peak_equity: float = 100.0
    position_side: PositionSide = PositionSide.FLAT
    position_qty: float = 0.0
    entry_price: float = 0.0
    sl_price: float | None = None
    tp_price: float | None = None
    liq_price: float | None = None
    hold_candles: int = 0
    cooldown_remaining: int = 0
    total_trades: int = 0
    liquidated: bool = False
    inactive_candles: int = 0
    entry_wallet_balance: float = 100.0


@dataclass(frozen=True, slots=True)
class TradeEvent:
    """Immutable execution, funding, or rejection event emitted by simulator."""

    step_idx: int
    ts_ms: int
    bot_id: str
    event_type: TradeEventType
    side: PositionSide
    order_type: OrderType = OrderType.MARKET
    qty: float = 0.0
    price: float = 0.0
    fee_paid: float = 0.0
    slippage_cost: float = 0.0
    funding_delta: float = 0.0
    realized_pnl: float = 0.0
    return_pct: float = 0.0
    is_maker: bool = False
    bot_idx: int = 0

    @property
    def fee(self) -> float:
        """Alias for fee_paid."""
        return self.fee_paid


@dataclass(frozen=True, slots=True)
class StepExecutionReport:
    """Per-bot, per-step simulation outcome summary."""

    step_idx: int
    ts_ms: int
    funding_applied: float
    events: tuple[TradeEvent, ...]
    closed_trade_returns: tuple[float, ...]
    equity_after: float
    wallet_balance_after: float
    liquidated: bool
