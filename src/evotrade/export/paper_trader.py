"""PaperTrader runtime sharing exact FeaturePipeline & BaseAgent inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from evotrade.breeds.base import encode_agent_state
from evotrade.core.config import ArenaConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.core.types import (
    AgentDecision,
    Candle1m,
    OrderType,
    PairConstraints,
    PaperTradingMode,
    PositionSide,
    TradeEvent,
)
from evotrade.export.connectors import CCXTConnector, create_connector
from evotrade.features.ring_buffer import FeaturePipeline
from evotrade.features.schema import FEATURE_SCHEMA_HASH
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.engine import SimulatorEngine
from evotrade.sim.microstructure import MicrostructureConfig


@dataclass(frozen=True, slots=True)
class PaperTradingSummary:
    """Structured summary returned after PaperTrader.run completes."""

    mode: str
    symbol: str
    bot_id: str
    schema_hash: str
    steps_executed: int
    initial_capital: float
    final_equity: float
    wallet_balance: float
    total_trades: int
    orders_submitted: int
    decisions_log: tuple[str, ...] = field(default_factory=tuple)


class PaperTrader:
    """Live/offline paper-trading runner sharing exact simulation FeaturePipeline."""

    def __init__(
        self,
        agent: BaseAgent,
        mode: PaperTradingMode | str = PaperTradingMode.LIVE_PUBLIC_DRY_RUN,
        symbol: str = "BTC/USDT",
        constraints: PairConstraints | None = None,
        initial_capital: float = 100.0,
        api_key: str | None = None,
        api_secret: str | None = None,
        config: ArenaConfig | None = None,
        connector: CCXTConnector | None = None,
        expected_schema_hash: str | None = None,
        offline: bool = False,
    ) -> None:
        self.agent = agent
        self.config = config or ArenaConfig()
        self.symbol = symbol
        self.constraints = (
            constraints
            if constraints is not None
            else resolve_pair_constraints(symbol, self.config.sim)
        )
        self.initial_capital = float(initial_capital)

        eff_cap = max(
            self.config.features.ring_buffer_capacity,
            self.agent.required_window + 32,
        )
        feat_cfg = self.config.features.model_copy(update={"ring_buffer_capacity": eff_cap})
        self.pipeline = FeaturePipeline.from_config(feat_cfg, device="cpu")
        if expected_schema_hash is not None:
            self.pipeline.verify_schema_hash(expected_schema_hash)
        self._feat_cfg = feat_cfg

        self.connector = (
            connector
            if connector is not None
            else create_connector(
                mode=mode,
                symbol=symbol,
                api_key=api_key,
                api_secret=api_secret,
                constraints=self.constraints,
                initial_capital=self.initial_capital,
                offline=offline,
            )
        )
        self.mode = self.connector.mode

        self.micro_config = MicrostructureConfig.from_sim_config(
            self.config.sim,
            atr_period=feat_cfg.atr_period,
        )
        self.engine = SimulatorEngine(
            constraints=self.constraints,
            initial_capital=self.initial_capital,
            max_leverage=self.config.sim.max_leverage,
            micro_config=self.micro_config,
        )

    @staticmethod
    def _rows_to_candles(rows: Sequence[Sequence[float]]) -> list[Candle1m]:
        candles: list[Candle1m] = []
        for row in rows:
            ts_ms = int(row[0])
            o = float(row[1])
            h = float(row[2])
            low_px = float(row[3])
            c = float(row[4])
            v = float(row[5]) if len(row) > 5 else 0.0
            h_fixed = max(h, o, c)
            l_fixed = min(low_px, o, c)
            candles.append(
                Candle1m(
                    ts_ms=ts_ms,
                    open=o,
                    high=max(h_fixed, l_fixed),
                    low=l_fixed,
                    close=c,
                    volume=max(0.0, v),
                )
            )
        return candles

    def _mirror_exchange_order(
        self,
        events: Sequence[TradeEvent],
    ) -> int:
        # Mirror actual post-step simulator events onto connector (dry_run or testnet/demo)
        orders = 0
        for ev in events:
            if ev.event_type in ("close", "sl", "tp", "liquidation"):
                close_side = "sell" if ev.side == PositionSide.LONG else "buy"
                qty = self.constraints.round_qty(ev.qty)
                if qty < self.constraints.step_size:
                    continue
                is_limit_close = (
                    ev.event_type == "close"
                    and ev.order_type == OrderType.LIMIT
                    and ev.is_maker
                )
                limit_px = self.constraints.round_price(ev.price) if is_limit_close else None
                if is_limit_close and (
                    limit_px is None or not self.constraints.is_valid_order(qty, limit_px)
                ):
                    is_limit_close = False
                    limit_px = None
                self.connector.place_order(
                    symbol=self.symbol,
                    side=close_side,
                    order_type="limit" if is_limit_close else "market",
                    qty=qty,
                    price=limit_px,
                    params={"reduceOnly": True},
                )
                orders += 1
            elif ev.event_type == "open":
                open_side = "buy" if ev.side == PositionSide.LONG else "sell"
                qty = self.constraints.round_qty(ev.qty)
                if qty < self.constraints.step_size:
                    continue
                is_limit_open = ev.order_type == OrderType.LIMIT and ev.is_maker
                limit_px = self.constraints.round_price(ev.price) if is_limit_open else None
                if is_limit_open and (
                    limit_px is None or not self.constraints.is_valid_order(qty, limit_px)
                ):
                    is_limit_open = False
                    limit_px = None
                self.connector.place_order(
                    symbol=self.symbol,
                    side=open_side,
                    order_type="limit" if is_limit_open else "market",
                    qty=qty,
                    price=limit_px,
                )
                orders += 1
        return orders

    def run(
        self,
        max_steps: int = 10,
        steps: int | None = None,
        ohlcv_bars: Sequence[Sequence[float]] | None = None,
    ) -> PaperTradingSummary:
        """Execute up to `steps` causal paper-trading steps using FeaturePipeline."""
        eff_steps = max(1, int(steps if steps is not None else max_steps))
        self.pipeline.verify_schema_hash(FEATURE_SCHEMA_HASH)

        if ohlcv_bars is None:
            self.connector.connect()
            limit = max(eff_steps + self.agent.required_window + 16, 120)
            rows: Sequence[Sequence[float]] = self.connector.fetch_ohlcv(
                symbol=self.symbol, timeframe="1m", limit=limit
            )
        else:
            rows = ohlcv_bars

        candles = self._rows_to_candles(rows)
        if len(candles) < 2:
            raise ValueError(
                f"Need at least 2 OHLCV candles to run paper trader, got {len(candles)}"
            )

        self.pipeline.reset()
        self.engine.reset(self.initial_capital)

        buf_idx, _ = self.pipeline.push_candle(
            candles[0],
            symbol=self.symbol,
            source_mode="historical",
            funding_interval_ms=self.constraints.funding_interval_ms,
        )
        self.engine.seed_volatility(candles[0])

        total_transitions = len(candles) - 1
        active_steps = min(eff_steps, total_transitions)
        warmup_steps = max(0, total_transitions - active_steps)
        flat_dec = AgentDecision(direction=PositionSide.FLAT, size_pct=0.0)

        for idx in range(warmup_steps):
            cur_c = candles[idx]
            next_c = candles[idx + 1]
            self.engine.step(
                decision=flat_dec,
                timing_genes=self.agent.timing_genes,
                prev_close=cur_c.close,
                candle_next=next_c,
                step_idx=idx + 1,
                bot_id=self.agent.bot_id,
            )
            buf_idx, _ = self.pipeline.push_candle(
                next_c,
                symbol=self.symbol,
                source_mode="historical",
                funding_interval_ms=self.constraints.funding_interval_ms,
            )

        decisions_log: list[str] = []
        orders_submitted = 0
        start_idx = warmup_steps
        for offset in range(active_steps):
            idx = start_idx + offset
            cur_c = candles[idx]
            next_c = candles[idx + 1]
            causal_atr = (
                self.engine.causal_atr if self.engine.causal_atr > 0.0 else self.pipeline.atr
            )
            agent_state = encode_agent_state(
                account=self.engine.state,
                timing=self.agent.timing_genes,
                current_price=cur_c.close,
                causal_atr=causal_atr,
                eps=self._feat_cfg.eps,
            )
            market_win = self.pipeline.get_causal_numpy(buf_idx, self.agent.required_window)
            decision = self.agent.decide(market_win, agent_state, self.constraints)
            decisions_log.append(f"{decision.direction.name}:{decision.size_pct:.3f}")

            report = self.engine.step(
                decision=decision,
                timing_genes=self.agent.timing_genes,
                prev_close=cur_c.close,
                candle_next=next_c,
                step_idx=idx + 1,
                bot_id=self.agent.bot_id,
            )
            orders_submitted += self._mirror_exchange_order(report.events)
            buf_idx, _ = self.pipeline.push_candle(
                next_c,
                symbol=self.symbol,
                source_mode="historical",
                funding_interval_ms=self.constraints.funding_interval_ms,
            )

        return PaperTradingSummary(
            mode=str(self.mode),
            symbol=self.symbol,
            bot_id=self.agent.bot_id,
            schema_hash=self.pipeline.schema_hash,
            steps_executed=active_steps,
            initial_capital=self.initial_capital,
            final_equity=float(self.engine.state.equity),
            wallet_balance=float(self.engine.state.wallet_balance),
            total_trades=int(self.engine.state.total_trades),
            orders_submitted=int(orders_submitted),
            decisions_log=tuple(decisions_log),
        )


FinalistPaperTrader = PaperTrader


__all__ = [
    "FinalistPaperTrader",
    "PaperTrader",
    "PaperTradingSummary",
]
