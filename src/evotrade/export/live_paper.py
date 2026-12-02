"""Real-time Live Paper-Trading Engine with Risk Kill-Switch and Webhook Alerts."""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evotrade.breeds.base import encode_agent_state
from evotrade.core.config import ArenaConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.core.types import (
    AgentDecision,
    Candle1m,
    OrderType,
    PaperTradingMode,
    PositionSide,
)
from evotrade.data.cache import load_offline_fixture
from evotrade.export.connectors import CCXTConnector, create_connector
from evotrade.export.exporter import load_finalist_bundle
from evotrade.export.meta_portfolio import load_meta_portfolio
from evotrade.export.notifier import WebhookNotifier
from evotrade.features.ring_buffer import FeaturePipeline
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.engine import SimulatorEngine
from evotrade.sim.microstructure import MicrostructureConfig


@dataclass(slots=True)
class KillSwitchConfig:
    """Automatic safety halts protecting paper-trading sessions."""

    max_drawdown_pct: float = 0.15
    max_daily_loss_pct: float = 0.08
    max_consecutive_errors: int = 5


class LivePaperTradingManager:
    """Background live paper-trading runner with kill-switch, order log, and equity stream."""

    def __init__(
        self,
        export_dir: Path | str = "exports/finalists",
        notifier: WebhookNotifier | None = None,
    ) -> None:
        self.export_dir = Path(export_dir)
        self.notifier = notifier
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._status: str = "idle"  # idle | running | stopped | killed | error
        self._target_name: str | None = None
        self._mode: str = PaperTradingMode.LIVE_PUBLIC_DRY_RUN.value
        self._symbol: str = "BTC/USDT"
        self._offline: bool = True
        self._poll_interval_sec: float = 1.0
        self._initial_capital: float = 100.0
        self._kill_config = KillSwitchConfig()

        self._started_at: str | None = None
        self._stopped_at: str | None = None
        self._kill_reason: str | None = None
        self._last_error: str | None = None
        self._consecutive_errors: int = 0

        self._bars_processed: int = 0
        self._orders_submitted: int = 0
        self._equity: float = 100.0
        self._wallet_balance: float = 100.0
        self._peak_equity: float = 100.0
        self._day_start_equity: float = 100.0
        self._day_key: str = ""
        self._position_side: int = 0
        self._position_qty: float = 0.0
        self._entry_price: float = 0.0
        self._last_price: float = 0.0
        self._equity_curve: deque[dict[str, Any]] = deque(maxlen=300)
        self._orders_log: deque[dict[str, Any]] = deque(maxlen=150)

    def _resolve_target(
        self,
        bundle_name: str,
    ) -> tuple[BaseAgent, str, ArenaConfig]:
        if bundle_name in ("_meta_portfolio", "meta_portfolio"):
            meta_dir = self.export_dir / "_meta_portfolio"
            meta_agent, meta_manifest, meta_cfg = load_meta_portfolio(meta_dir)
            return meta_agent, str(meta_manifest.get("symbol", meta_cfg.sim.symbol)), meta_cfg

        clean_name = Path(bundle_name).name
        if not clean_name or clean_name != bundle_name or clean_name.startswith("."):
            raise ValueError(f"Invalid finalist bundle name: {bundle_name!r}")
        exp_root = self.export_dir.resolve()
        candidate = (exp_root / clean_name).resolve()
        if not candidate.is_relative_to(exp_root) or not candidate.is_dir():
            raise FileNotFoundError(f"Finalist bundle not found: {clean_name}")
        agent, manifest, cfg = load_finalist_bundle(candidate)
        return agent, str(manifest.get("symbol", cfg.sim.symbol)), cfg

    def start(
        self,
        *,
        bundle_name: str,
        mode: str = "dry_run",
        symbol: str | None = None,
        initial_capital: float = 100.0,
        offline: bool = True,
        poll_interval_sec: float = 1.0,
        max_drawdown_pct: float = 0.15,
        max_daily_loss_pct: float = 0.08,
        max_consecutive_errors: int = 5,
        api_key: str | None = None,
        api_secret: str | None = None,
    ) -> dict[str, Any]:
        """Start a live background paper-trading session for a finalist or Meta-Portfolio."""
        with self._lock:
            if self._status == "running" and self._thread is not None and self._thread.is_alive():
                raise ValueError("A live paper-trading session is already running; stop it first")

            agent, default_sym, cfg = self._resolve_target(bundle_name)
            eff_symbol = symbol or default_sym
            constraints = resolve_pair_constraints(eff_symbol, cfg.sim)
            connector = create_connector(
                mode=mode,
                symbol=eff_symbol,
                api_key=api_key,
                api_secret=api_secret,
                constraints=constraints,
                initial_capital=float(initial_capital),
                offline=bool(offline),
            )

            self._stop_event.clear()
            self._status = "running"
            self._target_name = bundle_name
            self._mode = str(connector.mode)
            self._symbol = eff_symbol
            self._offline = bool(offline)
            self._poll_interval_sec = max(0.1, float(poll_interval_sec))
            self._initial_capital = float(initial_capital)
            self._kill_config = KillSwitchConfig(
                max_drawdown_pct=max(0.01, min(0.95, float(max_drawdown_pct))),
                max_daily_loss_pct=max(0.01, min(0.95, float(max_daily_loss_pct))),
                max_consecutive_errors=max(1, int(max_consecutive_errors)),
            )
            self._started_at = datetime.now(UTC).isoformat()
            self._stopped_at = None
            self._kill_reason = None
            self._last_error = None
            self._consecutive_errors = 0
            self._bars_processed = 0
            self._orders_submitted = 0
            self._equity = self._initial_capital
            self._wallet_balance = self._initial_capital
            self._peak_equity = self._initial_capital
            self._day_start_equity = self._initial_capital
            self._day_key = datetime.now(UTC).strftime("%Y-%m-%d")
            self._position_side = 0
            self._position_qty = 0.0
            self._entry_price = 0.0
            self._last_price = 0.0
            self._equity_curve.clear()
            self._orders_log.clear()

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(agent, cfg, connector),
                name="evotrade-live-paper",
                daemon=True,
            )
            self._thread.start()
            return self.get_status()

    def stop(self) -> dict[str, Any]:
        """Gracefully stop the active live paper-trading loop."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with self._lock:
            if self._status == "running":
                self._status = "stopped"
                self._stopped_at = datetime.now(UTC).isoformat()
            self._thread = None
            return self.get_status()

    def _trigger_kill_switch(
        self,
        reason: str,
        engine: SimulatorEngine,
        connector: CCXTConnector,
    ) -> None:
        with self._lock:
            self._status = "killed"
            self._kill_reason = reason
            self._stopped_at = datetime.now(UTC).isoformat()
            self._stop_event.set()
            if engine.state.position_side != PositionSide.FLAT and engine.state.position_qty > 0.0:
                close_side = "sell" if engine.state.position_side == PositionSide.LONG else "buy"
                qty = engine.constraints.round_qty(engine.state.position_qty)
                if qty >= engine.constraints.step_size:
                    try:
                        connector.place_order(
                            symbol=self._symbol,
                            side=close_side,
                            order_type="market",
                            qty=qty,
                            params={"reduceOnly": True},
                        )
                        self._orders_submitted += 1
                        self._orders_log.append(
                            {
                                "timestamp": datetime.now(UTC).isoformat(),
                                "event_type": "kill_switch_flatten",
                                "side": close_side,
                                "qty": qty,
                                "price": self._last_price,
                                "realized_pnl": 0.0,
                            }
                        )
                    except Exception:
                        pass

        if self.notifier is not None:
            self.notifier.send(
                event="kill_switch",
                title=f"Kill-Switch attivato su {self._target_name}",
                message=f"Motivo: {reason} | Equity: {self._equity:.2f} USDT ({self._symbol})",
                details={"reason": reason, "equity": self._equity, "symbol": self._symbol},
            )

    def _check_kill_switch(self, equity: float, peak: float, day_start: float) -> str | None:
        if not math.isfinite(equity) or equity <= 0.0:
            return "equity_depleted"
        if peak > 0.0:
            dd = (peak - equity) / peak
            if dd >= self._kill_config.max_drawdown_pct:
                lim = self._kill_config.max_drawdown_pct * 100
                return f"max_drawdown_breached ({dd * 100:.2f}% >= {lim:.1f}%)"
        if day_start > 0.0:
            daily_loss = (day_start - equity) / day_start
            if daily_loss >= self._kill_config.max_daily_loss_pct:
                lim_d = self._kill_config.max_daily_loss_pct * 100
                return f"max_daily_loss_breached ({daily_loss * 100:.2f}% >= {lim_d:.1f}%)"
        return None

    def _run_loop(
        self,
        agent: BaseAgent,
        cfg: ArenaConfig,
        connector: CCXTConnector,
    ) -> None:
        constraints = resolve_pair_constraints(self._symbol, cfg.sim)
        eff_cap = max(cfg.features.ring_buffer_capacity, agent.required_window + 32)
        feat_cfg = cfg.features.model_copy(update={"ring_buffer_capacity": eff_cap})
        pipeline = FeaturePipeline.from_config(feat_cfg, device="cpu")
        micro = MicrostructureConfig.from_sim_config(cfg.sim, atr_period=feat_cfg.atr_period)
        engine = SimulatorEngine(
            constraints=constraints,
            initial_capital=self._initial_capital,
            max_leverage=cfg.sim.max_leverage,
            micro_config=micro,
        )

        # Build initial candle stream (offline fixture cursor OR live CCXT polling)
        offline_candles: list[Candle1m] = []
        offline_cursor = 0
        if self._offline:
            df = load_offline_fixture(self._symbol, fmt="parquet")
            for row in df.itertuples(index=False):
                o, h, lo, c = float(row.open), float(row.high), float(row.low), float(row.close)
                offline_candles.append(
                    Candle1m(
                        ts_ms=int(row.ts_ms),
                        open=o,
                        high=max(h, o, c),
                        low=min(lo, o, c),
                        close=c,
                        volume=max(0.0, float(row.volume)),
                    )
                )
        else:
            connector.connect()

        # Warmup phase
        warmup_len = max(agent.required_window + 8, 40)
        init_bars: list[Candle1m]
        if self._offline:
            init_bars = offline_candles[:warmup_len]
            offline_cursor = len(init_bars)
        else:
            rows = connector.fetch_ohlcv(symbol=self._symbol, timeframe="1m", limit=warmup_len + 5)
            init_bars = [
                Candle1m(
                    ts_ms=int(r[0]),
                    open=float(r[1]),
                    high=max(float(r[2]), float(r[1]), float(r[4])),
                    low=min(float(r[3]), float(r[1]), float(r[4])),
                    close=float(r[4]),
                    volume=max(0.0, float(r[5]) if len(r) > 5 else 0.0),
                )
                for r in rows
            ]

        if len(init_bars) < 2:
            with self._lock:
                self._status = "error"
                self._last_error = "Insufficient candles for warmup"
                self._stopped_at = datetime.now(UTC).isoformat()
            return

        buf_idx, _ = pipeline.push_candle(
            init_bars[0],
            symbol=self._symbol,
            source_mode="historical",
            funding_interval_ms=constraints.funding_interval_ms,
        )
        engine.seed_volatility(init_bars[0])
        flat_dec = AgentDecision(direction=PositionSide.FLAT, size_pct=0.0)
        prev_candle = init_bars[0]
        step_idx = 0
        for next_c in init_bars[1:]:
            step_idx += 1
            engine.step(
                decision=flat_dec,
                timing_genes=agent.timing_genes,
                prev_close=prev_candle.close,
                candle_next=next_c,
                step_idx=step_idx,
                bot_id=agent.bot_id,
            )
            buf_idx, _ = pipeline.push_candle(
                next_c,
                symbol=self._symbol,
                source_mode="historical",
                funding_interval_ms=constraints.funding_interval_ms,
            )
            prev_candle = next_c

        last_ts = prev_candle.ts_ms

        while not self._stop_event.is_set():
            try:
                next_bar: Candle1m | None = None
                if self._offline:
                    if offline_cursor >= len(offline_candles):
                        offline_cursor = warmup_len
                    raw_c = offline_candles[offline_cursor]
                    offline_cursor += 1
                    next_bar = Candle1m(
                        ts_ms=last_ts + 60_000,
                        open=raw_c.open,
                        high=raw_c.high,
                        low=raw_c.low,
                        close=raw_c.close,
                        volume=raw_c.volume,
                    )
                else:
                    rows = connector.fetch_ohlcv(symbol=self._symbol, timeframe="1m", limit=3)
                    now_ms = int(time.time() * 1000)
                    for r in rows:
                        bar_ts = int(r[0])
                        if bar_ts > last_ts and (bar_ts + 60_000) <= now_ms:
                            o, h, lo, c = float(r[1]), float(r[2]), float(r[3]), float(r[4])
                            next_bar = Candle1m(
                                ts_ms=bar_ts,
                                open=o,
                                high=max(h, o, c),
                                low=min(lo, o, c),
                                close=c,
                                volume=max(0.0, float(r[5]) if len(r) > 5 else 0.0),
                            )
                            break

                if next_bar is not None:
                    causal_atr = engine.causal_atr if engine.causal_atr > 0.0 else pipeline.atr
                    agent_state = encode_agent_state(
                        account=engine.state,
                        timing=agent.timing_genes,
                        current_price=prev_candle.close,
                        causal_atr=causal_atr,
                        eps=feat_cfg.eps,
                    )
                    mkt_win = pipeline.get_causal_numpy(buf_idx, agent.required_window)
                    decision = agent.decide(mkt_win, agent_state, constraints)

                    step_idx += 1
                    report = engine.step(
                        decision=decision,
                        timing_genes=agent.timing_genes,
                        prev_close=prev_candle.close,
                        candle_next=next_bar,
                        step_idx=step_idx,
                        bot_id=agent.bot_id,
                    )

                    # Mirror orders to connector & record order log
                    for ev in report.events:
                        if ev.event_type in ("open", "close", "sl", "tp", "liquidation"):
                            qty = constraints.round_qty(ev.qty)
                            if qty >= constraints.step_size:
                                is_close = ev.event_type != "open"
                                side_str = (
                                    ("sell" if ev.side == PositionSide.LONG else "buy")
                                    if is_close
                                    else ("buy" if ev.side == PositionSide.LONG else "sell")
                                )
                                otype = (
                                    "limit"
                                    if ev.order_type == OrderType.LIMIT and ev.is_maker
                                    else "market"
                                )
                                limit_px = (
                                    constraints.round_price(ev.price)
                                    if otype == "limit"
                                    else None
                                )
                                if otype == "limit" and (
                                    limit_px is None
                                    or not constraints.is_valid_order(qty, limit_px)
                                ):
                                    otype = "market"
                                    limit_px = None
                                connector.place_order(
                                    symbol=self._symbol,
                                    side=side_str,
                                    order_type=otype,
                                    qty=qty,
                                    price=limit_px,
                                    params={"reduceOnly": True} if is_close else None,
                                )
                                with self._lock:
                                    self._orders_submitted += 1
                                    self._orders_log.append(
                                        {
                                            "timestamp": datetime.now(UTC).isoformat(),
                                            "step_idx": step_idx,
                                            "event_type": ev.event_type,
                                            "side": side_str,
                                            "qty": qty,
                                            "price": round(float(ev.price), 4),
                                            "realized_pnl": round(float(ev.realized_pnl), 4),
                                            "return_pct": round(float(ev.return_pct), 6),
                                        }
                                    )

                    buf_idx, _ = pipeline.push_candle(
                        next_bar,
                        symbol=self._symbol,
                        source_mode="historical",
                        funding_interval_ms=constraints.funding_interval_ms,
                    )
                    prev_candle = next_bar
                    last_ts = next_bar.ts_ms

                    today = datetime.now(UTC).strftime("%Y-%m-%d")
                    with self._lock:
                        self._consecutive_errors = 0
                        self._bars_processed += 1
                        self._equity = float(engine.state.equity)
                        self._wallet_balance = float(engine.state.wallet_balance)
                        if self._equity > self._peak_equity:
                            self._peak_equity = self._equity
                        if today != self._day_key:
                            self._day_key = today
                            self._day_start_equity = self._equity
                        self._position_side = int(engine.state.position_side)
                        self._position_qty = float(engine.state.position_qty)
                        self._entry_price = float(engine.state.entry_price)
                        self._last_price = float(next_bar.close)
                        self._equity_curve.append(
                            {
                                "ts_ms": int(next_bar.ts_ms),
                                "equity": round(self._equity, 4),
                                "price": round(self._last_price, 4),
                            }
                        )
                        ks_reason = self._check_kill_switch(
                            self._equity, self._peak_equity, self._day_start_equity
                        )

                    if ks_reason is not None:
                        self._trigger_kill_switch(ks_reason, engine, connector)
                        return

            except Exception as exc:
                with self._lock:
                    self._consecutive_errors += 1
                    self._last_error = str(exc)
                    too_many = self._consecutive_errors >= self._kill_config.max_consecutive_errors
                if too_many:
                    self._trigger_kill_switch(
                        f"max_consecutive_errors ({self._consecutive_errors}): {exc}",
                        engine,
                        connector,
                    )
                    return

            self._stop_event.wait(self._poll_interval_sec)

    def get_status(self) -> dict[str, Any]:
        """Return full JSON-serializable live paper-trading status."""
        with self._lock:
            dd = (
                max(0.0, (self._peak_equity - self._equity) / self._peak_equity)
                if self._peak_equity > 0.0
                else 0.0
            )
            daily_pnl_pct = (
                (self._equity - self._day_start_equity) / self._day_start_equity
                if self._day_start_equity > 0.0
                else 0.0
            )
            return {
                "status": self._status,
                "target_name": self._target_name,
                "mode": self._mode,
                "symbol": self._symbol,
                "offline": self._offline,
                "poll_interval_sec": self._poll_interval_sec,
                "started_at": self._started_at,
                "stopped_at": self._stopped_at,
                "kill_reason": self._kill_reason,
                "last_error": self._last_error,
                "bars_processed": self._bars_processed,
                "orders_submitted": self._orders_submitted,
                "initial_capital": round(self._initial_capital, 4),
                "equity": round(self._equity, 4),
                "wallet_balance": round(self._wallet_balance, 4),
                "peak_equity": round(self._peak_equity, 4),
                "drawdown_pct": round(dd, 6),
                "daily_pnl_pct": round(daily_pnl_pct, 6),
                "position_side": self._position_side,
                "position_qty": round(self._position_qty, 6),
                "entry_price": round(self._entry_price, 4),
                "last_price": round(self._last_price, 4),
                "kill_switch": {
                    "max_drawdown_pct": self._kill_config.max_drawdown_pct,
                    "max_daily_loss_pct": self._kill_config.max_daily_loss_pct,
                    "max_consecutive_errors": self._kill_config.max_consecutive_errors,
                },
                "equity_curve": copy.deepcopy(list(self._equity_curve)),
                "orders_log": copy.deepcopy(list(self._orders_log)[-50:]),
            }


__all__ = ["KillSwitchConfig", "LivePaperTradingManager"]
