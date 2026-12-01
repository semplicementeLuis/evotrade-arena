"""CCXT paper-trading connectors for dry_run, Binance Testnet/Demo, and Bybit Demo/Testnet."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

import ccxt

from evotrade.core.types import PairConstraints, PaperTradingMode
from evotrade.data.cache import load_offline_fixture
from evotrade.data.ccxt_loader import to_ccxt_symbol
from evotrade.sim.constraints import resolve_pair_constraints


@dataclass(slots=True)
class CCXTConnector:
    """Unified CCXT connector enforcing strict sandbox/demo routing & PairConstraints."""

    mode: PaperTradingMode | str = PaperTradingMode.LIVE_PUBLIC_DRY_RUN
    symbol: str = "BTC/USDT"
    api_key: str | None = None
    api_secret: str | None = None
    constraints: PairConstraints | None = None
    initial_capital: float = 100.0
    exchange_client: Any | None = None
    offline: bool = False
    _connected: bool = field(default=False, init=False, repr=False)
    _dry_run_balance: float = field(default=100.0, init=False, repr=False)
    _dry_run_orders: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.mode = self._parse_mode(self.mode)
        self.constraints = (
            self.constraints
            if self.constraints is not None
            else resolve_pair_constraints(self.symbol)
        )
        self._dry_run_balance = float(self.initial_capital)

    @staticmethod
    def _parse_mode(mode: PaperTradingMode | str) -> PaperTradingMode:
        if isinstance(mode, PaperTradingMode):
            return mode
        try:
            return PaperTradingMode(str(mode))
        except ValueError as exc:
            valid = ", ".join(m.value for m in PaperTradingMode)
            raise ValueError(
                f"Unsupported paper trading mode {mode!r}; expected one of: {valid}"
            ) from exc

    @property
    def exchange_id(self) -> str:
        if self.mode in (PaperTradingMode.BYBIT_DEMO, PaperTradingMode.BYBIT_TESTNET):
            return "bybit"
        return "binanceusdm"

    @property
    def is_dry_run(self) -> bool:
        return self.mode == PaperTradingMode.LIVE_PUBLIC_DRY_RUN

    def _resolve_credentials(self) -> tuple[str | None, str | None]:
        if self.is_dry_run:
            return None, None
        key = self.api_key or os.environ.get("EVOTRADE_API_KEY")
        secret = self.api_secret or os.environ.get("EVOTRADE_API_SECRET")
        return key, secret

    def connect(self) -> Any:
        """Instantiate and configure the underlying CCXT client (idempotent)."""
        if self._connected:
            return self.exchange_client

        if self.offline and self.is_dry_run:
            self._connected = True
            return None

        if self.exchange_client is None:
            cls = getattr(ccxt, self.exchange_id)
            params: dict[str, Any] = {
                "enableRateLimit": True,
                "options": {
                    "defaultType": "future" if self.exchange_id == "binanceusdm" else "linear",
                },
            }
            key, secret = self._resolve_credentials()
            if not self.is_dry_run and key and secret:
                params["apiKey"] = key
                params["secret"] = secret
            self.exchange_client = cls(params)

        ex = self.exchange_client
        # Mutual exclusion: strictly enable ONLY sandbox OR demo depending on mode.
        if self.mode in (PaperTradingMode.BINANCE_TESTNET, PaperTradingMode.BYBIT_TESTNET):
            ex.set_sandbox_mode(True)
        elif self.mode in (PaperTradingMode.BINANCE_DEMO, PaperTradingMode.BYBIT_DEMO):
            ex.enable_demo_trading(True)

        self._connected = True
        return ex

    def _resolve_ccxt_symbol(self, symbol: str | None) -> str:
        sym = symbol or self.symbol
        ex = self.exchange_client
        markets = getattr(ex, "markets", None)
        if isinstance(markets, dict):
            if sym in markets:
                return sym
            mapped = to_ccxt_symbol(sym, self.exchange_id)
            if mapped in markets:
                return mapped
        return to_ccxt_symbol(sym, self.exchange_id) if self.exchange_id == "binanceusdm" else sym

    def fetch_ohlcv(
        self,
        symbol: str | None = None,
        timeframe: str = "1m",
        since: int | None = None,
        limit: int = 100,
    ) -> list[list[float]]:
        """Fetch public OHLCV bars (from offline fixture if offline dry_run, else CCXT)."""
        eff_sym = symbol or self.symbol
        if self.offline and self.is_dry_run:
            df = load_offline_fixture(eff_sym, fmt="parquet")
            tail = df.tail(max(1, int(limit)))
            return [
                [
                    int(row.ts_ms),
                    float(row.open),
                    float(row.high),
                    float(row.low),
                    float(row.close),
                    float(row.volume),
                ]
                for row in tail.itertuples(index=False)
            ]

        ex = self.connect()
        ccxt_sym = self._resolve_ccxt_symbol(eff_sym)
        rows: list[list[float]] = ex.fetch_ohlcv(
            ccxt_sym,
            timeframe=timeframe,
            since=since,
            limit=int(limit),
        )
        return rows

    def fetch_balance(self) -> dict[str, Any]:
        """Return account balance mapping."""
        if self.is_dry_run:
            bal = self._dry_run_balance
            return {
                "USDT": {"free": bal, "used": 0.0, "total": bal},
                "free": {"USDT": bal},
                "total": {"USDT": bal},
            }
        ex = self.connect()
        res: dict[str, Any] = ex.fetch_balance()
        return res

    def fetch_balance_usdt(self) -> float:
        """Return free USDT balance."""
        bal = self.fetch_balance()
        usdt = bal.get("USDT")
        if isinstance(usdt, dict) and "free" in usdt:
            return float(usdt["free"])
        free_map = bal.get("free")
        if isinstance(free_map, dict) and "USDT" in free_map:
            return float(free_map["USDT"])
        return 0.0

    def place_order(
        self,
        symbol: str | None = None,
        side: str = "buy",
        order_type: str = "market",
        qty: float | None = None,
        price: float | None = None,
        params: dict[str, Any] | None = None,
        *,
        amount: float | None = None,
    ) -> dict[str, Any]:
        """Validate quantity/constraints and place either simulated (dry_run) or CCXT order."""
        eff_symbol = symbol or self.symbol
        raw_qty = qty if qty is not None else amount
        if raw_qty is None or not math.isfinite(float(raw_qty)) or float(raw_qty) <= 0.0:
            raise ValueError(f"Order quantity must be finite and > 0, got {raw_qty!r}")

        side_norm = str(side).lower()
        if side_norm not in ("buy", "sell"):
            raise ValueError(f"Order side must be 'buy' or 'sell', got {side!r}")

        otype_norm = str(order_type).lower()
        if otype_norm not in ("market", "limit"):
            raise ValueError(f"Order type must be 'market' or 'limit', got {order_type!r}")

        constraints = (
            self.constraints
            if self.constraints is not None and self.constraints.symbol == eff_symbol
            else resolve_pair_constraints(eff_symbol)
        )
        rounded_qty = constraints.round_qty(float(raw_qty))
        if rounded_qty < constraints.step_size:
            raise ValueError(
                f"Rounded qty {rounded_qty} is below step_size {constraints.step_size} "
                f"for {eff_symbol}"
            )

        rounded_price: float | None = None
        if price is not None:
            p_val = float(price)
            if not math.isfinite(p_val) or p_val <= 0.0:
                raise ValueError(f"Order price must be finite and > 0, got {price!r}")
            rounded_price = constraints.round_price(p_val)
            if not constraints.is_valid_order(rounded_qty, rounded_price):
                raise ValueError(
                    f"Order notional {rounded_qty * rounded_price:.4f} < min_notional "
                    f"{constraints.min_notional}"
                )

        if self.is_dry_run:
            order = {
                "id": f"dry_{len(self._dry_run_orders) + 1}",
                "symbol": eff_symbol,
                "type": otype_norm,
                "side": side_norm,
                "amount": rounded_qty,
                "price": rounded_price,
                "status": "closed" if otype_norm == "market" else "open",
                "mode": str(self.mode),
                "timestamp": int(time.time() * 1000),
                "params": dict(params or {}),
            }
            self._dry_run_orders.append(order)
            return order

        ex = self.connect()
        ccxt_sym = self._resolve_ccxt_symbol(eff_symbol)
        res: dict[str, Any] = ex.create_order(
            ccxt_sym,
            otype_norm,
            side_norm,
            rounded_qty,
            rounded_price,
            params or {},
        )
        return res


def create_connector(
    mode: PaperTradingMode | str = PaperTradingMode.LIVE_PUBLIC_DRY_RUN,
    symbol: str = "BTC/USDT",
    api_key: str | None = None,
    api_secret: str | None = None,
    constraints: PairConstraints | None = None,
    initial_capital: float = 100.0,
    exchange_client: Any | None = None,
    offline: bool = False,
) -> CCXTConnector:
    """Create a configured CCXTConnector for the requested paper-trading mode."""
    return CCXTConnector(
        mode=mode,
        symbol=symbol,
        api_key=api_key,
        api_secret=api_secret,
        constraints=constraints,
        initial_capital=initial_capital,
        exchange_client=exchange_client,
        offline=offline,
    )


build_connector = create_connector


__all__ = [
    "CCXTConnector",
    "build_connector",
    "create_connector",
]
