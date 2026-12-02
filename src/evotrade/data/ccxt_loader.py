"""CCXT public historical OHLCV + funding loader with local cache & offline fallback."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

import ccxt
import pandas as pd

from evotrade.data.cache import (
    cache_path,
    load_offline_fixture,
    read_cache,
    upsert_cache,
    validate_ohlcv_df,
)
from evotrade.data.timeframe_utils import NATIVE_TIMEFRAME_MS

logger = logging.getLogger(__name__)

_TIMEFRAME_MS: dict[str, int] = dict(NATIVE_TIMEFRAME_MS)
_FUNDING_INTERVAL_MS = 28_800_000


def to_ccxt_symbol(symbol: str, exchange_id: str) -> str:
    """Map canonical symbol ('BTC/USDT') to CCXT market symbol."""
    if exchange_id == "binanceusdm" and ":" not in symbol and symbol.endswith("/USDT"):
        return f"{symbol}:USDT"
    return symbol


class CCXTHistoricalLoader:
    """Public CCXT OHLCV & funding downloader with Parquet/Feather cache and offline fallback."""

    def __init__(
        self,
        exchange_id: Literal["binanceusdm", "binance"] = "binanceusdm",
        cache_dir: Path | str = Path("data/cache"),
        fixtures_dir: Path | str | None = None,
        cache_format: Literal["parquet", "feather"] = "parquet",
        offline_fallback: bool = False,
        max_retries: int = 3,
        exchange_client: Any | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.exchange_id = exchange_id
        self.cache_dir = Path(cache_dir)
        self.fixtures_dir = Path(fixtures_dir) if fixtures_dir is not None else None
        self.cache_format: Literal["parquet", "feather"] = cache_format
        self.offline_fallback = offline_fallback
        self.max_retries = max(1, int(max_retries))
        self._exchange = exchange_client
        self._sleep = sleep_fn

    def _get_exchange(self) -> Any:
        if self._exchange is None:
            cls = getattr(ccxt, self.exchange_id)
            default_type = "future" if self.exchange_id == "binanceusdm" else "spot"
            self._exchange = cls(
                {
                    "enableRateLimit": True,
                    "options": {"defaultType": default_type},
                }
            )
        return self._exchange

    def _call_with_retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return fn(*args, **kwargs)
            except (ccxt.RateLimitExceeded, ccxt.NetworkError, ccxt.RequestTimeout) as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    raise
                self._sleep(0.5 * (2**attempt))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Unexpected retry exit")

    def fetch_earliest_timestamp(
        self,
        symbol: str,
        timeframe: str = "1h",
    ) -> int | None:
        """Query the exchange for the earliest available candle timestamp of `symbol`."""
        exchange = self._get_exchange()
        ccxt_sym = to_ccxt_symbol(symbol, self.exchange_id)
        batch = self._call_with_retry(
            exchange.fetch_ohlcv,
            ccxt_sym,
            timeframe=timeframe,
            since=0,
            limit=1,
        )
        if not batch:
            return None
        return int(batch[0][0])

    def fetch_ohlcv_range(
        self,
        symbol: str,
        timeframe: str = "1m",
        start_ms: int = 0,
        end_ms: int = 0,
        limit_per_call: int = 1000,
        now_ms: int | None = None,
    ) -> pd.DataFrame:
        """Paginate public OHLCV bars in [start_ms, end_ms], dropping incomplete live candles."""
        if timeframe not in _TIMEFRAME_MS:
            raise ValueError(
                f"Unsupported CCXT timeframe {timeframe!r}; expected one of {sorted(_TIMEFRAME_MS)}"
            )
        interval_ms = _TIMEFRAME_MS[timeframe]
        exchange = self._get_exchange()
        ccxt_sym = to_ccxt_symbol(symbol, self.exchange_id)
        cutoff_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)

        rows: list[list[float]] = []
        cursor = int(start_ms)
        while cursor <= end_ms:
            batch = self._call_with_retry(
                exchange.fetch_ohlcv,
                ccxt_sym,
                timeframe=timeframe,
                since=cursor,
                limit=limit_per_call,
            )
            if not batch:
                break

            last_ts = int(batch[-1][0])
            for bar in batch:
                bar_ts = int(bar[0])
                if bar_ts < start_ms or bar_ts > end_ms:
                    continue
                # Drop incomplete in-flight bar
                if bar_ts + interval_ms > cutoff_ms:
                    continue
                rows.append(
                    [
                        bar_ts,
                        float(bar[1]),
                        float(bar[2]),
                        float(bar[3]),
                        float(bar[4]),
                        float(bar[5]),
                    ]
                )

            if last_ts < cursor or last_ts >= end_ms:
                break
            next_cursor = last_ts + interval_ms
            if next_cursor <= cursor:
                break
            cursor = next_cursor

        if not rows:
            empty = pd.DataFrame(
                columns=[
                    "ts_ms",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "funding_rate",
                    "spread_bps",
                ]
            )
            return validate_ohlcv_df(empty, interval_ms=interval_ms)

        df = pd.DataFrame(rows, columns=["ts_ms", "open", "high", "low", "close", "volume"])
        df = df.drop_duplicates(subset=["ts_ms"], keep="last").sort_values("ts_ms")
        df["funding_rate"] = 0.0
        df["spread_bps"] = 2.0
        return validate_ohlcv_df(df, interval_ms=interval_ms)

    def fetch_funding_rates(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        limit_per_call: int = 1000,
    ) -> dict[int, float]:
        """Fetch historical 8h funding rates snapped to exact 28_800_000 ms UTC boundaries."""
        if self.exchange_id != "binanceusdm":
            return {}
        exchange = self._get_exchange()
        if not hasattr(exchange, "fetch_funding_rate_history"):
            return {}

        ccxt_sym = to_ccxt_symbol(symbol, self.exchange_id)
        rates: dict[int, float] = {}
        cursor = int(start_ms)
        while cursor <= end_ms:
            batch = self._call_with_retry(
                exchange.fetch_funding_rate_history,
                ccxt_sym,
                since=cursor,
                limit=limit_per_call,
            )
            if not batch:
                break
            last_raw = int(batch[-1]["timestamp"])
            for entry in batch:
                raw_ts = int(entry["timestamp"])
                b_ts = round(raw_ts / _FUNDING_INTERVAL_MS) * _FUNDING_INTERVAL_MS
                if abs(raw_ts - b_ts) <= 60_000 and start_ms <= b_ts <= end_ms:
                    rates[b_ts] = float(entry["fundingRate"])
            if last_raw < cursor or last_raw >= end_ms:
                break
            next_cursor = last_raw + _FUNDING_INTERVAL_MS
            if next_cursor <= cursor:
                break
            cursor = next_cursor
        return rates

    def _slice_df(
        self,
        df: pd.DataFrame,
        start_ms: int | None,
        end_ms: int | None,
    ) -> pd.DataFrame:
        out = df
        if start_ms is not None:
            out = out[out["ts_ms"] >= start_ms]
        if end_ms is not None:
            out = out[out["ts_ms"] <= end_ms]
        return out.reset_index(drop=True)

    def _cache_covers(
        self,
        df: pd.DataFrame,
        start_ms: int | None,
        end_ms: int | None,
    ) -> bool:
        if df.empty:
            return False
        if start_ms is None and end_ms is None:
            return True
        c_min = int(df["ts_ms"].iloc[0])
        c_max = int(df["ts_ms"].iloc[-1])
        ok_start = start_ms is None or c_min <= start_ms
        ok_end = end_ms is None or c_max >= end_ms
        return ok_start and ok_end

    def load_or_fetch(
        self,
        symbol: str,
        timeframe: str = "1m",
        start_ms: int | None = None,
        end_ms: int | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Load from local cache, optionally fetch live via CCXT, or fall back offline."""
        if timeframe not in _TIMEFRAME_MS:
            raise ValueError(
                f"Unsupported CCXT timeframe {timeframe!r}; expected one of {sorted(_TIMEFRAME_MS)}"
            )
        interval_ms = _TIMEFRAME_MS[timeframe]
        c_path = cache_path(
            self.cache_dir, self.exchange_id, symbol, timeframe=timeframe, fmt=self.cache_format
        )

        cached_df: pd.DataFrame | None = None
        if c_path.exists():
            try:
                cached_df = read_cache(c_path, interval_ms=interval_ms)
                if not force_refresh and self._cache_covers(cached_df, start_ms, end_ms):
                    return self._slice_df(cached_df, start_ms, end_ms)
            except Exception as exc:
                logger.warning("Failed reading local cache %s: %s", c_path, exc)
                cached_df = None

        if self.offline_fallback:
            if cached_df is not None and not cached_df.empty:
                sliced = self._slice_df(cached_df, start_ms, end_ms)
                if not sliced.empty:
                    return sliced
                return cached_df.reset_index(drop=True)
            return load_offline_fixture(
                symbol=symbol, fixtures_dir=self.fixtures_dir, fmt=self.cache_format
            )

        now_ms = int(time.time() * 1000)
        eff_end = now_ms - interval_ms if end_ms is None else int(end_ms)
        eff_start = eff_end - 720 * interval_ms if start_ms is None else int(start_ms)

        try:
            df = self.fetch_ohlcv_range(
                symbol=symbol,
                timeframe=timeframe,
                start_ms=eff_start,
                end_ms=eff_end,
                now_ms=now_ms,
            )
            if not df.empty:
                funding_map = self.fetch_funding_rates(symbol, eff_start, eff_end)
                if funding_map:
                    for b_ts, rate in funding_map.items():
                        mask = df["ts_ms"] == b_ts
                        if mask.any():
                            df.loc[mask, "funding_rate"] = rate
                merged = upsert_cache(c_path, df, interval_ms=interval_ms)
                return self._slice_df(merged, start_ms, end_ms)
        except (ccxt.BaseError, OSError, TimeoutError) as exc:
            logger.warning("CCXT fetch failed for %s (%s); falling back offline", symbol, exc)

        if cached_df is not None and not cached_df.empty:
            sliced = self._slice_df(cached_df, start_ms, end_ms)
            return sliced if not sliced.empty else cached_df.reset_index(drop=True)

        return load_offline_fixture(
            symbol=symbol, fixtures_dir=self.fixtures_dir, fmt=self.cache_format
        )
