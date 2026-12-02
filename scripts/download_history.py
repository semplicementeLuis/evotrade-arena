#!/usr/bin/env python3
"""Download multi-month real 1m OHLCV + 8h funding history from CCXT into local Parquet cache."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evotrade.data.cache import cache_path, read_cache, upsert_cache  # noqa: E402
from evotrade.data.ccxt_loader import CCXTHistoricalLoader  # noqa: E402

_MS_PER_MIN = 60_000
_MS_PER_DAY = 86_400_000


def _fmt_ts(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for scripts/download_history.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Download real historical 1m OHLCV candles and 8h funding rates from Binance "
            "(public API, no API key required) into EvoTrade Arena's local Parquet cache."
        )
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="BTC/USDT,ETH/USDT,SOL/USDT",
        help="Comma-separated trading pairs (default: BTC/USDT,ETH/USDT,SOL/USDT).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=90,
        help="Number of trailing days of 1m history to download (default: 90).",
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=7,
        help="Days per incremental download/checkpoint chunk (default: 7).",
    )
    parser.add_argument(
        "--exchange",
        choices=["binanceusdm", "binance"],
        default="binanceusdm",
        help="CCXT exchange ID (default: binanceusdm for USDT-M perpetuals + funding).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache"),
        help="Local cache directory (default: data/cache).",
    )
    parser.add_argument(
        "--format",
        choices=["parquet", "feather"],
        default="parquet",
        help="Cache storage format (default: parquet).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if existing cache already covers the requested time range.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print final summary as JSON.",
    )
    return parser


def download_symbol_history(
    *,
    symbol: str,
    days: int,
    chunk_days: int = 7,
    exchange_id: Literal["binanceusdm", "binance"] = "binanceusdm",
    cache_dir: Path | str = Path("data/cache"),
    cache_format: Literal["parquet", "feather"] = "parquet",
    force: bool = False,
    now_ms: int | None = None,
    exchange_client: Any | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Incrementally download and persist `days` of real 1m bars + 8h funding for one symbol."""
    eff_days = max(1, int(days))
    eff_chunk = max(1, int(chunk_days))
    eff_now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    end_ms = ((eff_now // _MS_PER_MIN) - 1) * _MS_PER_MIN
    start_ms = end_ms - eff_days * _MS_PER_DAY

    c_path = cache_path(cache_dir, exchange_id, symbol, timeframe="1m", fmt=cache_format)
    loader = CCXTHistoricalLoader(
        exchange_id=exchange_id,
        cache_dir=cache_dir,
        cache_format=cache_format,
        offline_fallback=False,
        exchange_client=exchange_client,
    )

    existing_min: int | None = None
    existing_max: int | None = None
    existing_rows = 0
    if c_path.is_file() and not force:
        try:
            existing_df = read_cache(c_path, interval_ms=_MS_PER_MIN)
            if not existing_df.empty:
                existing_min = int(existing_df["ts_ms"].iloc[0])
                existing_max = int(existing_df["ts_ms"].iloc[-1])
                existing_rows = len(existing_df)
        except Exception:
            existing_min = None
            existing_max = None

    if not quiet:
        print(
            f"\n[{symbol}] Target: {eff_days} giorni ({_fmt_ts(start_ms)} -> {_fmt_ts(end_ms)}) | "
            f"cache esistente: {existing_rows:,} barre"
        )

    chunk_ms = eff_chunk * _MS_PER_DAY
    cursor = start_ms
    total_chunks = max(1, (end_ms - start_ms + chunk_ms - 1) // chunk_ms)
    chunk_idx = 0
    fetched_bars = 0
    funding_applied = 0
    t0 = time.perf_counter()

    while cursor < end_ms:
        chunk_idx += 1
        chunk_end = min(end_ms, cursor + chunk_ms - _MS_PER_MIN)

        # Skip chunks already completely covered in local cache
        if (
            not force
            and existing_min is not None
            and existing_max is not None
            and existing_min <= cursor
            and existing_max >= chunk_end
        ):
            if not quiet:
                print(
                    f"  [{symbol}] Chunk {chunk_idx}/{total_chunks}: già in cache "
                    f"({_fmt_ts(cursor)} -> {_fmt_ts(chunk_end)})"
                )
            cursor = chunk_end + _MS_PER_MIN
            continue

        df_chunk = loader.fetch_ohlcv_range(
            symbol=symbol,
            timeframe="1m",
            start_ms=cursor,
            end_ms=chunk_end,
            now_ms=eff_now,
        )
        if not df_chunk.empty:
            funding_map = loader.fetch_funding_rates(symbol, cursor, chunk_end)
            if funding_map:
                for b_ts, rate in funding_map.items():
                    mask = df_chunk["ts_ms"] == b_ts
                    if mask.any():
                        df_chunk.loc[mask, "funding_rate"] = rate
                        funding_applied += 1
            merged = upsert_cache(c_path, df_chunk, interval_ms=_MS_PER_MIN)
            fetched_bars += len(df_chunk)
            existing_rows = len(merged)
            existing_min = int(merged["ts_ms"].iloc[0])
            existing_max = int(merged["ts_ms"].iloc[-1])

        if not quiet:
            elapsed = max(0.01, time.perf_counter() - t0)
            pct = (chunk_idx / total_chunks) * 100.0
            print(
                f"  [{symbol}] Chunk {chunk_idx}/{total_chunks} ({pct:5.1f}%) | "
                f"+{len(df_chunk):,} barre | totale cache: {existing_rows:,} | "
                f"elapsed: {elapsed:.1f}s"
            )
        cursor = chunk_end + _MS_PER_MIN

    size_bytes = c_path.stat().st_size if c_path.is_file() else 0
    return {
        "symbol": symbol,
        "exchange": exchange_id,
        "cache_path": str(c_path),
        "total_bars": existing_rows,
        "fetched_bars": fetched_bars,
        "funding_points_applied": funding_applied,
        "start_ts_ms": existing_min,
        "end_ts_ms": existing_max,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scripts/download_history.py."""
    parser = build_parser()
    args = parser.parse_args(argv)
    symbols = [s.strip() for s in str(args.symbols).split(",") if s.strip()]
    if not symbols:
        print("Error: at least one symbol must be provided.", file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []
    for sym in symbols:
        res = download_symbol_history(
            symbol=sym,
            days=int(args.days),
            chunk_days=int(args.chunk_days),
            exchange_id=args.exchange,
            cache_dir=args.cache_dir,
            cache_format=args.format,
            force=bool(args.force),
            quiet=bool(args.json),
        )
        results.append(res)

    if args.json:
        print(json.dumps({"results": results}, indent=2))
    else:
        print("\nDownload storico reale completato:")
        for r in results:
            print(
                f"  - {r['symbol']}: {r['total_bars']:,} barre 1m ({r['size_mb']:.2f} MB) "
                f"-> {r['cache_path']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
