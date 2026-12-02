"""Universal timeframe parsing, native CCXT mapping, causal OHLCV resampling, and ETA."""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

_MS_PER_MIN = 60_000
_MS_PER_HOUR = 3_600_000
_MS_PER_DAY = 86_400_000

SUPPORTED_TIMEFRAMES: tuple[str, ...] = (
    "1m",
    "5m",
    "10m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "5h",
    "1d",
)

# Native Binance/CCXT timeframes ordered largest -> smallest for optimal resampling source
_NATIVE_CCXT_TF_MS: tuple[tuple[str, int], ...] = (
    ("1d", _MS_PER_DAY),
    ("12h", 12 * _MS_PER_HOUR),
    ("6h", 6 * _MS_PER_HOUR),
    ("4h", 4 * _MS_PER_HOUR),
    ("2h", 2 * _MS_PER_HOUR),
    ("1h", _MS_PER_HOUR),
    ("30m", 30 * _MS_PER_MIN),
    ("15m", 15 * _MS_PER_MIN),
    ("5m", 5 * _MS_PER_MIN),
    ("1m", _MS_PER_MIN),
)

NATIVE_TIMEFRAME_MS: dict[str, int] = dict(_NATIVE_CCXT_TF_MS)

_TF_RE = re.compile(r"^\s*(\d+)\s*(m|min|h|hr|d|g|gg)\s*$", re.IGNORECASE)


def normalize_timeframe(tf: str) -> str:
    """Normalize aliases like '1min', '1g', '1gg' into canonical strings ('1m', '1d')."""
    m = _TF_RE.match(str(tf))
    if not m:
        raise ValueError(
            f"Unsupported timeframe {tf!r}. Expected format like 1m, 5m, 10m, 15m, 1h, 2h, 5h, 1d."
        )
    qty = int(m.group(1))
    if qty <= 0:
        raise ValueError(f"Timeframe quantity must be > 0, got {tf!r}")
    unit_raw = m.group(2).lower()
    if unit_raw in ("m", "min"):
        return f"{qty}m"
    if unit_raw in ("h", "hr"):
        return f"{qty}h"
    return f"{qty}d"


def parse_timeframe_ms(tf: str) -> int:
    """Convert a timeframe string (e.g. '1m', '10m', '5h', '1d') into milliseconds."""
    canon = normalize_timeframe(tf)
    qty = int(canon[:-1])
    unit = canon[-1]
    if unit == "m":
        return qty * _MS_PER_MIN
    if unit == "h":
        return qty * _MS_PER_HOUR
    return qty * _MS_PER_DAY


def resolve_native_ccxt_timeframe(tf: str) -> tuple[str, int]:
    """Return (native_ccxt_tf, aggregation_factor) for any requested timeframe."""
    target_ms = parse_timeframe_ms(tf)
    for native_tf, native_ms in _NATIVE_CCXT_TF_MS:
        if target_ms >= native_ms and (target_ms % native_ms) == 0:
            return native_tf, target_ms // native_ms
    return "1m", max(1, target_ms // _MS_PER_MIN)


def resample_ohlcv_df(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Causally resample an OHLCV+funding DataFrame to `target_tf` (dropping incomplete tail)."""
    if df.empty:
        return df.copy()

    target_ms = parse_timeframe_ms(target_tf)
    work = df.sort_values("ts_ms").drop_duplicates(subset=["ts_ms"], keep="last").copy()
    if len(work) >= 2:
        diffs = work["ts_ms"].diff().dropna()
        src_ms = int(diffs.median()) if not diffs.empty else _MS_PER_MIN
    else:
        src_ms = _MS_PER_MIN

    if src_ms == target_ms:
        return work.reset_index(drop=True)
    if src_ms > target_ms:
        raise ValueError(
            f"Cannot upsample OHLCV from {src_ms} ms to finer TF {target_tf} ({target_ms} ms)"
        )

    work["_bucket"] = (work["ts_ms"].astype("int64") // target_ms) * target_ms
    funding_agg = (
        ("funding_rate", "sum") if "funding_rate" in work.columns else ("volume", lambda _: 0.0)
    )
    spread_agg = (
        ("spread_bps", "mean") if "spread_bps" in work.columns else ("volume", lambda _: 2.0)
    )
    agg = work.groupby("_bucket", sort=True, as_index=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        funding_rate=funding_agg,
        spread_bps=spread_agg,
    )
    agg = agg.rename(columns={"_bucket": "ts_ms"})
    agg["ts_ms"] = agg["ts_ms"].astype("int64")
    for col in ("open", "high", "low", "close", "volume", "funding_rate", "spread_bps"):
        agg[col] = agg[col].astype("float64")
    # Enforce OHLC bounding invariants
    agg["high"] = agg[["high", "open", "close"]].max(axis=1)
    agg["low"] = agg[["low", "open", "close"]].min(axis=1)
    return agg[
        ["ts_ms", "open", "high", "low", "close", "volume", "funding_rate", "spread_bps"]
    ].reset_index(drop=True)


def _format_human_seconds(seconds: float) -> str:
    s = max(0.0, float(seconds))
    if s < 1.0:
        return "< 1s"
    if s < 60.0:
        return f"~{round(s)}s"
    if s < 3600.0:
        mins = int(s // 60)
        rem = round(s % 60)
        return f"~{mins}m {rem}s" if rem > 0 else f"~{mins}m"
    hrs = int(s // 3600)
    mins = round((s % 3600) / 60)
    return f"~{hrs}h {mins}m"


def estimate_round_duration(
    period_days: float,
    timeframe: str,
    *,
    steps_per_sec: float = 20.0,
    turbo_steps_per_sec: float = 120.0,
    turbo: bool = True,
) -> dict[str, Any]:
    """Estimate round bar count, runtime duration, and UX warnings for a period/timeframe pair."""
    bar_ms = parse_timeframe_ms(timeframe)
    eff_days = max(0.25, float(period_days))
    round_bars = max(1, int(math.floor((eff_days * _MS_PER_DAY) / bar_ms)))
    rate = max(0.5, float(turbo_steps_per_sec if turbo else steps_per_sec))
    est_sec = round_bars / rate

    warnings: list[str] = []
    if round_bars < 60:
        warnings.append(
            f"Solo {round_bars} candele per round: troppo poche per valutare bene i bot "
            "(consigliate >= 120 candele; aumenta i giorni o riduci il timeframe)."
        )
    elif round_bars > 25_000:
        warnings.append(
            f"{round_bars:,} candele per round: valuta un timeframe più ampio (es. 15m, 1h o 4h) "
            "per completare più round evolutivi rapidamente."
        )

    return {
        "timeframe": normalize_timeframe(timeframe),
        "bar_interval_ms": bar_ms,
        "period_days": eff_days,
        "round_bars": round_bars,
        "bars_per_round": round_bars,
        "steps_per_sec": round(rate, 2),
        "assumed_steps_per_sec": round(rate, 2),
        "estimated_seconds": round(est_sec, 2),
        "estimated_human": _format_human_seconds(est_sec),
        "turbo": bool(turbo),
        "warnings": warnings,
    }


__all__ = [
    "NATIVE_TIMEFRAME_MS",
    "SUPPORTED_TIMEFRAMES",
    "estimate_round_duration",
    "normalize_timeframe",
    "parse_timeframe_ms",
    "resample_ohlcv_df",
    "resolve_native_ccxt_timeframe",
]
