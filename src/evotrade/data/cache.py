"""PyArrow Parquet/Feather OHLCV cache, schema validation, and offline fixtures."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as pa_feather
import pyarrow.parquet as pa_parquet

from evotrade.core.config import SyntheticParamsConfig
from evotrade.core.types import Candle1m

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ts_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "funding_rate",
    "spread_bps",
)

CANDLE_ARROW_SCHEMA = pa.schema(
    [
        pa.field("ts_ms", pa.int64(), nullable=False),
        pa.field("open", pa.float64(), nullable=False),
        pa.field("high", pa.float64(), nullable=False),
        pa.field("low", pa.float64(), nullable=False),
        pa.field("close", pa.float64(), nullable=False),
        pa.field("volume", pa.float64(), nullable=False),
        pa.field("funding_rate", pa.float64(), nullable=False),
        pa.field("spread_bps", pa.float64(), nullable=False),
    ]
)

_FIXTURE_SEEDS: dict[str, int] = {
    "BTC/USDT": 1042,
    "ETH/USDT": 2042,
    "SOL/USDT": 3042,
}
_DEFAULT_FIXTURE_START_TS_MS = 1_736_917_200_000  # 2025-01-15T05:00:00Z (crosses 08:00Z & 16:00Z)
_DEFAULT_FIXTURE_BARS = 720


class CacheSchemaError(ValueError):
    """Raised when cached or loaded OHLCV data violates canonical invariants."""


def _default_fixtures_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "fixtures"


def validate_ohlcv_df(
    df: pd.DataFrame,
    interval_ms: int = 60_000,
    fill_optional: bool = False,
    require_contiguous: bool = False,
) -> pd.DataFrame:
    """Validate and normalize an OHLCV DataFrame against canonical schema and invariants."""
    if not isinstance(df, pd.DataFrame):
        raise CacheSchemaError(f"Expected pd.DataFrame, got {type(df).__name__}")

    out = df.copy()
    if fill_optional:
        if "funding_rate" not in out.columns:
            out["funding_rate"] = 0.0
        if "spread_bps" not in out.columns:
            out["spread_bps"] = 2.0

    missing = [col for col in REQUIRED_COLUMNS if col not in out.columns]
    if missing:
        raise CacheSchemaError(f"Missing required OHLCV columns: {missing}")

    cols = list(REQUIRED_COLUMNS)
    if "regime_tag" in out.columns:
        cols.append("regime_tag")
    out = out.loc[:, cols].reset_index(drop=True)

    try:
        out["ts_ms"] = out["ts_ms"].astype(np.int64)
        for col in ("open", "high", "low", "close", "volume", "funding_rate", "spread_bps"):
            out[col] = out[col].astype(np.float64)
    except (ValueError, TypeError) as exc:
        raise CacheSchemaError(f"Failed casting OHLCV columns to canonical dtypes: {exc}") from exc

    if out.empty:
        return out

    float_vals = out[
        ["open", "high", "low", "close", "volume", "funding_rate", "spread_bps"]
    ].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(float_vals)):
        raise CacheSchemaError("OHLCV DataFrame contains NaN or Inf values")

    ts = out["ts_ms"].to_numpy(dtype=np.int64)
    if np.any(ts < 0) or np.any(ts % interval_ms != 0):
        raise CacheSchemaError(f"ts_ms values must be >= 0 and divisible by {interval_ms}")
    if len(ts) > 1:
        diffs = np.diff(ts)
        if np.any(diffs <= 0):
            raise CacheSchemaError("ts_ms must be strictly increasing")
        if require_contiguous and np.any(diffs != interval_ms):
            raise CacheSchemaError(f"ts_ms must be contiguous with step {interval_ms}")

    op = out["open"].to_numpy()
    hi = out["high"].to_numpy()
    lo = out["low"].to_numpy()
    cl = out["close"].to_numpy()
    vol = out["volume"].to_numpy()
    spr = out["spread_bps"].to_numpy()

    if np.any(op <= 0.0) or np.any(lo <= 0.0) or np.any(cl <= 0.0):
        raise CacheSchemaError("OHLC prices must be strictly positive")
    if np.any(hi < np.maximum(op, cl)) or np.any(lo > np.minimum(op, cl)):
        raise CacheSchemaError("High/Low must bound Open/Close")
    if np.any(vol < 0.0):
        raise CacheSchemaError("volume must be >= 0")
    if np.any(spr <= 0.0):
        raise CacheSchemaError("spread_bps must be > 0")

    return out


def cache_path(
    cache_dir: Path,
    exchange: str,
    symbol: str,
    timeframe: str = "1m",
    fmt: Literal["parquet", "feather"] = "parquet",
) -> Path:
    """Resolve normalized cache file path."""
    norm_sym = symbol.replace("/", "_").replace(":", "_").upper()
    return Path(cache_dir) / f"{exchange}_{norm_sym}_{timeframe}.{fmt}"


def write_cache(
    df: pd.DataFrame,
    path: Path,
    fmt: Literal["parquet", "feather"] | None = None,
    interval_ms: int = 60_000,
) -> Path:
    """Validate and atomically write OHLCV DataFrame to Parquet or Feather."""
    validated = validate_ohlcv_df(df, interval_ms=interval_ms)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_fmt = (
        fmt
        if fmt is not None
        else ("feather" if target.suffix.lower() == ".feather" else "parquet")
    )
    table = pa.Table.from_pandas(
        validated.loc[:, list(REQUIRED_COLUMNS)],
        schema=CANDLE_ARROW_SCHEMA,
        preserve_index=False,
    )
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        if resolved_fmt == "parquet":
            pa_parquet.write_table(table, tmp_path, compression="snappy")
        elif resolved_fmt == "feather":
            pa_feather.write_feather(table, tmp_path, compression="lz4")
        else:
            raise ValueError(f"Unsupported cache format: {resolved_fmt!r}")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def read_cache(path: Path, interval_ms: int = 60_000) -> pd.DataFrame:
    """Read and validate Parquet or Feather OHLCV cache file."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Cache file does not exist: {src}")
    suffix = src.suffix.lower()
    if suffix == ".parquet":
        table = pa_parquet.read_table(src)
    elif suffix == ".feather":
        table = pa_feather.read_table(src)
    else:
        raise CacheSchemaError(f"Unsupported cache file extension: {suffix!r}")
    return validate_ohlcv_df(table.to_pandas(), interval_ms=interval_ms)


def upsert_cache(
    path: Path,
    new_df: pd.DataFrame,
    interval_ms: int = 60_000,
) -> pd.DataFrame:
    """Merge new OHLCV rows with existing cache, deduplicate on ts_ms, and write atomically."""
    validated_new = validate_ohlcv_df(new_df, interval_ms=interval_ms)
    target = Path(path)
    if target.exists():
        existing = read_cache(target, interval_ms=interval_ms)
        combined = pd.concat([existing, validated_new], ignore_index=True)
        combined = (
            combined.drop_duplicates(subset=["ts_ms"], keep="last")
            .sort_values("ts_ms", kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        combined = validated_new.sort_values("ts_ms", kind="mergesort").reset_index(drop=True)
    write_cache(combined, target, interval_ms=interval_ms)
    return combined


def df_to_candles(df: pd.DataFrame) -> list[Candle1m]:
    """Convert validated OHLCV DataFrame rows into immutable Candle1m dataclasses."""
    validated = validate_ohlcv_df(df)
    return [
        Candle1m(
            ts_ms=int(row.ts_ms),
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=float(row.volume),
            funding_rate=float(row.funding_rate),
            spread_bps=float(row.spread_bps),
        )
        for row in validated.itertuples(index=False)
    ]


def build_deterministic_fixture_df(
    symbol: str = "BTC/USDT",
    n_bars: int = _DEFAULT_FIXTURE_BARS,
    start_ts_ms: int = _DEFAULT_FIXTURE_START_TS_MS,
) -> pd.DataFrame:
    """Build deterministic offline sample OHLCV fixture crossing two 8h funding boundaries."""
    from evotrade.data.synthetic import SyntheticMarketGenerator

    seed = _FIXTURE_SEEDS.get(symbol, 4042)
    gen = SyntheticMarketGenerator(
        params=SyntheticParamsConfig(),
        seed=seed,
        symbol=symbol,
        start_ts_ms=start_ts_ms,
    )
    df = gen.generate_dataframe(n_bars)
    # Guarantee deterministic non-zero funding rates on 8h UTC boundaries
    funding_mask = (df["ts_ms"] % 28_800_000) == 0
    if funding_mask.any():
        boundary_indices = df.index[funding_mask].tolist()
        for k, idx in enumerate(boundary_indices):
            df.loc[idx, "funding_rate"] = 0.00015 if k % 2 == 0 else -0.00012
    return validate_ohlcv_df(df, require_contiguous=True)


def load_offline_fixture(
    symbol: str = "BTC/USDT",
    fixtures_dir: Path | None = None,
    fmt: Literal["parquet", "feather"] = "parquet",
) -> pd.DataFrame:
    """Load committed offline fixture for symbol, or deterministically synthesize if absent."""
    base_dir = Path(fixtures_dir) if fixtures_dir is not None else _default_fixtures_dir()
    sym_slug = symbol.replace("/", "_").replace(":", "_").lower()
    candidate = base_dir / f"{sym_slug}_1m_sample.{fmt}"
    if candidate.exists():
        return read_cache(candidate)
    alt_fmt = "feather" if fmt == "parquet" else "parquet"
    alt_candidate = base_dir / f"{sym_slug}_1m_sample.{alt_fmt}"
    if alt_candidate.exists():
        return read_cache(alt_candidate)
    return build_deterministic_fixture_df(symbol=symbol)
