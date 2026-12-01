"""Shared pytest fixtures for EvoTrade Arena M1 simulation and data tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evotrade.core.config import SyntheticParamsConfig
from evotrade.core.types import DEFAULT_PAIR_CONSTRAINTS, Candle1m, PairConstraints
from evotrade.data.cache import read_cache
from evotrade.data.synthetic import SyntheticMarketGenerator


@pytest.fixture
def btc_constraints() -> PairConstraints:
    return DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]


@pytest.fixture
def eth_constraints() -> PairConstraints:
    return DEFAULT_PAIR_CONSTRAINTS["ETH/USDT"]


@pytest.fixture
def sol_constraints() -> PairConstraints:
    return DEFAULT_PAIR_CONSTRAINTS["SOL/USDT"]


def make_candle(
    ts_ms: int,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float = 10.0,
    funding_rate: float = 0.0,
    spread_bps: float = 2.0,
) -> Candle1m:
    return Candle1m(
        ts_ms=ts_ms,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        funding_rate=funding_rate,
        spread_bps=spread_bps,
    )


@pytest.fixture
def sample_ohlcv_series() -> list[Candle1m]:
    """Deterministic 600-bar 1m series crossing 2025-01-15T08:00:00Z 8h funding."""
    gen = SyntheticMarketGenerator(
        params=SyntheticParamsConfig(base_price=50_000.0),
        seed=12345,
        symbol="BTC/USDT",
        start_ts_ms=1_736_924_400_000,  # 2025-01-15T07:00:00Z
    )
    candles, _ = gen.generate_bars(600)
    return candles


@pytest.fixture
def offline_fixture_df() -> pd.DataFrame:
    repo_root = Path(__file__).resolve().parents[1]
    fixture_path = repo_root / "data" / "fixtures" / "btc_usdt_1m_sample.parquet"
    return read_cache(fixture_path)
