"""YAML presets, Parquet/Feather cache, CCXT offline fallback, synthetic, and feed tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ccxt
import numpy as np
import pandas as pd
import pytest

from evotrade.core.config import ArenaConfig, SyntheticParamsConfig
from evotrade.core.interfaces import DataFeed
from evotrade.core.types import RegimeTag
from evotrade.data.cache import (
    CacheSchemaError,
    read_cache,
    upsert_cache,
    validate_ohlcv_df,
    write_cache,
)
from evotrade.data.ccxt_loader import CCXTHistoricalLoader
from evotrade.data.feed_manager import MarketDataFeed
from evotrade.data.synthetic import SyntheticMarketGenerator


def test_configs_yaml_presets_validate_and_build_feeds() -> None:
    """All 4 YAML presets validate cleanly via ArenaConfig.from_yaml and build working feeds."""
    repo_root = Path(__file__).resolve().parents[2]
    yaml_files = sorted((repo_root / "configs").glob("*.yaml"))
    assert len(yaml_files) == 4

    for path in yaml_files:
        cfg = ArenaConfig.from_yaml(path)
        feed = MarketDataFeed.from_config(cfg)
        assert isinstance(feed, DataFeed)
        step0 = feed.next_step()
        step1 = feed.next_step()
        assert step1.step_idx == 1
        assert step1.candle_1m.ts_ms > step0.candle_1m.ts_ms


def test_parquet_and_feather_cache_roundtrip_and_validation(tmp_path: Path) -> None:
    gen = SyntheticMarketGenerator(seed=77)
    df = gen.generate_dataframe(120)

    pq_path = tmp_path / "test.parquet"
    ft_path = tmp_path / "test.feather"
    write_cache(df, pq_path, fmt="parquet")
    write_cache(df, ft_path, fmt="feather")

    df_pq = read_cache(pq_path)
    df_ft = read_cache(ft_path)
    assert len(df_pq) == 120
    assert len(df_ft) == 120
    assert (df_pq["ts_ms"] == df["ts_ms"]).all()

    # Upsert overlapping rows deduplicates cleanly
    merged = upsert_cache(pq_path, df.iloc[60:].copy())
    assert len(merged) == 120

    # Schema violations raise CacheSchemaError
    bad_neg = df.copy()
    bad_neg.loc[0, "close"] = -1.0
    with pytest.raises(CacheSchemaError):
        validate_ohlcv_df(bad_neg)

    bad_hl = df.copy()
    bad_hl.loc[0, "high"] = bad_hl.loc[0, "low"] - 1.0
    with pytest.raises(CacheSchemaError):
        validate_ohlcv_df(bad_hl)

    bad_ts = df.copy()
    bad_ts.loc[5, "ts_ms"] = bad_ts.loc[4, "ts_ms"]
    with pytest.raises(CacheSchemaError):
        validate_ohlcv_df(bad_ts)


def test_offline_fixture_and_ccxt_fallback(
    tmp_path: Path,
    offline_fixture_df: pd.DataFrame,
) -> None:
    assert len(offline_fixture_df) >= 500
    validated = validate_ohlcv_df(offline_fixture_df, require_contiguous=True)
    assert ((validated["ts_ms"] % 28_800_000) == 0).sum() >= 2
    assert (validated["funding_rate"] != 0.0).any()

    # 1. Mocked multi-page CCXT pagination
    t0 = 1_736_917_200_000
    page1 = [[t0 + i * 60_000, 100.0, 101.0, 99.0, 100.5, 10.0] for i in range(5)]
    page2 = [[t0 + (5 + i) * 60_000, 100.5, 101.5, 99.5, 101.0, 12.0] for i in range(5)]
    f_ts = 1_736_928_000_000

    class MockExchange:
        def __init__(self) -> None:
            self.calls = 0

        def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int) -> list[Any]:
            self.calls += 1
            if since == t0:
                return page1
            if since == t0 + 5 * 60_000:
                return page2
            return []

        def fetch_funding_rate_history(
            self, symbol: str, since: int, limit: int
        ) -> list[dict[str, Any]]:
            return [{"timestamp": f_ts + 4, "fundingRate": 0.00025}]

    loader = CCXTHistoricalLoader(
        cache_dir=tmp_path / "cache",
        fixtures_dir=Path(__file__).resolve().parents[2] / "data" / "fixtures",
        offline_fallback=False,
        exchange_client=MockExchange(),
    )
    fetched = loader.load_or_fetch("BTC/USDT", start_ms=t0, end_ms=t0 + 9 * 60_000)
    assert len(fetched) == 10

    # 2. Mocked NetworkError falls back cleanly to offline fixture
    class FailingExchange:
        def fetch_ohlcv(self, *args: Any, **kwargs: Any) -> list[Any]:
            raise ccxt.NetworkError("simulated offline")

    loader_fail = CCXTHistoricalLoader(
        cache_dir=tmp_path / "empty_cache",
        fixtures_dir=Path(__file__).resolve().parents[2] / "data" / "fixtures",
        offline_fallback=False,
        max_retries=1,
        exchange_client=FailingExchange(),
        sleep_fn=lambda _: None,
    )
    fallback_df = loader_fail.load_or_fetch("BTC/USDT", start_ms=t0, end_ms=t0 + 600_000)
    assert len(fallback_df) >= 500


def test_synthetic_generator_non_repeating_and_live_params() -> None:
    """Verify seed reproducibility, randomized Markov P, GARCH clustering, and live updates."""
    g1 = SyntheticMarketGenerator(seed=101)
    g2 = SyntheticMarketGenerator(seed=101)
    g3 = SyntheticMarketGenerator(seed=202)

    assert np.allclose(g1.transition_matrix, g2.transition_matrix)
    # Different seeds MUST sample distinct Markov transition matrices
    assert not np.allclose(g1.transition_matrix, g3.transition_matrix)

    bars1, _ = g1.generate_bars(1500)
    bars2, _ = g2.generate_bars(1500)
    assert [b.close for b in bars1] == [b.close for b in bars2]

    # Volatility clustering: corr(|r_t|, |r_{t-1}|) > 0
    closes = np.array([b.close for b in bars1], dtype=np.float64)
    abs_ret = np.abs(np.diff(np.log(closes)))
    corr = float(np.corrcoef(abs_ret[:-1], abs_ret[1:])[0, 1])
    assert corr > 0.0

    # High jump_intensity & spread_scale live update increases extreme moves and spreads
    g_calm = SyntheticMarketGenerator(
        params=SyntheticParamsConfig(jump_intensity=0.0, spread_scale=1.0), seed=555
    )
    calm_bars, _ = g_calm.generate_bars(300)
    g_calm.update_params(
        jump_intensity=10.0,
        spread_scale=3.0,
        regime_bias={
            RegimeTag.BULL_TREND: 0.05,
            RegimeTag.BEAR_TREND: 0.05,
            RegimeTag.SIDEWAYS: 0.05,
            RegimeTag.HIGH_VOL_CRASH: 0.85,
        },
    )
    shock_bars, shock_regimes = g_calm.generate_bars(300)
    assert np.mean([b.spread_bps for b in shock_bars]) > np.mean([b.spread_bps for b in calm_bars])
    assert shock_regimes.count(RegimeTag.HIGH_VOL_CRASH) > 50


def test_feed_manager_modes_non_repeating(offline_fixture_df: pd.DataFrame) -> None:
    """Verify historical_only, synthetic_only, and hybrid emit monotonic non-repeating bars."""
    small_hist = offline_fixture_df.iloc[:60].copy()

    # 1. historical_only with stop raises StopIteration without looping
    f_hist = MarketDataFeed(
        symbol="BTC/USDT",
        mode="historical_only",
        historical_df=small_hist,
        exhaustion_policy="stop",
    )
    steps = list(f_hist)
    assert len(steps) == 60
    assert len({s.candle_1m.ts_ms for s in steps}) == 60
    assert all(steps[i].candle_1m.ts_ms > steps[i - 1].candle_1m.ts_ms for i in range(1, 60))
    with pytest.raises(ValueError, match="historical_only"):
        f_hist.update_synthetic_params(volatility_scale=2.0)

    # 2. synthetic_only emits unique monotonic bars across episode boundaries
    f_syn = MarketDataFeed(
        symbol="BTC/USDT",
        mode="synthetic_only",
        synthetic_chunk_candles=50,
        seed=42,
    )
    syn_steps = [f_syn.next_step() for _ in range(130)]
    assert len({s.candle_1m.ts_ms for s in syn_steps}) == 130
    assert all(s.source_mode == "synthetic" for s in syn_steps)

    # 3. hybrid alternates historical then synthetic without repeating historical bars
    f_hyb = MarketDataFeed(
        symbol="BTC/USDT",
        mode="hybrid",
        historical_df=small_hist,
        historical_chunk_candles=30,
        synthetic_chunk_candles=25,
        seed=42,
    )
    hyb_steps = [f_hyb.next_step() for _ in range(120)]
    assert [s.source_mode for s in hyb_steps[:30]] == ["historical"] * 30
    assert [s.source_mode for s in hyb_steps[30:55]] == ["synthetic"] * 25
    assert [s.source_mode for s in hyb_steps[55:85]] == ["historical"] * 30
    assert [s.source_mode for s in hyb_steps[85:120]] == ["synthetic"] * 35
    assert len({s.candle_1m.ts_ms for s in hyb_steps}) == 120
    assert all(
        s.last_closed_5m is None or s.last_closed_5m.close_ts_ms <= s.candle_1m.close_ts_ms
        for s in hyb_steps
    )


def test_historical_only_synthetic_continuation_preserves_mode_and_resets(
    offline_fixture_df: pd.DataFrame,
) -> None:
    """Bug 3 regression: exhaustion into synthetic_continuation preserves mode & reset()."""
    tiny_hist = offline_fixture_df.iloc[:5].copy()
    feed = MarketDataFeed(
        symbol="BTC/USDT",
        mode="historical_only",
        historical_df=tiny_hist,
        exhaustion_policy="synthetic_continuation",
        synthetic_chunk_candles=4,
        seed=42,
    )
    steps = [feed.next_step() for _ in range(12)]
    assert [s.source_mode for s in steps[:5]] == ["historical"] * 5
    assert [s.source_mode for s in steps[5:]] == ["synthetic"] * 7
    assert feed.mode == "historical_only"
    with pytest.raises(ValueError, match="historical_only"):
        feed.update_synthetic_params(volatility_scale=2.0)

    feed.reset()
    assert feed.mode == "historical_only"
    s0 = feed.next_step()
    assert s0.step_idx == 0
    assert s0.source_mode == "historical"
    assert s0.candle_1m.ts_ms == int(tiny_hist["ts_ms"].iloc[0])


def test_hybrid_synthetic_first_preserves_8h_funding_alignment(
    offline_fixture_df: pd.DataFrame,
) -> None:
    """Bug 4 regression: shifting historical segment preserves 8h funding & 5m boundaries."""
    feed = MarketDataFeed(
        symbol="BTC/USDT",
        mode="hybrid",
        historical_df=offline_fixture_df,
        historical_chunk_candles=600,
        synthetic_chunk_candles=61,
        start_with_historical=False,
        seed=42,
    )
    steps = [feed.next_step() for _ in range(360)]
    assert steps[0].source_mode == "synthetic"
    assert steps[61].source_mode == "historical"
    # Monotonic strictly increasing timestamps
    assert all(
        steps[i].candle_1m.ts_ms > steps[i - 1].candle_1m.ts_ms for i in range(1, len(steps))
    )
    # Non-zero funding rates MUST only occur on exact 8h funding steps
    nonzero_funding = [s for s in steps if s.candle_1m.funding_rate != 0.0]
    assert len(nonzero_funding) >= 1
    assert all(s.is_funding_step for s in nonzero_funding)
    assert all((s.candle_1m.ts_ms % 28_800_000) == 0 for s in nonzero_funding)


def test_feed_from_config_hybrid_stages_and_ratio(
    offline_fixture_df: pd.DataFrame,
) -> None:
    """Verify hybrid_curriculum_stages synthetic-first and ratio=0.0 in from_config."""
    cfg_syn_first = ArenaConfig.model_validate(
        {
            "data": {
                "mode": "hybrid",
                "historical_chunk_candles": 60,
                "synthetic_chunk_candles": 60,
                "hybrid_curriculum_historical_ratio": 0.5,
                "hybrid_curriculum_stages": ["synthetic", "historical"],
            }
        }
    )
    feed_sf = MarketDataFeed.from_config(cfg_syn_first, historical_df=offline_fixture_df)
    s_sf = [feed_sf.next_step() for _ in range(90)]
    assert [s.source_mode for s in s_sf[:60]] == ["synthetic"] * 60
    assert [s.source_mode for s in s_sf[60:90]] == ["historical"] * 30

    cfg_zero_ratio = ArenaConfig.model_validate(
        {
            "data": {
                "mode": "hybrid",
                "historical_chunk_candles": 60,
                "synthetic_chunk_candles": 60,
                "hybrid_curriculum_historical_ratio": 0.0,
                "hybrid_curriculum_stages": ["historical", "synthetic"],
            }
        }
    )
    feed_zr = MarketDataFeed.from_config(cfg_zero_ratio, historical_df=offline_fixture_df)
    s_zr = [feed_zr.next_step() for _ in range(80)]
    assert all(s.source_mode == "synthetic" for s in s_zr)
