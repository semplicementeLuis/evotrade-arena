"""Non-repeating hybrid/historical/synthetic market data feed implementing DataFeed."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from evotrade.core.config import ArenaConfig, DataFeedConfig, SyntheticParamsConfig
from evotrade.core.types import Candle1m, MarketStepView, PairConstraints, RegimeTag
from evotrade.data.cache import df_to_candles, load_offline_fixture
from evotrade.data.ccxt_loader import CCXTHistoricalLoader
from evotrade.data.synthetic import SyntheticMarketGenerator
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.timeframe import TimeframeAligner

_MS_PER_MIN = 60_000


class MarketDataFeed:
    """Non-repeating dual data feed yielding strictly causal MarketStepView objects."""

    def __init__(
        self,
        symbol: str = "BTC/USDT",
        mode: Literal["hybrid", "historical_only", "synthetic_only"] = "hybrid",
        historical_df: pd.DataFrame | None = None,
        synthetic_gen: SyntheticMarketGenerator | None = None,
        constraints: PairConstraints | None = None,
        historical_chunk_candles: int = 10_080,
        synthetic_chunk_candles: int = 4_320,
        exhaustion_policy: Literal["stop", "synthetic_continuation"] = "stop",
        start_with_historical: bool = True,
        seed: int = 42,
        hybrid_curriculum_stages: Sequence[Literal["historical", "synthetic"]] | None = None,
    ) -> None:
        self.symbol = symbol
        self.mode: Literal["hybrid", "historical_only", "synthetic_only"] = mode
        self.constraints = (
            constraints if constraints is not None else resolve_pair_constraints(symbol)
        )
        self.historical_chunk_candles = max(1, int(historical_chunk_candles))
        self.synthetic_chunk_candles = max(1, int(synthetic_chunk_candles))
        self.exhaustion_policy: Literal["stop", "synthetic_continuation"] = exhaustion_policy
        self.start_with_historical = bool(start_with_historical)
        self.seed = int(seed)
        if hybrid_curriculum_stages:
            self._stages: tuple[Literal["historical", "synthetic"], ...] = tuple(
                hybrid_curriculum_stages
            )
            self.start_with_historical = self._stages[0] == "historical"
        else:
            self._stages = (
                ("historical", "synthetic")
                if self.start_with_historical
                else ("synthetic", "historical")
            )

        self._hist_candles: list[Candle1m] = (
            df_to_candles(historical_df) if historical_df is not None else []
        )
        if self.mode == "historical_only" and not self._hist_candles:
            raise ValueError("historical_only mode requires a non-empty historical_df")

        if synthetic_gen is not None:
            self._synthetic_gen = synthetic_gen
        else:
            start_ts = self._hist_candles[0].ts_ms if self._hist_candles else 1_736_917_200_000
            self._synthetic_gen = SyntheticMarketGenerator(
                params=SyntheticParamsConfig(),
                seed=self.seed,
                symbol=self.symbol,
                start_ts_ms=start_ts,
                funding_interval_ms=self.constraints.funding_interval_ms,
            )

        self._aligner = TimeframeAligner()
        self._step_idx = 0
        self._hist_cursor = 0
        self._last_emitted_ts_ms: int | None = None
        self._last_emitted_close: float | None = None
        self._chunk_remaining = 0
        self._current_segment: Literal["historical", "synthetic"] = "synthetic"
        self._in_synthetic_continuation = False
        self._hist_shift_ms = 0
        self._stage_cursor = 0
        self._init_segment_state()

    @classmethod
    def from_config(
        cls,
        config: ArenaConfig | DataFeedConfig,
        historical_df: pd.DataFrame | None = None,
        seed: int | None = None,
    ) -> MarketDataFeed:
        """Construct a ready-to-step MarketDataFeed directly from ArenaConfig or DataFeedConfig.

        In hybrid mode, `historical_chunk_candles` and `synthetic_chunk_candles` govern
        alternation cadence when `0.0 < hybrid_curriculum_historical_ratio < 1.0`, while
        `hybrid_curriculum_stages` defines stage ordering (e.g. historical-first vs
        synthetic-first). Setting `hybrid_curriculum_historical_ratio` to `0.0` restricts
        hybrid mode to synthetic segments, and `1.0` prioritizes historical segments until
        exhausted.
        """
        if isinstance(config, ArenaConfig):
            data_cfg = config.data
            sim_cfg = config.sim
            eff_seed = config.seed if seed is None else int(seed)
            constraints = resolve_pair_constraints(data_cfg.symbol, sim_cfg)
        else:
            data_cfg = config
            eff_seed = 42 if seed is None else int(seed)
            constraints = resolve_pair_constraints(data_cfg.symbol)

        df = historical_df
        if df is None and data_cfg.mode != "synthetic_only":
            fixture_path = Path(data_cfg.fixture_path)
            fixtures_dir = fixture_path.parent if fixture_path.parent.exists() else None
            loader = CCXTHistoricalLoader(
                exchange_id=data_cfg.exchange_id,
                cache_dir=data_cfg.cache_dir,
                fixtures_dir=fixtures_dir,
                cache_format=data_cfg.cache_format,
                offline_fallback=data_cfg.offline_fallback,
            )
            df = loader.load_or_fetch(symbol=data_cfg.symbol, timeframe="1m")
            if df.empty:
                df = load_offline_fixture(
                    symbol=data_cfg.symbol,
                    fixtures_dir=fixtures_dir,
                    fmt=data_cfg.cache_format,
                )

        start_ts = (
            int(df["ts_ms"].iloc[0]) if df is not None and not df.empty else 1_736_917_200_000
        )
        syn_gen = SyntheticMarketGenerator(
            params=data_cfg.synthetic,
            seed=eff_seed,
            symbol=data_cfg.symbol,
            start_ts_ms=start_ts,
            funding_interval_ms=constraints.funding_interval_ms,
        )
        stages: tuple[Literal["historical", "synthetic"], ...] = (
            tuple(data_cfg.hybrid_curriculum_stages)
            if data_cfg.hybrid_curriculum_stages
            else ("historical", "synthetic")
        )
        if data_cfg.mode == "hybrid" and data_cfg.hybrid_curriculum_historical_ratio <= 0.0:
            stages = ("synthetic",)
        elif data_cfg.mode == "hybrid" and data_cfg.hybrid_curriculum_historical_ratio >= 1.0:
            stages = ("historical",)
        start_hist = stages[0] == "historical"
        return cls(
            symbol=data_cfg.symbol,
            mode=data_cfg.mode,
            historical_df=df,
            synthetic_gen=syn_gen,
            constraints=constraints,
            historical_chunk_candles=data_cfg.historical_chunk_candles,
            synthetic_chunk_candles=data_cfg.synthetic_chunk_candles,
            exhaustion_policy=data_cfg.exhaustion_policy,
            start_with_historical=start_hist,
            seed=eff_seed,
            hybrid_curriculum_stages=stages,
        )

    def _init_segment_state(self) -> None:
        self._in_synthetic_continuation = False
        self._hist_shift_ms = 0
        self._stage_cursor = 0
        if self.mode == "historical_only":
            self._current_segment = "historical"
            self._chunk_remaining = len(self._hist_candles)
        elif self.mode == "synthetic_only":
            self._current_segment = "synthetic"
            self._chunk_remaining = self.synthetic_chunk_candles
        else:
            if self._stages[0] == "historical" and self._hist_cursor < len(self._hist_candles):
                self._current_segment = "historical"
                self._chunk_remaining = self.historical_chunk_candles
            else:
                self._current_segment = "synthetic"
                self._chunk_remaining = self.synthetic_chunk_candles

    def reset(self, seed: int | None = None) -> None:
        """Reset stream cursors, timeframe aligner, and synthetic generator."""
        if seed is not None:
            self.seed = int(seed)
        self._synthetic_gen.reset(seed=self.seed, reset_price=True)
        self._aligner.reset()
        self._step_idx = 0
        self._hist_cursor = 0
        self._last_emitted_ts_ms = None
        self._last_emitted_close = None
        self._init_segment_state()

    def peek_step_idx(self) -> int:
        return self._step_idx

    def update_synthetic_params(self, **kwargs: Any) -> SyntheticParamsConfig:
        """Update synthetic market parameters live (rejected in historical_only mode)."""
        if self.mode == "historical_only":
            raise ValueError("Cannot update synthetic params in historical_only mode")
        return self._synthetic_gen.update_params(**kwargs)

    def _switch_to_synthetic(self) -> None:
        self._current_segment = "synthetic"
        self._chunk_remaining = self.synthetic_chunk_candles
        self._synthetic_gen.advance_episode()
        if self._last_emitted_ts_ms is not None:
            self._synthetic_gen.reanchor_ts(self._last_emitted_ts_ms + _MS_PER_MIN)
        if self._last_emitted_close is not None:
            self._synthetic_gen.reanchor_price(self._last_emitted_close)

    def _switch_to_historical(self) -> None:
        self._current_segment = "historical"
        self._chunk_remaining = self.historical_chunk_candles
        if self._hist_cursor < len(self._hist_candles) and self._last_emitted_ts_ms is not None:
            first_raw_ts = self._hist_candles[self._hist_cursor].ts_ms
            if first_raw_ts <= self._last_emitted_ts_ms:
                align_unit = math.lcm(self.constraints.funding_interval_ms, 300_000)
                self._hist_shift_ms = (
                    ((self._last_emitted_ts_ms - first_raw_ts) // align_unit) + 1
                ) * align_unit
            else:
                self._hist_shift_ms = 0
        else:
            self._hist_shift_ms = 0

    def _next_raw_bar(
        self,
    ) -> tuple[Candle1m, Literal["historical", "synthetic"], RegimeTag | None]:
        if self.mode == "historical_only":
            if not self._in_synthetic_continuation and self._hist_cursor < len(self._hist_candles):
                c = self._hist_candles[self._hist_cursor]
                self._hist_cursor += 1
                return c, "historical", None
            if self.exhaustion_policy == "synthetic_continuation":
                if not self._in_synthetic_continuation:
                    self._in_synthetic_continuation = True
                    self._switch_to_synthetic()
                if self._chunk_remaining <= 0:
                    self._synthetic_gen.advance_episode()
                    self._chunk_remaining = self.synthetic_chunk_candles
                self._chunk_remaining -= 1
                c, reg = self._synthetic_gen.next_bar()
                return c, "synthetic", reg
            raise StopIteration("Historical data exhausted (non-repeating feed)")

        if self.mode == "synthetic_only":
            if self._chunk_remaining <= 0:
                self._synthetic_gen.advance_episode()
                self._chunk_remaining = self.synthetic_chunk_candles
            self._chunk_remaining -= 1
            c, reg = self._synthetic_gen.next_bar()
            return c, "synthetic", reg

        # hybrid mode
        if self._current_segment == "historical":
            if self._chunk_remaining > 0 and self._hist_cursor < len(self._hist_candles):
                c = self._hist_candles[self._hist_cursor]
                self._hist_cursor += 1
                self._chunk_remaining -= 1
                return c, "historical", None
            self._stage_cursor = (self._stage_cursor + 1) % len(self._stages)
            next_stage = self._stages[self._stage_cursor]
            if next_stage == "historical" and self._hist_cursor < len(self._hist_candles):
                self._switch_to_historical()
                c = self._hist_candles[self._hist_cursor]
                self._hist_cursor += 1
                self._chunk_remaining -= 1
                return c, "historical", None
            self._switch_to_synthetic()

        # synthetic segment in hybrid mode
        if self._chunk_remaining <= 0:
            self._stage_cursor = (self._stage_cursor + 1) % len(self._stages)
            next_stage = self._stages[self._stage_cursor]
            if next_stage == "historical" and self._hist_cursor < len(self._hist_candles):
                self._switch_to_historical()
                c = self._hist_candles[self._hist_cursor]
                self._hist_cursor += 1
                self._chunk_remaining -= 1
                return c, "historical", None
            self._switch_to_synthetic()

        self._chunk_remaining -= 1
        c, reg = self._synthetic_gen.next_bar()
        return c, "synthetic", reg

    def next_step(self) -> MarketStepView:
        """Return next strictly causal MarketStepView with monotonic timestamps."""
        raw_candle, source_mode, regime_tag = self._next_raw_bar()

        if source_mode == "historical" and self._hist_shift_ms > 0:
            candle = Candle1m(
                ts_ms=raw_candle.ts_ms + self._hist_shift_ms,
                open=raw_candle.open,
                high=raw_candle.high,
                low=raw_candle.low,
                close=raw_candle.close,
                volume=raw_candle.volume,
                funding_rate=raw_candle.funding_rate,
                spread_bps=raw_candle.spread_bps,
            )
        elif self._last_emitted_ts_ms is not None and raw_candle.ts_ms <= self._last_emitted_ts_ms:
            shifted_ts = self._last_emitted_ts_ms + _MS_PER_MIN
            shifted_funding = (
                raw_candle.funding_rate
                if (shifted_ts % self.constraints.funding_interval_ms) == 0
                else 0.0
            )
            candle = Candle1m(
                ts_ms=shifted_ts,
                open=raw_candle.open,
                high=raw_candle.high,
                low=raw_candle.low,
                close=raw_candle.close,
                volume=raw_candle.volume,
                funding_rate=shifted_funding,
                spread_bps=raw_candle.spread_bps,
            )
        else:
            candle = raw_candle

        self._last_emitted_ts_ms = candle.ts_ms
        self._last_emitted_close = candle.close

        last_closed_5m, partial_5m = self._aligner.push(candle)
        is_funding = (candle.ts_ms % self.constraints.funding_interval_ms) == 0

        view = MarketStepView(
            step_idx=self._step_idx,
            symbol=self.symbol,
            candle_1m=candle,
            last_closed_5m=last_closed_5m,
            partial_5m=partial_5m,
            is_funding_step=is_funding,
            source_mode=source_mode,
            regime_tag=regime_tag,
        )
        self._step_idx += 1
        return view

    def __iter__(self) -> Iterator[MarketStepView]:
        return self

    def __next__(self) -> MarketStepView:
        return self.next_step()
