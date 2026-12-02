"""Non-repeating hybrid/historical/synthetic market data feed with multi-asset curriculum."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from evotrade.core.config import ArenaConfig, DataFeedConfig, SyntheticParamsConfig
from evotrade.core.rng import derive_seed
from evotrade.core.types import Candle1m, MarketStepView, PairConstraints, RegimeTag
from evotrade.data.cache import df_to_candles, load_offline_fixture
from evotrade.data.ccxt_loader import CCXTHistoricalLoader
from evotrade.data.regime_detector import CausalOnlineRegimeDetector
from evotrade.data.synthetic import SyntheticMarketGenerator
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.timeframe import TimeframeAligner

_MS_PER_MIN = 60_000


class MarketDataFeed:
    """Non-repeating dual data feed yielding strictly causal MarketStepView objects.

    Supports single-asset operation as well as deterministic multi-asset curriculum
    rotation across multiple symbols (e.g. BTC/USDT, ETH/USDT, SOL/USDT) and strictly
    causal online regime classification for historical bars.
    """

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
        *,
        detect_historical_regime: bool = True,
        curriculum_symbols: Sequence[str] | None = None,
        symbol_rotation_candles: int = 1440,
        historical_dfs_by_symbol: Mapping[str, pd.DataFrame] | None = None,
        constraints_by_symbol: Mapping[str, PairConstraints] | None = None,
        synthetic_params: SyntheticParamsConfig | None = None,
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
        self.detect_historical_regime = bool(detect_historical_regime)
        self.symbol_rotation_candles = max(1, int(symbol_rotation_candles))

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

        # Normalize multi-asset curriculum list (single-asset if len <= 1)
        clean_syms: list[str] = []
        if curriculum_symbols:
            for raw_sym in curriculum_symbols:
                s = str(raw_sym).strip()
                if s and s not in clean_syms:
                    clean_syms.append(s)
        if len(clean_syms) <= 1:
            self._curriculum_symbols: tuple[str, ...] = (
                (clean_syms[0],) if clean_syms else (symbol,)
            )
            self._is_multi_asset: bool = False
        else:
            self._curriculum_symbols = tuple(clean_syms)
            self._is_multi_asset = True

        self._sub_feeds: dict[str, MarketDataFeed] = {}
        self._active_symbol_idx: int = 0
        self._bars_in_current_symbol: int = 0
        self._synthetic_gen: SyntheticMarketGenerator

        if self._is_multi_asset:
            syn_cfg = synthetic_params or SyntheticParamsConfig()
            for idx, sym in enumerate(self._curriculum_symbols):
                sub_df = (
                    historical_dfs_by_symbol.get(sym)
                    if historical_dfs_by_symbol is not None
                    else (historical_df if sym == symbol else None)
                )
                sub_constraints = (
                    constraints_by_symbol[sym]
                    if constraints_by_symbol is not None and sym in constraints_by_symbol
                    else resolve_pair_constraints(sym)
                )
                sub_seed = derive_seed(self.seed, "curriculum_asset", idx, sym)
                sub_start_ts = (
                    int(sub_df["ts_ms"].iloc[0])
                    if sub_df is not None and not sub_df.empty
                    else 1_736_917_200_000
                )
                sub_syn = SyntheticMarketGenerator(
                    params=syn_cfg.model_copy(deep=True),
                    seed=sub_seed,
                    symbol=sym,
                    start_ts_ms=sub_start_ts,
                    funding_interval_ms=sub_constraints.funding_interval_ms,
                )
                self._sub_feeds[sym] = MarketDataFeed(
                    symbol=sym,
                    mode=self.mode,
                    historical_df=sub_df,
                    synthetic_gen=sub_syn,
                    constraints=sub_constraints,
                    historical_chunk_candles=self.historical_chunk_candles,
                    synthetic_chunk_candles=self.synthetic_chunk_candles,
                    exhaustion_policy=self.exhaustion_policy,
                    start_with_historical=self.start_with_historical,
                    seed=sub_seed,
                    hybrid_curriculum_stages=self._stages,
                    detect_historical_regime=self.detect_historical_regime,
                    curriculum_symbols=None,
                )
            self.symbol = self._curriculum_symbols[0]
            self.constraints = self._sub_feeds[self.symbol].constraints
            self._hist_candles: list[Candle1m] = []
            self._synthetic_gen = self._sub_feeds[self.symbol]._synthetic_gen
            self._aligner = TimeframeAligner()
            self._regime_detector = CausalOnlineRegimeDetector()
            self._step_idx = 0
            self._hist_cursor = 0
            self._last_emitted_ts_ms: int | None = None
            self._last_emitted_close: float | None = None
            self._chunk_remaining = 0
            self._current_segment: Literal["historical", "synthetic"] = "synthetic"
            self._in_synthetic_continuation = False
            self._hist_shift_ms = 0
            self._stage_cursor = 0
            return

        self._hist_candles = df_to_candles(historical_df) if historical_df is not None else []
        if self.mode == "historical_only" and not self._hist_candles:
            raise ValueError("historical_only mode requires a non-empty historical_df")

        if synthetic_gen is not None:
            self._synthetic_gen = synthetic_gen
        else:
            start_ts = self._hist_candles[0].ts_ms if self._hist_candles else 1_736_917_200_000
            self._synthetic_gen = SyntheticMarketGenerator(
                params=synthetic_params or SyntheticParamsConfig(),
                seed=self.seed,
                symbol=self.symbol,
                start_ts_ms=start_ts,
                funding_interval_ms=self.constraints.funding_interval_ms,
            )

        self._aligner = TimeframeAligner()
        self._regime_detector = CausalOnlineRegimeDetector()
        self._step_idx = 0
        self._hist_cursor = 0
        self._last_emitted_ts_ms = None
        self._last_emitted_close = None
        self._chunk_remaining = 0
        self._current_segment = "synthetic"
        self._in_synthetic_continuation = False
        self._hist_shift_ms = 0
        self._stage_cursor = 0
        self._init_segment_state()

    @property
    def curriculum_symbols(self) -> tuple[str, ...]:
        """Ordered tuple of symbols participating in this feed."""
        return self._curriculum_symbols

    @property
    def active_symbol(self) -> str:
        """Currently active symbol emitted by the feed."""
        if self._is_multi_asset:
            return self._curriculum_symbols[self._active_symbol_idx]
        return self.symbol

    @classmethod
    def from_config(
        cls,
        config: ArenaConfig | DataFeedConfig,
        historical_df: pd.DataFrame | None = None,
        seed: int | None = None,
    ) -> MarketDataFeed:
        """Construct a ready-to-step MarketDataFeed directly from ArenaConfig or DataFeedConfig."""
        if isinstance(config, ArenaConfig):
            data_cfg = config.data
            sim_cfg = config.sim
            eff_seed = config.seed if seed is None else int(seed)
            constraints = resolve_pair_constraints(data_cfg.symbol, sim_cfg)
        else:
            data_cfg = config
            sim_cfg = None
            eff_seed = 42 if seed is None else int(seed)
            constraints = resolve_pair_constraints(data_cfg.symbol)

        fixture_path = Path(data_cfg.fixture_path)
        fixtures_dir = fixture_path.parent if fixture_path.parent.exists() else None

        def _load_symbol_df(sym: str) -> pd.DataFrame | None:
            if data_cfg.mode == "synthetic_only":
                return None
            if historical_df is not None and sym == data_cfg.symbol:
                return historical_df
            loader = CCXTHistoricalLoader(
                exchange_id=data_cfg.exchange_id,
                cache_dir=data_cfg.cache_dir,
                fixtures_dir=fixtures_dir,
                cache_format=data_cfg.cache_format,
                offline_fallback=data_cfg.offline_fallback,
            )
            loaded = loader.load_or_fetch(symbol=sym, timeframe="1m")
            if loaded.empty:
                try:
                    loaded = load_offline_fixture(
                        symbol=sym,
                        fixtures_dir=fixtures_dir,
                        fmt=data_cfg.cache_format,
                    )
                except FileNotFoundError:
                    return pd.DataFrame()
            return loaded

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

        curr_syms = list(data_cfg.curriculum_symbols)
        if len(curr_syms) > 1:
            dfs_by_sym: dict[str, pd.DataFrame] = {}
            cons_by_sym: dict[str, PairConstraints] = {}
            for sym in curr_syms:
                df_sym = _load_symbol_df(sym)
                if df_sym is not None and not df_sym.empty:
                    dfs_by_sym[sym] = df_sym
                cons_by_sym[sym] = resolve_pair_constraints(sym, sim_cfg)
            return cls(
                symbol=curr_syms[0],
                mode=data_cfg.mode,
                historical_df=dfs_by_sym.get(curr_syms[0]),
                constraints=cons_by_sym[curr_syms[0]],
                historical_chunk_candles=data_cfg.historical_chunk_candles,
                synthetic_chunk_candles=data_cfg.synthetic_chunk_candles,
                exhaustion_policy=data_cfg.exhaustion_policy,
                start_with_historical=start_hist,
                seed=eff_seed,
                hybrid_curriculum_stages=stages,
                detect_historical_regime=data_cfg.detect_historical_regime,
                curriculum_symbols=curr_syms,
                symbol_rotation_candles=data_cfg.symbol_rotation_candles,
                historical_dfs_by_symbol=dfs_by_sym,
                constraints_by_symbol=cons_by_sym,
                synthetic_params=data_cfg.synthetic,
            )

        df = _load_symbol_df(data_cfg.symbol)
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
            detect_historical_regime=data_cfg.detect_historical_regime,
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
        """Reset stream cursors, timeframe aligner, regime detector, and synthetic generator."""
        if seed is not None:
            self.seed = int(seed)
        if self._is_multi_asset:
            self._active_symbol_idx = 0
            self._bars_in_current_symbol = 0
            self._step_idx = 0
            self._last_emitted_ts_ms = None
            self._last_emitted_close = None
            for idx, sym in enumerate(self._curriculum_symbols):
                sub_seed = derive_seed(self.seed, "curriculum_asset", idx, sym)
                self._sub_feeds[sym].reset(seed=sub_seed)
            self.symbol = self._curriculum_symbols[0]
            self.constraints = self._sub_feeds[self.symbol].constraints
            return

        self._synthetic_gen.reset(seed=self.seed, reset_price=True)
        self._aligner.reset()
        self._regime_detector.reset()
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
        if self._is_multi_asset:
            last_cfg: SyntheticParamsConfig | None = None
            for sub in self._sub_feeds.values():
                last_cfg = sub.update_synthetic_params(**kwargs)
            assert last_cfg is not None
            return last_cfg
        updated: SyntheticParamsConfig = self._synthetic_gen.update_params(**kwargs)
        return updated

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

    def _next_multi_asset_step(self) -> MarketStepView:
        """Advance the active asset sub-feed, rotating assets every symbol_rotation_candles."""
        n_syms = len(self._curriculum_symbols)
        if self._bars_in_current_symbol >= self.symbol_rotation_candles:
            self._active_symbol_idx = (self._active_symbol_idx + 1) % n_syms
            self._bars_in_current_symbol = 0

        last_err: StopIteration | None = None
        for _ in range(n_syms):
            sym = self._curriculum_symbols[self._active_symbol_idx]
            sub = self._sub_feeds[sym]
            try:
                sub_view = sub.next_step()
                self.symbol = sym
                self.constraints = sub.constraints
                self._bars_in_current_symbol += 1

                # Enforce globally monotonic timestamp across asset switches
                candle = sub_view.candle_1m
                if (
                    self._last_emitted_ts_ms is not None
                    and candle.ts_ms <= self._last_emitted_ts_ms
                ):
                    shifted_ts = self._last_emitted_ts_ms + _MS_PER_MIN
                    shifted_funding = (
                        candle.funding_rate
                        if (shifted_ts % sub.constraints.funding_interval_ms) == 0
                        else 0.0
                    )
                    candle = Candle1m(
                        ts_ms=shifted_ts,
                        open=candle.open,
                        high=candle.high,
                        low=candle.low,
                        close=candle.close,
                        volume=candle.volume,
                        funding_rate=shifted_funding,
                        spread_bps=candle.spread_bps,
                    )
                    is_funding = (shifted_ts % sub.constraints.funding_interval_ms) == 0
                else:
                    is_funding = sub_view.is_funding_step

                self._last_emitted_ts_ms = candle.ts_ms
                self._last_emitted_close = candle.close
                view = MarketStepView(
                    step_idx=self._step_idx,
                    symbol=sym,
                    candle_1m=candle,
                    last_closed_5m=sub_view.last_closed_5m,
                    partial_5m=sub_view.partial_5m,
                    is_funding_step=is_funding,
                    source_mode=sub_view.source_mode,
                    regime_tag=sub_view.regime_tag,
                )
                self._step_idx += 1
                return view
            except StopIteration as exc:
                last_err = exc
                self._active_symbol_idx = (self._active_symbol_idx + 1) % n_syms
                self._bars_in_current_symbol = 0

        raise last_err or StopIteration("All multi-asset curriculum feeds exhausted")

    def next_step(self) -> MarketStepView:
        """Return next strictly causal MarketStepView with monotonic timestamps."""
        if self._is_multi_asset:
            return self._next_multi_asset_step()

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

        # Keep causal regime detector updated and use it on historical bars
        detected_regime = self._regime_detector.update(candle)
        if regime_tag is None and self.detect_historical_regime:
            regime_tag = detected_regime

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

    def get_state(self) -> dict[str, Any]:
        """Serialize feed cursors, rotation index, and regime detector state for checkpointing."""
        if self._is_multi_asset:
            return {
                "is_multi_asset": True,
                "curriculum_symbols": list(self._curriculum_symbols),
                "active_symbol_idx": self._active_symbol_idx,
                "bars_in_current_symbol": self._bars_in_current_symbol,
                "step_idx": self._step_idx,
                "last_emitted_ts_ms": self._last_emitted_ts_ms,
                "last_emitted_close": self._last_emitted_close,
                "sub_feeds": {sym: sub.get_state() for sym, sub in self._sub_feeds.items()},
            }
        return {
            "is_multi_asset": False,
            "symbol": self.symbol,
            "step_idx": self._step_idx,
            "hist_cursor": self._hist_cursor,
            "last_emitted_ts_ms": self._last_emitted_ts_ms,
            "last_emitted_close": self._last_emitted_close,
            "chunk_remaining": self._chunk_remaining,
            "current_segment": self._current_segment,
            "in_synthetic_continuation": self._in_synthetic_continuation,
            "hist_shift_ms": self._hist_shift_ms,
            "stage_cursor": self._stage_cursor,
            "regime_detector": self._regime_detector.get_state(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore feed cursors, rotation index, and regime detector state from a checkpoint."""
        if self._is_multi_asset and state.get("is_multi_asset"):
            self._active_symbol_idx = int(state.get("active_symbol_idx", 0)) % len(
                self._curriculum_symbols
            )
            self._bars_in_current_symbol = int(state.get("bars_in_current_symbol", 0))
            self._step_idx = int(state.get("step_idx", 0))
            last_ts = state.get("last_emitted_ts_ms")
            self._last_emitted_ts_ms = None if last_ts is None else int(last_ts)
            last_close = state.get("last_emitted_close")
            self._last_emitted_close = None if last_close is None else float(last_close)
            sub_states = state.get("sub_feeds", {})
            if isinstance(sub_states, dict):
                for sym, sub_st in sub_states.items():
                    if sym in self._sub_feeds and isinstance(sub_st, dict):
                        self._sub_feeds[sym].set_state(sub_st)
            self.symbol = self._curriculum_symbols[self._active_symbol_idx]
            self.constraints = self._sub_feeds[self.symbol].constraints
            return

        self._step_idx = int(state.get("step_idx", 0))
        self._hist_cursor = min(len(self._hist_candles), max(0, int(state.get("hist_cursor", 0))))
        last_ts = state.get("last_emitted_ts_ms")
        self._last_emitted_ts_ms = None if last_ts is None else int(last_ts)
        last_close = state.get("last_emitted_close")
        self._last_emitted_close = None if last_close is None else float(last_close)
        self._chunk_remaining = max(0, int(state.get("chunk_remaining", 0)))
        seg = str(state.get("current_segment", self._current_segment))
        if seg in ("historical", "synthetic"):
            self._current_segment = seg  # type: ignore[assignment]
        self._in_synthetic_continuation = bool(state.get("in_synthetic_continuation", False))
        self._hist_shift_ms = int(state.get("hist_shift_ms", 0))
        self._stage_cursor = int(state.get("stage_cursor", 0)) % max(1, len(self._stages))
        reg_state = state.get("regime_detector")
        if isinstance(reg_state, dict):
            self._regime_detector.set_state(reg_state)
        if self._last_emitted_ts_ms is not None:
            self._synthetic_gen.reanchor_ts(self._last_emitted_ts_ms + _MS_PER_MIN)
        if self._last_emitted_close is not None:
            self._synthetic_gen.reanchor_price(self._last_emitted_close)

    def __iter__(self) -> Iterator[MarketStepView]:
        return self

    def __next__(self) -> MarketStepView:
        return self.next_step()
