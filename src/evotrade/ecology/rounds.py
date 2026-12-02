"""Episodic infinite-rounds (levels/seasons) engine over real multi-timeframe history."""

from __future__ import annotations

import copy
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from evotrade.breeds.genome_ops import random_genome
from evotrade.core.config import ArenaConfig, RoundsConfig
from evotrade.core.rng import derive_seed, make_numpy_rng
from evotrade.core.types import (
    AccountState,
    BreedType,
    Candle1m,
    MarketStepView,
    RegimeTag,
)
from evotrade.data.cache import cache_path, load_offline_fixture, read_cache
from evotrade.data.regime_detector import CausalOnlineRegimeDetector
from evotrade.data.timeframe_utils import (
    NATIVE_TIMEFRAME_MS,
    estimate_round_duration,
    normalize_timeframe,
    parse_timeframe_ms,
    resample_ohlcv_df,
    resolve_native_ccxt_timeframe,
)
from evotrade.ecology.metabolism import check_death
from evotrade.ecology.population import BotRecord, VitalEvent
from evotrade.evolution.fitness import compute_fitness_breakdown
from evotrade.evolution.selection import plan_breed_allocations, reproduce_offspring
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.timeframe import TimeframeAligner

_MS_PER_DAY = 86_400_000


def _iso_date(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d %H:%M")


def _df_to_bars(df: pd.DataFrame, interval_ms: int) -> list[Candle1m]:
    bars: list[Candle1m] = []
    for row in df.itertuples(index=False):
        o = float(row.open)
        h = float(row.high)
        lo = float(row.low)
        c = float(row.close)
        bars.append(
            Candle1m(
                ts_ms=int(row.ts_ms),
                open=o,
                high=max(h, o, c),
                low=min(lo, o, c),
                close=c,
                volume=max(0.0, float(row.volume)),
                funding_rate=float(getattr(row, "funding_rate", 0.0)),
                spread_bps=max(0.0, float(getattr(row, "spread_bps", 2.0))),
                interval_ms=interval_ms,
            )
        )
    return bars


def load_real_bars_for_timeframe(
    symbol: str,
    timeframe: str,
    *,
    cache_dir: Path | str = "data/cache",
    fixtures_dir: Path | str | None = "data/fixtures",
    exchange_id: str = "binanceusdm",
    cache_format: str = "parquet",
) -> tuple[list[Candle1m], str]:
    """Load real historical OHLCV for `symbol`, resampling from finer cache/fixtures as needed.

    Automatically adapts to whatever real data exists on disk (preferring cached target TF,
    then finer cached TFs resampled causally, then bundled offline fixtures).
    """
    target_tf = normalize_timeframe(timeframe)
    target_ms = parse_timeframe_ms(target_tf)
    native_tf, _ = resolve_native_ccxt_timeframe(target_tf)

    # Search order: target native TF first, then finer native TFs (closest first)
    finer_tfs = sorted(
        (tf for tf, ms in NATIVE_TIMEFRAME_MS.items() if ms <= target_ms),
        key=lambda tf: NATIVE_TIMEFRAME_MS[tf],
        reverse=True,
    )
    if native_tf in finer_tfs:
        finer_tfs.remove(native_tf)
        finer_tfs.insert(0, native_tf)

    exchanges = [exchange_id, "binance" if exchange_id == "binanceusdm" else "binanceusdm"]
    best_df: pd.DataFrame | None = None
    best_source = "none"

    cache_root = Path(cache_dir)
    fmt_lit: Literal["parquet", "feather"] = (
        "feather" if str(cache_format).lower() == "feather" else "parquet"
    )
    for ex in exchanges:
        for src_tf in finer_tfs:
            c_path = cache_path(cache_root, ex, symbol, timeframe=src_tf, fmt=fmt_lit)
            if not c_path.is_file():
                continue
            try:
                src_ms = NATIVE_TIMEFRAME_MS[src_tf]
                df_raw = read_cache(c_path, interval_ms=src_ms)
                if df_raw.empty:
                    continue
                df_res = resample_ohlcv_df(df_raw, target_tf) if src_ms < target_ms else df_raw
                if best_df is None or len(df_res) > len(best_df):
                    best_df = df_res
                    best_source = f"cache:{ex}:{src_tf}"
            except Exception:
                continue

    if best_df is None or best_df.empty:
        # Fallback to bundled offline 1m fixtures resampled to target_tf
        try:
            fx_dir = Path(fixtures_dir) if fixtures_dir is not None else None
            df_fix = load_offline_fixture(symbol, fixtures_dir=fx_dir, fmt="parquet")
            if not df_fix.empty:
                best_df = resample_ohlcv_df(df_fix, target_tf) if target_ms > 60_000 else df_fix
                best_source = "fixture:1m"
        except FileNotFoundError:
            best_df = pd.DataFrame()

    if best_df is None or best_df.empty:
        return [], best_source
    return _df_to_bars(best_df, interval_ms=target_ms), best_source


@dataclass(slots=True)
class RoundWindow:
    """Concrete historical slice assigned to a single evolutionary round."""

    round_number: int
    symbol: str
    timeframe: str
    bar_interval_ms: int
    source: str
    warmup_bars: list[Candle1m]
    round_bars: list[Candle1m]
    start_ts_ms: int
    end_ts_ms: int
    requested_days: float
    effective_days: float


class HistoricalWindowSampler:
    """Shuffle-bag sampler extracting non-overlapping/jittered real windows excluding OOS."""

    def __init__(
        self,
        config: ArenaConfig,
        rounds_cfg: RoundsConfig,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.rounds_cfg = rounds_cfg
        self.seed = int(seed)
        self.timeframe = normalize_timeframe(rounds_cfg.timeframe)
        self.bar_interval_ms = parse_timeframe_ms(self.timeframe)

        self._bars_by_symbol: dict[str, list[Candle1m]] = {}
        self._source_by_symbol: dict[str, str] = {}
        self._availability: dict[str, dict[str, Any]] = {}
        self._bag: list[tuple[str, int, int]] = []
        self._bag_cycle: int = 0
        self._load_all_symbols()

    @property
    def availability(self) -> dict[str, dict[str, Any]]:
        """Per-symbol available real historical coverage (bars, days, date span, source)."""
        return copy.deepcopy(self._availability)

    def _load_all_symbols(self) -> None:
        fix_path = Path(self.config.data.fixture_path)
        fixtures_dir = fix_path.parent if fix_path.parent.exists() else Path("data/fixtures")
        symbols = list(self.rounds_cfg.symbols) or [self.config.sim.symbol]

        for sym in symbols:
            bars, source = load_real_bars_for_timeframe(
                symbol=sym,
                timeframe=self.timeframe,
                cache_dir=self.config.data.cache_dir,
                fixtures_dir=fixtures_dir,
                exchange_id=self.config.data.exchange_id,
                cache_format=self.config.data.cache_format,
            )
            if not bars:
                continue

            # Reserve trailing holdout_oos_days untouched when enough history exists
            holdout_bars = int(
                math.floor((self.rounds_cfg.holdout_oos_days * _MS_PER_DAY) / self.bar_interval_ms)
            )
            usable = bars
            oos_reserved_bars = 0
            if holdout_bars > 0 and len(bars) > (holdout_bars + self.rounds_cfg.warmup_bars + 40):
                usable = bars[:-holdout_bars]
                oos_reserved_bars = holdout_bars

            self._bars_by_symbol[sym] = usable
            self._source_by_symbol[sym] = source
            span_days = (len(usable) * self.bar_interval_ms) / float(_MS_PER_DAY)
            self._availability[sym] = {
                "symbol": sym,
                "source": source,
                "bars": len(usable),
                "train_bars": len(usable),
                "days": round(span_days, 2),
                "oos_reserved_bars": oos_reserved_bars,
                "oos_holdout_bars": oos_reserved_bars,
                "start_date": _iso_date(usable[0].ts_ms),
                "end_date": _iso_date(usable[-1].ts_ms),
                "first_date": _iso_date(usable[0].ts_ms),
                "last_date": _iso_date(usable[-1].ts_ms),
            }

        if not self._bars_by_symbol:
            raise ValueError(
                f"No real historical data available for symbols={symbols} "
                f"at timeframe={self.timeframe}"
            )

    def _refill_bag(self) -> None:
        rng = make_numpy_rng(self.seed, "round_bag", self._bag_cycle)
        self._bag_cycle += 1
        target_bars = max(
            16,
            int(math.floor((self.rounds_cfg.period_days * _MS_PER_DAY) / self.bar_interval_ms)),
        )
        req_warmup = int(self.rounds_cfg.warmup_bars)

        candidates: list[tuple[str, int, int]] = []
        for sym, bars in self._bars_by_symbol.items():
            n = len(bars)
            if n < 24:
                continue
            # Adapt cleanly if available real history is shorter than requested period_days
            eff_warmup = min(req_warmup, max(8, n // 5))
            max_round_len = max(16, n - eff_warmup)
            eff_len = min(target_bars, max_round_len)

            # Random phase offset on cycle >= 1 so infinite rounds never see identical cuts
            slack = max(0, max_round_len - eff_len)
            phase = int(rng.integers(0, min(slack + 1, max(1, eff_len // 2)))) if slack > 0 else 0

            start = eff_warmup + phase
            while start + eff_len <= n:
                candidates.append((sym, start, start + eff_len))
                start += eff_len

            if not any(c[0] == sym for c in candidates):
                candidates.append((sym, eff_warmup, eff_warmup + eff_len))

        if not candidates:
            sym0 = next(iter(self._bars_by_symbol))
            bars0 = self._bars_by_symbol[sym0]
            w = min(req_warmup, max(4, len(bars0) // 4))
            candidates.append((sym0, w, len(bars0)))

        order = rng.permutation(len(candidates))
        self._bag = [candidates[int(i)] for i in order]

    def sample_window(self, round_number: int) -> RoundWindow:
        """Pop the next randomized real historical window from the shuffle bag."""
        if not self._bag:
            self._refill_bag()
        sym, start_idx, end_idx = self._bag.pop()
        bars = self._bars_by_symbol[sym]
        w_start = max(0, start_idx - int(self.rounds_cfg.warmup_bars))
        warmup_slice = bars[w_start:start_idx]
        round_slice = bars[start_idx:end_idx]
        eff_days = (len(round_slice) * self.bar_interval_ms) / float(_MS_PER_DAY)
        return RoundWindow(
            round_number=int(round_number),
            symbol=sym,
            timeframe=self.timeframe,
            bar_interval_ms=self.bar_interval_ms,
            source=self._source_by_symbol[sym],
            warmup_bars=warmup_slice,
            round_bars=round_slice,
            start_ts_ms=round_slice[0].ts_ms,
            end_ts_ms=round_slice[-1].ts_ms,
            requested_days=float(self.rounds_cfg.period_days),
            effective_days=round(eff_days, 2),
        )


@dataclass(slots=True)
class BotCareerRecord:
    """Multi-round career tracker for enduring veteran genomes."""

    bot_id: str
    breed: str
    genome_hash: str
    rounds_played: int = 0
    rounds_survived: int = 0
    fitness_sum: float = 0.0
    best_equity: float = 100.0
    last_equity: float = 100.0
    last_round: int = 0

    @property
    def avg_fitness(self) -> float:
        return self.fitness_sum / float(max(1, self.rounds_played))


class EpisodicRoundEngine:
    """Drives infinite Battle-Royale rounds on real windows with end-of-round evolution."""

    def __init__(self, runner: Any, rounds_cfg: RoundsConfig | None = None) -> None:
        self.runner = runner
        self.rounds_cfg: RoundsConfig = (
            rounds_cfg.model_copy(deep=True)
            if rounds_cfg is not None
            else runner.config.rounds.model_copy(deep=True)
        )
        self.sampler = HistoricalWindowSampler(
            config=runner.config,
            rounds_cfg=self.rounds_cfg,
            seed=derive_seed(runner.seed, "episodic_rounds"),
        )
        self._aligner = TimeframeAligner(base_interval_ms=self.sampler.bar_interval_ms)
        self._regime_detector = CausalOnlineRegimeDetector()

        self.round_number: int = 0
        self._current_window: RoundWindow | None = None
        self._bar_cursor: int = 0
        self._last_bar: Candle1m | None = None
        self._round_started_wall: float = time.perf_counter()
        self._eliminated: list[bool] = [False] * len(self.runner.population.bots)
        self._regime_counts: dict[str, int] = {}
        self.rounds_history: deque[dict[str, Any]] = deque(maxlen=100)
        self._careers: dict[str, BotCareerRecord] = {}
        self._stop_after_current_round: bool = False

        self.start_next_round()

    @property
    def current_window(self) -> RoundWindow | None:
        return self._current_window

    @property
    def last_bar(self) -> Candle1m | None:
        return self._last_bar

    def set_stop_after_round(self, flag: bool) -> bool:
        self._stop_after_current_round = bool(flag)
        return self._stop_after_current_round

    def reconfigure(self, new_cfg: RoundsConfig, *, restart_now: bool = True) -> dict[str, Any]:
        """Update period, timeframe, symbols, or turbo mode and optionally start a fresh round."""
        data_changed = (
            new_cfg.timeframe != self.rounds_cfg.timeframe
            or abs(float(new_cfg.period_days) - float(self.rounds_cfg.period_days)) > 1e-6
            or list(new_cfg.symbols) != list(self.rounds_cfg.symbols)
            or abs(float(new_cfg.holdout_oos_days) - float(self.rounds_cfg.holdout_oos_days)) > 1e-6
            or int(new_cfg.warmup_bars) != int(self.rounds_cfg.warmup_bars)
        )
        self.rounds_cfg = new_cfg.model_copy(deep=True)
        self.runner.config = self.runner.config.model_copy(update={"rounds": self.rounds_cfg})
        if data_changed or restart_now:
            self.sampler = HistoricalWindowSampler(
                config=self.runner.config,
                rounds_cfg=self.rounds_cfg,
                seed=derive_seed(self.runner.seed, "episodic_rounds", self.round_number + 1),
            )
            self.start_next_round()
        return self.get_status()

    def start_next_round(self) -> dict[str, Any]:
        """Sample next real window, reset all bots to initial capital, and pre-warmup."""
        self.round_number += 1
        win = self.sampler.sample_window(self.round_number)
        self._current_window = win
        self._bar_cursor = 0
        self._last_bar = None
        self._round_started_wall = time.perf_counter()
        self._regime_counts = {}

        # Reset simulator & all 144 bots cleanly to 100 USDT for fair apple-to-apple start
        init_cap = float(self.runner.config.sim.initial_capital)
        new_constraints = resolve_pair_constraints(win.symbol, self.runner.config.sim)
        self.runner.constraints = new_constraints
        self.runner.sim.constraints = new_constraints
        self.runner.sim.reset_slots(list(range(len(self.runner.population.bots))), init_cap)
        self.runner.sim._vol_estimator.reset()
        self.runner.population.sync_accounts_from_sim(self.runner.sim)
        self.runner._active_symbol = win.symbol
        self.runner._asset_switches_total += 1 if self.round_number > 1 else 0
        self.runner._prev_step = None
        self.runner._pending_decisions = None
        self.runner._pending_timings = []
        self.runner._recent_trades.clear()
        self.runner.population.equity_curve_history.clear()

        self._eliminated = [False] * len(self.runner.population.bots)
        for b in self.runner.population.bots:
            b.age_candles = 0
            b.closed_trades = 0
            b.rolling_trade_returns.clear()
            b.rolling_equities = deque([init_cap])
            b.recent_trades.clear()
            b.fitness = 0.0
            b.last_breakdown = None
            b.metabolic_drained = False
            b.last_metabolic_drain = 0.0

        # Silent causal pre-warmup on real bars preceding the round window
        self.runner.feature_pipeline.reset()
        self._aligner.reset(base_interval_ms=win.bar_interval_ms)
        self._regime_detector.reset()

        last_buf_idx = 0
        last_view: MarketStepView | None = None
        for idx, bar in enumerate(win.warmup_bars):
            reg = self._regime_detector.update(bar)
            last_5m, partial_5m = self._aligner.push(bar)
            view = MarketStepView(
                step_idx=idx,
                symbol=win.symbol,
                candle_1m=bar,
                last_closed_5m=last_5m,
                partial_5m=partial_5m,
                is_funding_step=(bar.funding_rate != 0.0),
                source_mode="historical",
                regime_tag=reg,
            )
            last_buf_idx = self.runner.feature_pipeline.push_step(view)
            self.runner.sim.seed_volatility(bar)
            last_view = view

        # Prime initial decisions from the end of pre-warmup (or first bar on step 0)
        if last_view is not None:
            self.runner._prev_step = last_view
            causal_atr = (
                self.runner.sim.causal_atr
                if self.runner.sim.causal_atr > 0.0
                else self.runner.feature_pipeline.atr
            )
            self.runner._pending_decisions, self.runner._pending_timings = (
                self.runner._evaluate_population(
                    buf_idx=last_buf_idx,
                    current_price=last_view.candle_1m.close,
                    causal_atr=causal_atr,
                )
            )

        return self.get_status()

    def _finish_round_and_reproduce(self) -> dict[str, Any]:
        """Settle open positions, rank survivors, update career stats, and breed next generation."""
        win = self._current_window
        assert win is not None
        runner = self.runner
        pop = runner.population
        eco_cfg = runner.config.ecology
        n_pop = len(pop.bots)
        last_bar = win.round_bars[-1]

        # 1. Close open positions cleanly mark-to-market at round's final close
        settle_reports = runner.sim.switch_asset(
            new_constraints=runner.constraints,
            close_price=last_bar.close,
            step_idx=runner._steps_executed,
            ts_ms=last_bar.ts_ms,
            bot_ids=[b.bot_id for b in pop.bots],
        )
        runner._record_step_trades(settle_reports)
        pop.sync_accounts_from_sim(runner.sim)

        # 2. Compute end-of-round fitness with adaptive minimum-trade shrinkage
        min_round_trades = max(3, min(25, len(win.round_bars) // 25))
        round_eco_cfg = eco_cfg.model_copy(
            update={"trade_count_shrinkage_k": float(max(6, min_round_trades))}
        )

        survivors: list[BotRecord] = []
        for i, b in enumerate(pop.bots):
            rep = settle_reports[i]
            if rep.closed_trade_returns:
                for ret in rep.closed_trade_returns:
                    b.rolling_trade_returns.append((runner._steps_executed, float(ret)))
                b.closed_trades += len(rep.closed_trade_returns)

            # Recompute round drawdown & anti-gambling fitness
            peak = 0.0
            max_dd = 0.0
            for eq in b.rolling_equities:
                if eq > peak:
                    peak = eq
                elif peak > 0.0:
                    dd = (peak - eq) / peak
                    if dd > max_dd:
                        max_dd = dd

            rets = [r for _, r in b.rolling_trade_returns]
            bd = compute_fitness_breakdown(
                trade_returns=rets,
                max_drawdown=max_dd,
                closed_trades=len(rets),
                bloat_penalty=b.bloat_penalty,
                config=round_eco_cfg,
            )
            b.last_breakdown = bd
            # Penalize bots that stayed completely passive (0 trades)
            inactivity_pen = 0.35 if b.closed_trades < min_round_trades else 0.0
            b.fitness = float(bd.score - inactivity_pen)
            b.mature = (not self._eliminated[i]) and (b.closed_trades >= min_round_trades)

            if not self._eliminated[i] and b.account.equity >= eco_cfg.min_tradable_equity:
                survivors.append(b)

            # Update career record
            career = self._careers.get(b.bot_id)
            if career is None:
                career = BotCareerRecord(
                    bot_id=b.bot_id,
                    breed=b.breed.value,
                    genome_hash=b.genome_hash,
                )
                self._careers[b.bot_id] = career
            career.rounds_played += 1
            if not self._eliminated[i]:
                career.rounds_survived += 1
            career.fitness_sum += b.fitness
            career.best_equity = max(career.best_equity, float(b.account.equity))
            career.last_equity = float(b.account.equity)
            career.last_round = self.round_number

        # Dominant regime of the round for Cryobank archiving
        if self._regime_counts:
            dom_regime_str = max(self._regime_counts.items(), key=lambda kv: kv[1])[0]
            dom_regime = RegimeTag(dom_regime_str)
        else:
            dom_regime = RegimeTag.SIDEWAYS

        ranked_survivors = sorted(
            survivors,
            key=lambda b: (-b.fitness, -b.account.equity, b.slot_idx),
        )
        for b in ranked_survivors[: max(6, eco_cfg.cryobank_capacity_per_regime // 2)]:
            runner.cryobank.archive(
                regime=dom_regime,
                breed=b.breed,
                genome=b.agent.export_genome(),
                fitness=b.fitness,
                bot_id=b.bot_id,
                generation=b.generation,
                step_idx=runner._steps_executed,
                parent_ids=b.parent_ids,
                closed_trades=b.closed_trades,
            )

        all_eqs = [float(b.account.equity) for b in pop.bots]
        best_bot = (
            ranked_survivors[0]
            if ranked_survivors
            else max(pop.bots, key=lambda b: b.fitness)
        )
        round_elapsed = max(0.01, time.perf_counter() - self._round_started_wall)

        summary = {
            "round_number": self.round_number,
            "symbol": win.symbol,
            "timeframe": win.timeframe,
            "start_date": _iso_date(win.start_ts_ms),
            "end_date": _iso_date(win.end_ts_ms),
            "window_start": _iso_date(win.start_ts_ms),
            "window_end": _iso_date(win.end_ts_ms),
            "bars": len(win.round_bars),
            "bars_executed": len(win.round_bars),
            "effective_days": win.effective_days,
            "dominant_regime": dom_regime.value,
            "survivors_count": len(survivors),
            "eliminated_count": n_pop - len(survivors),
            "population_size": n_pop,
            "mean_equity": round(float(np.mean(all_eqs)), 2) if all_eqs else 100.0,
            "max_equity": round(float(np.max(all_eqs)), 2) if all_eqs else 100.0,
            "best_bot_id": best_bot.bot_id,
            "best_breed": best_bot.breed.value,
            "best_fitness": round(float(best_bot.fitness), 4),
            "duration_sec": round(round_elapsed, 2),
            "data_source": win.source,
        }
        self.rounds_history.append(summary)

        # 3. Generational Reproduction: Elitism + Crossover/Mutation + Explorers
        self._repopulate_next_generation(
            ranked_survivors=ranked_survivors,
            dom_regime=dom_regime,
            step_idx=runner._steps_executed,
            ts_ms=last_bar.ts_ms,
        )

        # 4. Optional auto-checkpoint every K completed rounds
        auto_every = int(self.rounds_cfg.auto_checkpoint_every_rounds)
        if auto_every > 0 and (self.round_number % auto_every) == 0:
            ckpt_path = Path(runner.config.server.checkpoint_dir) / "auto_round_latest.json.gz"
            runner.save_checkpoint(ckpt_path, name="auto_round_latest")

        return summary

    def _repopulate_next_generation(
        self,
        *,
        ranked_survivors: list[BotRecord],
        dom_regime: RegimeTag,
        step_idx: int,
        ts_ms: int,
    ) -> None:
        runner = self.runner
        pop = runner.population
        eco_cfg = runner.config.ecology
        n_pop = pop.total_population
        rng = make_numpy_rng(runner.seed, "round_repop", self.round_number)
        init_cap = float(runner.config.sim.initial_capital)

        by_breed_surv: dict[BreedType, list[BotRecord]] = {br: [] for br in pop.enabled_breeds}
        for b in ranked_survivors:
            by_breed_surv[b.breed].append(b)

        # Phase A: Elitism (preserve top survivors per breed + global top elites up to elite_pct)
        target_elites = max(
            len(pop.enabled_breeds), round(n_pop * float(self.rounds_cfg.elite_pct))
        )
        elites: list[BotRecord] = []
        elite_ids: set[str] = set()
        # Guarantee at least 1 elite per breed when available
        for br in pop.enabled_breeds:
            if by_breed_surv[br]:
                top_b = by_breed_surv[br][0]
                elites.append(top_b)
                elite_ids.add(top_b.bot_id)
        for b in ranked_survivors:
            if len(elites) >= target_elites:
                break
            if b.bot_id not in elite_ids:
                elites.append(b)
                elite_ids.add(b.bot_id)

        # Prepare breed counts & parent pools
        counts: dict[BreedType, int] = {br: 0 for br in pop.enabled_breeds}
        for e in elites:
            counts[e.breed] += 1

        breed_scores: dict[BreedType, float] = {}
        parent_pools: dict[BreedType, list[tuple[str, dict[str, Any], float, int]]] = {}
        cryo_pools: dict[BreedType, list[tuple[str, dict[str, Any], float, int]]] = {}
        for br in pop.enabled_breeds:
            surv_list = by_breed_surv[br]
            parent_pools[br] = [
                (b.bot_id, b.agent.export_genome(), float(b.fitness), int(b.generation))
                for b in surv_list
            ]
            cryo_pools[br] = [
                (e.bot_id, e.genome, float(e.fitness), int(e.generation))
                for e in runner.cryobank.get_entries(regime=dom_regime, breed=br)
            ] or [
                (e.bot_id, e.genome, float(e.fitness), int(e.generation))
                for e in runner.cryobank.get_entries(regime=None, breed=br)
            ]
            breed_scores[br] = float(np.mean([b.fitness for b in surv_list])) if surv_list else -1.0

        remaining_slots = n_pop - len(elites)
        target_breeds = plan_breed_allocations(
            current_counts=counts,
            n_slots=remaining_slots,
            breed_scores=breed_scores,
            floors=pop.breed_floors,
            rng=rng,
        )
        n_explorers = min(remaining_slots, round(n_pop * float(self.rounds_cfg.explorer_pct)))

        next_bots: list[BotRecord] = []
        # Keep elite BotRecords intact (resetting account to 100 USDT while preserving identity!)
        for slot_idx, elite in enumerate(elites):
            elite.slot_idx = slot_idx
            elite.account = AccountState(
                wallet_balance=init_cap,
                equity=init_cap,
                peak_equity=init_cap,
                entry_wallet_balance=init_cap,
            )
            next_bots.append(elite)

        # Spawn offspring + fresh explorers for remaining slots
        for offset, br in enumerate(target_breeds):
            slot_idx = len(elites) + offset
            is_explorer = offset >= (remaining_slots - n_explorers)
            child_seed = derive_seed(runner.seed, "round_child", self.round_number, slot_idx)
            if is_explorer:
                child_g = random_genome(br, seed=child_seed, config=pop.breeds_config)
                parent_ids: tuple[str, ...] = ()
                gen = 1
            else:
                child_g, parent_ids, gen = reproduce_offspring(
                    target_breed=br,
                    mature_candidates=parent_pools[br],
                    fallback_candidates=(),
                    cryobank_candidates=cryo_pools[br],
                    config=eco_cfg,
                    breeds_config=pop.breeds_config,
                    seed=child_seed,
                    small_mutation_rate=runner.control_state.small_mutation_rate,
                    large_mutation_rate=runner.control_state.large_mutation_rate,
                    crossover_rate=runner.control_state.crossover_rate,
                )
            rec = pop._make_spawned_record(
                slot_idx=slot_idx,
                breed=br,
                genome=child_g,
                parent_ids=parent_ids,
                generation=gen,
                step_idx=step_idx,
                ts_ms=ts_ms,
                event_type="birth",
            )
            next_bots.append(rec)

        pop.bots = next_bots

    @staticmethod
    def bar_to_candle_dict(bar: Candle1m) -> dict[str, Any]:
        return {
            "ts_ms": int(bar.ts_ms),
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume),
            "spread_bps": float(bar.spread_bps),
            "funding_rate": float(bar.funding_rate),
        }

    def step(
        self,
        *,
        publish_telemetry: bool = True,
        measured_steps_per_sec: float = 20.0,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Advance the active round by 1 bar. Returns (telemetry_or_none, round_just_completed)."""
        win = self._current_window
        if win is None:
            self.start_next_round()
            win = self._current_window
            assert win is not None

        runner = self.runner
        pop = runner.population
        eco_cfg = runner.config.ecology

        bar = win.round_bars[self._bar_cursor]
        self._last_bar = bar
        self._bar_cursor += 1
        reg = self._regime_detector.update(bar)
        self._regime_counts[reg.value] = self._regime_counts.get(reg.value, 0) + 1
        last_5m, partial_5m = self._aligner.push(bar)
        step_view = MarketStepView(
            step_idx=runner._steps_executed,
            symbol=win.symbol,
            candle_1m=bar,
            last_closed_5m=last_5m,
            partial_5m=partial_5m,
            is_funding_step=(bar.funding_rate != 0.0),
            source_mode="historical",
            regime_tag=reg,
        )

        step_deaths = 0
        if runner._prev_step is None or runner._pending_decisions is None:
            buf_idx = runner.feature_pipeline.push_step(step_view)
            runner.sim.seed_volatility(bar)
        else:
            reports = runner.sim.step(
                decisions=runner._pending_decisions,
                timing_genes=runner._pending_timings,
                prev_close=runner._prev_step.candle_1m.close,
                candle_next=bar,
                step_idx=step_view.step_idx,
                is_funding_step=step_view.is_funding_step,
                bot_ids=[b.bot_id for b in pop.bots],
            )
            runner._record_step_trades(reports)
            pop.sync_accounts_from_sim(runner.sim)

            for i, (b, rep) in enumerate(zip(pop.bots, reports, strict=True)):
                if self._eliminated[i]:
                    continue
                b.age_candles += 1
                b.update_metrics(
                    step_idx=step_view.step_idx,
                    closed_returns=rep.closed_trade_returns,
                    config=eco_cfg,
                )
                reason = check_death(
                    account=b.account,
                    age_candles=b.age_candles,
                    dd_threshold=eco_cfg.critical_drawdown_pct,
                    min_tradable_equity=eco_cfg.min_tradable_equity,
                    metabolic_drained=False,
                )
                if reason is not None:
                    self._eliminated[i] = True
                    runner.sim.liquidated[i] = True
                    b.account.liquidated = True
                    step_deaths += 1
                    pop.deaths_total += 1
                    pop.death_counts_by_reason[reason.value] = (
                        pop.death_counts_by_reason.get(reason.value, 0) + 1
                    )
                    pop._recent_death_steps.append(step_view.step_idx)
                    pop.genealogy_log.append(
                        VitalEvent(
                            event_type="death",
                            step_idx=step_view.step_idx,
                            ts_ms=bar.ts_ms,
                            bot_id=b.bot_id,
                            breed=b.breed,
                            parent_ids=b.parent_ids,
                            generation=b.generation,
                            reason=reason.value,
                            final_equity=float(b.account.equity),
                            fitness=float(b.fitness),
                        )
                    )

            buf_idx = runner.feature_pipeline.push_step(step_view)

        pop.record_equity_point(step_view.step_idx, bar.ts_ms)
        causal_atr = (
            runner.sim.causal_atr
            if runner.sim.causal_atr > 0.0
            else runner.feature_pipeline.atr
        )
        runner._pending_decisions, runner._pending_timings = runner._evaluate_population(
            buf_idx=buf_idx,
            current_price=bar.close,
            causal_atr=causal_atr,
        )
        runner._prev_step = step_view
        runner._prev_regime = reg
        runner._steps_executed += 1

        round_completed = self._bar_cursor >= len(win.round_bars)
        if round_completed:
            self._finish_round_and_reproduce()
            if self.rounds_cfg.infinite_rounds and not self._stop_after_current_round:
                self.start_next_round()
            else:
                self._stop_after_current_round = False
                runner.control_state.set_paused(True)

        if not publish_telemetry:
            return None, round_completed

        tel = runner._build_telemetry(
            step_view=step_view,
            regime=reg,
            step_stats={
                "deaths": step_deaths,
                "natural_deaths": step_deaths,
                "displacements": 0,
                "respawns": 0,
                "cryobank_injected": 0,
            },
        )
        tel["round_status"] = self.get_status(measured_steps_per_sec=measured_steps_per_sec)
        runner._last_telemetry = tel
        runner.telemetry_buffer.publish(tel)
        return copy.deepcopy(tel), round_completed

    def complete_current_round_turbo(
        self,
        *,
        measured_steps_per_sec: float = 100.0,
    ) -> dict[str, Any]:
        """Run the remainder of the active round at maximum unthrottled speed."""
        if self._current_window is None:
            self.start_next_round()
        assert self._current_window is not None
        remaining = max(0, len(self._current_window.round_bars) - self._bar_cursor)
        t0 = time.perf_counter()
        executed = 0
        for i in range(remaining):
            is_last = i == (remaining - 1)
            eff_sps = (
                max(1.0, executed / max(1e-6, time.perf_counter() - t0))
                if executed >= 10
                else measured_steps_per_sec
            )
            _, done = self.step(publish_telemetry=is_last, measured_steps_per_sec=eff_sps)
            executed += 1
            if done:
                break
        final_sps = (
            max(1.0, executed / max(1e-6, time.perf_counter() - t0))
            if executed >= 5
            else measured_steps_per_sec
        )
        return self.get_status(measured_steps_per_sec=final_sps)

    def get_top_careers(self, limit: int = 15) -> list[dict[str, Any]]:
        """Return multi-round veteran bots ranked by survival & average fitness."""
        ordered = sorted(
            self._careers.values(),
            key=lambda c: (-c.rounds_survived, -c.avg_fitness, -c.best_equity),
        )[: max(1, int(limit))]
        return [
            {
                "bot_id": c.bot_id,
                "breed": c.breed,
                "genome_hash": c.genome_hash,
                "rounds_played": c.rounds_played,
                "rounds_survived": c.rounds_survived,
                "avg_fitness": round(c.avg_fitness, 4),
                "best_equity": round(c.best_equity, 2),
                "last_equity": round(c.last_equity, 2),
                "last_round": c.last_round,
            }
            for c in ordered
        ]

    def get_status(self, measured_steps_per_sec: float = 20.0) -> dict[str, Any]:
        """Return complete JSON-serializable status of the active round & history."""
        win = self._current_window
        total_bars = len(win.round_bars) if win is not None else 0
        bars_done = min(self._bar_cursor, total_bars)
        remaining = max(0, total_bars - bars_done)
        progress_pct = (bars_done / float(total_bars)) if total_bars > 0 else 0.0
        alive_count = sum(1 for dead in self._eliminated if not dead)
        rate = max(1.0, float(measured_steps_per_sec))
        eta_sec = remaining / rate

        est = estimate_round_duration(
            period_days=self.rounds_cfg.period_days,
            timeframe=self.rounds_cfg.timeframe,
            steps_per_sec=rate,
            turbo_steps_per_sec=max(rate, 100.0),
            turbo=self.rounds_cfg.turbo_round,
        )

        return {
            "enabled": True,
            "round_number": self.round_number,
            "symbol": win.symbol if win is not None else self.runner.active_symbol,
            "timeframe": self.rounds_cfg.timeframe,
            "bar_interval_ms": self.sampler.bar_interval_ms,
            "period_days": self.rounds_cfg.period_days,
            "effective_days": (
                win.effective_days if win is not None else self.rounds_cfg.period_days
            ),
            "window_start": _iso_date(win.start_ts_ms) if win is not None else "",
            "window_end": _iso_date(win.end_ts_ms) if win is not None else "",
            "data_source": win.source if win is not None else "",
            "bars_done": bars_done,
            "bars_total": total_bars,
            "progress_pct": round(progress_pct, 4),
            "alive_count": alive_count,
            "eliminated_count": len(self._eliminated) - alive_count,
            "population_size": len(self._eliminated),
            "eta_seconds": round(eta_sec, 1),
            "turbo_round": self.rounds_cfg.turbo_round,
            "infinite_rounds": self.rounds_cfg.infinite_rounds,
            "symbols": list(self.rounds_cfg.symbols),
            "holdout_oos_days": self.rounds_cfg.holdout_oos_days,
            "elite_pct": self.rounds_cfg.elite_pct,
            "explorer_pct": self.rounds_cfg.explorer_pct,
            "estimate": est,
            "availability": self.sampler.availability,
            "history": list(self.rounds_history),
            "top_careers": self.get_top_careers(limit=15),
        }


__all__ = [
    "BotCareerRecord",
    "EpisodicRoundEngine",
    "HistoricalWindowSampler",
    "RoundWindow",
    "load_real_bars_for_timeframe",
]
