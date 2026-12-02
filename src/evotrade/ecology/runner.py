"""Ecology ArenaRunner, live control state, and thread-safe snapshot/delta telemetry buffer."""

from __future__ import annotations

import copy
import math
import threading
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evotrade.breeds.base import encode_agent_states_batch
from evotrade.breeds.explain import explain_genome
from evotrade.breeds.registry import BreedRegistry
from evotrade.core.config import ArenaConfig, resolve_torch_device
from evotrade.core.interfaces import BatchedBreedEvaluator, DataFeed
from evotrade.core.rng import spawn_seed_streams
from evotrade.core.types import (
    AgentDecision,
    BatchedDecisions,
    BreedType,
    MarketStepView,
    RegimeTag,
    StepExecutionReport,
    TimingGenes,
)
from evotrade.data.feed_manager import MarketDataFeed
from evotrade.ecology.checkpoint import load_arena_checkpoint, save_arena_checkpoint
from evotrade.ecology.metabolism import compute_metabolic_decay
from evotrade.ecology.population import PopulationManager
from evotrade.evolution.cryobank import MultiRegimeCryobank
from evotrade.evolution.fitness import compute_fitness_breakdown
from evotrade.features.ring_buffer import FeaturePipeline
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.engine import BatchedSimulatorEngine
from evotrade.sim.microstructure import MicrostructureConfig


class ArenaControlState:
    """Thread-safe live runtime controls for pause, speed, mutation rates, and synthetic feed."""

    def __init__(
        self,
        small_mutation_rate: float = 0.80,
        large_mutation_rate: float = 0.12,
        crossover_rate: float = 0.65,
    ) -> None:
        self._lock = threading.RLock()
        self._paused: bool = False
        self._speed_multiplier: float = 1.0
        self._small_mutation_rate: float = float(small_mutation_rate)
        self._large_mutation_rate: float = float(large_mutation_rate)
        self._crossover_rate: float = float(crossover_rate)
        self._pending_synthetic_params: dict[str, Any] | None = None

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def speed_multiplier(self) -> float:
        with self._lock:
            return self._speed_multiplier

    @property
    def small_mutation_rate(self) -> float:
        with self._lock:
            return self._small_mutation_rate

    @property
    def large_mutation_rate(self) -> float:
        with self._lock:
            return self._large_mutation_rate

    @property
    def crossover_rate(self) -> float:
        with self._lock:
            return self._crossover_rate

    def set_paused(self, paused: bool) -> bool:
        with self._lock:
            self._paused = bool(paused)
            return self._paused

    def set_speed(self, speed_multiplier: float) -> float:
        val = float(speed_multiplier)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"speed_multiplier must be finite and > 0, got {speed_multiplier}")
        with self._lock:
            self._speed_multiplier = val
            return self._speed_multiplier

    def set_mutation_rates(
        self,
        small_mutation_rate: float | None = None,
        large_mutation_rate: float | None = None,
        crossover_rate: float | None = None,
    ) -> dict[str, float]:
        with self._lock:
            if small_mutation_rate is not None:
                v = float(small_mutation_rate)
                if not math.isfinite(v) or not (0.0 <= v <= 1.0):
                    raise ValueError(f"small_mutation_rate must be in [0, 1], got {v}")
                self._small_mutation_rate = v
            if large_mutation_rate is not None:
                v = float(large_mutation_rate)
                if not math.isfinite(v) or not (0.0 <= v <= 1.0):
                    raise ValueError(f"large_mutation_rate must be in [0, 1], got {v}")
                self._large_mutation_rate = v
            if crossover_rate is not None:
                v = float(crossover_rate)
                if not math.isfinite(v) or not (0.0 <= v <= 1.0):
                    raise ValueError(f"crossover_rate must be in [0, 1], got {v}")
                self._crossover_rate = v
            return {
                "small_mutation_rate": self._small_mutation_rate,
                "large_mutation_rate": self._large_mutation_rate,
                "crossover_rate": self._crossover_rate,
            }

    def queue_synthetic_params(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            merged = dict(self._pending_synthetic_params or {})
            merged.update(kwargs)
            self._pending_synthetic_params = merged
            return dict(merged)

    def pop_synthetic_params(self) -> dict[str, Any] | None:
        with self._lock:
            out = self._pending_synthetic_params
            self._pending_synthetic_params = None
            return out

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "paused": self._paused,
                "speed_multiplier": self._speed_multiplier,
                "small_mutation_rate": self._small_mutation_rate,
                "large_mutation_rate": self._large_mutation_rate,
                "crossover_rate": self._crossover_rate,
            }


class TelemetryStateBuffer:
    """Thread-safe snapshot + coalesced-delta telemetry buffer for 10-15 Hz Live Stream."""

    def __init__(self, history_size: int = 128) -> None:
        self._lock = threading.RLock()
        self._seq: int = 0
        self._snapshot: dict[str, Any] = {}
        self._diff_history: deque[tuple[int, dict[str, Any]]] = deque(maxlen=max(8, history_size))

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def publish(self, state: dict[str, Any]) -> int:
        """Publish a new telemetry state and record changed top-level keys."""
        with self._lock:
            prev = self._snapshot
            diff: dict[str, Any] = {}
            for k, v in state.items():
                if k not in prev or prev[k] != v:
                    diff[k] = copy.deepcopy(v)
            self._seq += 1
            self._snapshot = copy.deepcopy(state)
            self._diff_history.append((self._seq, diff))
            return self._seq

    def publish_patch(self, updates: dict[str, Any]) -> int:
        """Atomically update top-level keys on the latest snapshot and record delta."""
        with self._lock:
            prev = self._snapshot
            diff: dict[str, Any] = {}
            next_state = copy.deepcopy(prev)
            for k, v in updates.items():
                if k not in prev or prev[k] != v:
                    v_copy = copy.deepcopy(v)
                    diff[k] = v_copy
                    next_state[k] = v_copy
            if not diff:
                return self._seq
            self._seq += 1
            self._snapshot = next_state
            self._diff_history.append((self._seq, diff))
            return self._seq

    def get_snapshot(self) -> dict[str, Any]:
        """Return latest full snapshot frame."""
        with self._lock:
            return {
                "type": "snapshot",
                "seq": self._seq,
                "payload": copy.deepcopy(self._snapshot),
            }

    def get_delta(self, since_seq: int) -> dict[str, Any]:
        """Return coalesced delta since `since_seq`, or full snapshot if too old."""
        with self._lock:
            if since_seq >= self._seq:
                return {"type": "delta", "seq": self._seq, "payload": {}}
            if not self._diff_history or since_seq < (self._diff_history[0][0] - 1):
                return self.get_snapshot()

            coalesced: dict[str, Any] = {}
            for hist_seq, diff in self._diff_history:
                if hist_seq > since_seq:
                    coalesced.update(diff)
            return {
                "type": "delta",
                "seq": self._seq,
                "payload": copy.deepcopy(coalesced),
            }


def _coerce_device(device: torch.device | str | None, default_str: str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    raw = default_str if device is None else str(device)
    if raw in ("auto", "cpu", "mps", "cuda"):
        return resolve_torch_device(raw)  # type: ignore[arg-type]
    return torch.device(raw)


class ArenaRunner:
    """Continuous causal steady-state evolution & ecology step runner."""

    def __init__(
        self,
        config: ArenaConfig | None = None,
        seed: int | None = None,
        device: torch.device | str | None = None,
        feed: DataFeed | None = None,
        sim: BatchedSimulatorEngine | None = None,
        feature_pipeline: FeaturePipeline | None = None,
    ) -> None:
        self.config = config or ArenaConfig()
        self.seed = int(self.config.seed if seed is None else seed)
        self.device = _coerce_device(device, self.config.server.device)
        self._seed_streams = spawn_seed_streams(self.seed)

        self._feed: DataFeed | None = feed
        self.constraints = resolve_pair_constraints(self.config.sim.symbol, self.config.sim)
        self.micro_config = MicrostructureConfig.from_sim_config(
            self.config.sim,
            atr_period=self.config.features.atr_period,
        )
        self.feature_pipeline = feature_pipeline or FeaturePipeline.from_config(
            self.config.features,
            device=self.device,
        )
        self.sim = sim or BatchedSimulatorEngine(
            batch_size=self.config.ecology.total_population,
            constraints=self.constraints,
            initial_capital=self.config.sim.initial_capital,
            max_leverage=self.config.sim.max_leverage,
            micro_config=self.micro_config,
        )

        self.registry = BreedRegistry(self.config.breeds)
        self.evaluators: dict[BreedType, BatchedBreedEvaluator] = {
            breed: self.registry.create_evaluator(breed, device=self.device)
            for breed in self.config.breeds.enabled_breeds
        }
        self.population = PopulationManager(
            config=self.config,
            registry=self.registry,
            seed=self._seed_streams["ecology"],
        )
        self.cryobank = MultiRegimeCryobank(
            capacity_per_regime=self.config.ecology.cryobank_capacity_per_regime,
            reinjection_pct=self.config.ecology.cryobank_reinjection_pct,
            cooldown_candles=self.config.ecology.regime_shift_cooldown_candles,
            seed=self._seed_streams["cryobank"],
            breeds_config=self.config.breeds,
            small_mutation_sigma=self.config.ecology.small_mutation_sigma,
        )
        self.control_state = ArenaControlState(
            small_mutation_rate=self.config.ecology.small_mutation_rate,
            large_mutation_rate=self.config.ecology.large_mutation_rate,
            crossover_rate=self.config.ecology.crossover_rate,
        )
        self.control = self.control_state
        self.telemetry_buffer = TelemetryStateBuffer()

        self._prev_step: MarketStepView | None = None
        self._prev_regime: RegimeTag | None = None
        self._pending_decisions: BatchedDecisions | None = None
        self._pending_timings: list[TimingGenes] = []
        self._recent_trades: deque[dict[str, Any]] = deque(maxlen=400)
        self._last_telemetry: dict[str, Any] = {}
        self._steps_executed: int = 0
        self._active_symbol: str = (
            self.config.data.curriculum_symbols[0]
            if self.config.data.curriculum_symbols
            else self.config.sim.symbol
        )
        self._asset_switches_total: int = 0

        # Publish initial state snapshot so M4 API/WS readers immediately see 144 bots
        self._publish_initial_telemetry()

    @property
    def active_symbol(self) -> str:
        """Currently active trading symbol (updates dynamically in multi-asset curriculum)."""
        return self._active_symbol

    @property
    def curriculum_symbols(self) -> tuple[str, ...]:
        """Configured multi-asset curriculum symbols (or single active symbol)."""
        if self._feed is not None and isinstance(self._feed, MarketDataFeed):
            return self._feed.curriculum_symbols
        if self.config.data.curriculum_symbols:
            return tuple(self.config.data.curriculum_symbols)
        return (self.config.sim.symbol,)

    @property
    def feed(self) -> DataFeed:
        if self._feed is None:
            self._feed = MarketDataFeed.from_config(
                self.config,
                seed=self._seed_streams["data"],
            )
        return self._feed

    def _publish_initial_telemetry(self) -> None:
        tel = self._build_telemetry(
            step_view=None,
            regime=RegimeTag.SIDEWAYS,
            step_stats={
                "deaths": 0,
                "natural_deaths": 0,
                "displacements": 0,
                "respawns": 0,
                "cryobank_injected": 0,
            },
        )
        self._last_telemetry = tel
        self.telemetry_buffer.publish(tel)

    def _evaluate_population(
        self,
        buf_idx: int,
        current_price: float,
        causal_atr: float,
    ) -> tuple[BatchedDecisions, list[TimingGenes]]:
        """Run batched inference across all living bots grouped by breed under inference_mode."""
        bots = self.population.bots
        n_pop = len(bots)
        w_max = max(b.agent.required_window for b in bots)
        market_window_t = self.feature_pipeline.get_causal_tensor(buf_idx, w_max)

        # Allocate population-wide CPU decision tensors aligned by slot index 0..N-1
        out_dir = torch.zeros((n_pop,), dtype=torch.int8)
        out_size = torch.zeros((n_pop,), dtype=torch.float32)
        out_otype = torch.zeros((n_pop,), dtype=torch.int8)
        out_offset = torch.zeros((n_pop,), dtype=torch.float32)
        out_post = torch.zeros((n_pop,), dtype=torch.bool)
        out_sl = torch.ones((n_pop,), dtype=torch.float32)
        out_tp = torch.ones((n_pop,), dtype=torch.float32)

        by_breed: dict[BreedType, list[int]] = {}
        for i, b in enumerate(bots):
            by_breed.setdefault(b.breed, []).append(i)

        with torch.inference_mode():
            for breed, slot_indices in by_breed.items():
                if not slot_indices:
                    continue
                agents = [bots[i].agent for i in slot_indices]
                accounts = [bots[i].account for i in slot_indices]
                timings = [bots[i].agent.timing_genes for i in slot_indices]
                states_t = encode_agent_states_batch(
                    accounts=accounts,
                    timings=timings,
                    current_price=current_price,
                    causal_atr=causal_atr,
                    device=self.device,
                    eps=self.config.features.eps,
                )
                bd = self.evaluators[breed].evaluate_batch(
                    agents=agents,
                    market_window=market_window_t,
                    agent_states=states_t,
                    constraints=self.constraints,
                )
                idx_t = torch.tensor(slot_indices, dtype=torch.long)
                out_dir[idx_t] = bd.direction.detach().to(device="cpu", dtype=torch.int8)
                out_size[idx_t] = bd.size_pct.detach().to(device="cpu", dtype=torch.float32)
                out_otype[idx_t] = bd.order_type.detach().to(device="cpu", dtype=torch.int8)
                out_offset[idx_t] = bd.limit_offset_atr.detach().to(
                    device="cpu", dtype=torch.float32
                )
                out_post[idx_t] = bd.post_only.detach().to(device="cpu", dtype=torch.bool)
                out_sl[idx_t] = bd.sl_atr_mult.detach().to(device="cpu", dtype=torch.float32)
                out_tp[idx_t] = bd.tp_atr_mult.detach().to(device="cpu", dtype=torch.float32)

        batched = BatchedDecisions(
            direction=out_dir,
            size_pct=out_size,
            order_type=out_otype,
            limit_offset_atr=out_offset,
            post_only=out_post,
            sl_atr_mult=out_sl,
            tp_atr_mult=out_tp,
        )
        timings_all = [b.agent.timing_genes for b in bots]
        return batched, timings_all

    def _publish_restored_telemetry(self) -> None:
        """Publish refreshed telemetry snapshot after checkpoint restoration."""
        tel = self._build_telemetry(
            step_view=None,
            regime=self._prev_regime or RegimeTag.SIDEWAYS,
            step_stats={
                "deaths": 0,
                "natural_deaths": 0,
                "displacements": 0,
                "respawns": 0,
                "cryobank_injected": 0,
            },
        )
        tel["step_idx"] = self._steps_executed
        self._last_telemetry = tel
        self.telemetry_buffer.publish(tel)

    def save_checkpoint(self, path: Path | str, *, name: str | None = None) -> dict[str, Any]:
        """Save complete arena state atomically to a checkpoint file."""
        return save_arena_checkpoint(self, path, name=name)

    def load_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """Restore arena state in-place from a verified checkpoint file."""
        return load_arena_checkpoint(self, path)

    def inspect_bot(self, bot_id: str) -> dict[str, Any] | None:
        """Return detailed analytics, fitness breakdown, trades, and genome explanation."""
        bot = self.population.get_bot_by_id(bot_id)
        if bot is None:
            return None

        acc = bot.account
        cur_price = (
            float(self._prev_step.candle_1m.close)
            if self._prev_step is not None
            else float(acc.entry_price)
        )
        unrealized_pnl = 0.0
        if acc.position_side != 0 and acc.position_qty > 0.0 and cur_price > 0.0:
            unrealized_pnl = float(int(acc.position_side)) * float(acc.position_qty) * (
                cur_price - float(acc.entry_price)
            )

        breakdown = bot.last_breakdown
        if breakdown is None:
            window_rets = [r for _, r in bot.rolling_trade_returns]
            rolling_dd = 0.0
            peak = 0.0
            for eq in bot.rolling_equities:
                if eq > peak:
                    peak = eq
                elif peak > 0.0:
                    dd = (peak - eq) / peak
                    if dd > rolling_dd:
                        rolling_dd = dd
            breakdown = compute_fitness_breakdown(
                trade_returns=window_rets,
                max_drawdown=rolling_dd,
                closed_trades=len(window_rets),
                bloat_penalty=bot.bloat_penalty,
                config=self.config.ecology,
            )

        closed_rets = [float(r) for _, r in bot.rolling_trade_returns if math.isfinite(float(r))]
        win_count = sum(1 for r in closed_rets if r > 0.0)
        loss_count = sum(1 for r in closed_rets if r < 0.0)
        n_rets = len(closed_rets)
        win_rate = (win_count / n_rets) if n_rets > 0 else 0.0
        avg_ret = (sum(closed_rets) / n_rets) if n_rets > 0 else 0.0
        best_ret = max(closed_rets) if closed_rets else 0.0
        worst_ret = min(closed_rets) if closed_rets else 0.0
        realized_pnl_sum = sum(
            float(tr.get("realized_pnl", 0.0))
            for tr in bot.recent_trades
            if tr.get("event_type") in ("close", "sl", "tp", "liquidation")
        )

        # Downsample individual equity curve to at most 200 points for lightweight UI sparkline
        raw_eqs = [float(e) for e in bot.rolling_equities if math.isfinite(float(e))]
        if len(raw_eqs) > 200:
            stride = max(1, len(raw_eqs) // 200)
            eq_history = raw_eqs[::stride]
            if eq_history[-1] != raw_eqs[-1]:
                eq_history.append(raw_eqs[-1])
        else:
            eq_history = raw_eqs

        genome = bot.agent.export_genome()
        explanation = explain_genome(bot.breed, genome)

        return {
            "bot_id": bot.bot_id,
            "slot_idx": int(bot.slot_idx),
            "breed": bot.breed.value,
            "genome_hash": bot.genome_hash,
            "generation": int(bot.generation),
            "parent_ids": list(bot.parent_ids),
            "birth_step": int(bot.birth_step),
            "age_candles": int(bot.age_candles),
            "mature": bool(bot.mature),
            "symbol": self._active_symbol,
            "account": {
                "equity": round(float(acc.equity), 4),
                "wallet_balance": round(float(acc.wallet_balance), 4),
                "peak_equity": round(float(acc.peak_equity), 4),
                "unrealized_pnl": round(float(unrealized_pnl), 4),
                "position_side": int(acc.position_side),
                "position_qty": round(float(acc.position_qty), 6),
                "entry_price": round(float(acc.entry_price), 4),
                "sl_price": None if acc.sl_price is None else round(float(acc.sl_price), 4),
                "tp_price": None if acc.tp_price is None else round(float(acc.tp_price), 4),
                "liq_price": None if acc.liq_price is None else round(float(acc.liq_price), 4),
                "hold_candles": int(acc.hold_candles),
                "cooldown_remaining": int(acc.cooldown_remaining),
                "inactive_candles": int(acc.inactive_candles),
                "total_trades": int(acc.total_trades),
                "closed_trades": int(bot.closed_trades),
            },
            "fitness_breakdown": {
                "score": round(float(breakdown.score), 6),
                "sortino": round(float(breakdown.sortino), 4),
                "calmar": round(float(breakdown.calmar), 4),
                "profit_factor": round(float(breakdown.profit_factor), 4),
                "max_drawdown": round(float(breakdown.max_drawdown), 4),
                "lcb_factor": round(float(breakdown.lcb_factor), 4),
                "shrinkage": round(float(breakdown.shrinkage), 4),
                "bloat_penalty": round(float(breakdown.bloat_penalty), 6),
                "closed_trades": int(breakdown.closed_trades),
            },
            "trade_stats": {
                "closed_trades": int(bot.closed_trades),
                "window_trades": int(n_rets),
                "win_count": int(win_count),
                "loss_count": int(loss_count),
                "win_rate": round(float(win_rate), 4),
                "avg_return_pct": round(float(avg_ret), 6),
                "best_return_pct": round(float(best_ret), 6),
                "worst_return_pct": round(float(worst_ret), 6),
                "realized_pnl_recent": round(float(realized_pnl_sum), 4),
            },
            "equity_history": [round(e, 4) for e in eq_history],
            "recent_trades": list(bot.recent_trades),
            "explanation": explanation,
        }

    def _record_step_trades(self, reports: Sequence[StepExecutionReport]) -> None:
        if not reports:
            return
        bots = self.population.bots
        for idx, rep in enumerate(reports):
            bot = bots[idx] if idx < len(bots) else None
            for ev in rep.events:
                if ev.event_type in ("open", "close", "sl", "tp", "liquidation"):
                    trade_dict = {
                        "step_idx": int(ev.step_idx),
                        "ts_ms": int(ev.ts_ms),
                        "bot_id": ev.bot_id,
                        "symbol": self._active_symbol,
                        "event_type": ev.event_type,
                        "side": int(ev.side),
                        "qty": float(ev.qty),
                        "price": float(ev.price),
                        "realized_pnl": float(ev.realized_pnl),
                        "return_pct": float(ev.return_pct),
                    }
                    self._recent_trades.append(trade_dict)
                    if bot is not None:
                        bot.recent_trades.append(trade_dict)

    def _build_telemetry(
        self,
        step_view: MarketStepView | None,
        regime: RegimeTag,
        step_stats: dict[str, int],
    ) -> dict[str, Any]:
        step_idx = int(step_view.step_idx) if step_view is not None else 0
        ts_ms = int(step_view.candle_1m.ts_ms) if step_view is not None else 0
        candle_dict: dict[str, Any] | None = None
        if step_view is not None:
            c = step_view.candle_1m
            candle_dict = {
                "ts_ms": int(c.ts_ms),
                "open": float(c.open),
                "high": float(c.high),
                "low": float(c.low),
                "close": float(c.close),
                "volume": float(c.volume),
                "spread_bps": float(c.spread_bps),
                "funding_rate": float(c.funding_rate),
            }

        vitals = self.population.vital_stats(step_idx)
        breed_counts = {br.value: cnt for br, cnt in self.population.breed_counts().items()}
        mature_lb = self.population.get_leaderboard(mature_only=True, limit=25)
        all_bots = self.population.get_leaderboard(mature_only=False)
        genealogy_events = [
            {
                "event_type": ev.event_type,
                "step_idx": ev.step_idx,
                "ts_ms": ev.ts_ms,
                "bot_id": ev.bot_id,
                "breed": ev.breed.value,
                "parent_ids": list(ev.parent_ids),
                "generation": ev.generation,
                "reason": ev.reason,
                "final_equity": round(
                    float(ev.final_equity) if math.isfinite(ev.final_equity) else 0.0, 4
                ),
                "fitness": round(float(ev.fitness) if math.isfinite(ev.fitness) else 0.0, 6),
            }
            for ev in list(self.population.genealogy_log)[-64:]
        ]

        return {
            "step_idx": step_idx,
            "steps_executed": self._steps_executed,
            "ts_ms": ts_ms,
            "symbol": self._active_symbol,
            "curriculum_symbols": list(self.curriculum_symbols),
            "asset_switches_total": self._asset_switches_total,
            "regime": regime.value,
            "candle": candle_dict,
            "population_size": len(self.population.bots),
            "breed_counts": breed_counts,
            "births_total": vitals["births_total"],
            "deaths_total": vitals["deaths_total"],
            "birth_rate": vitals["birth_rate"],
            "mortality_rate": vitals["mortality_rate"],
            "step_deaths": step_stats["deaths"],
            "step_natural_deaths": step_stats.get("natural_deaths", step_stats["deaths"]),
            "step_displacements": step_stats.get("displacements", 0),
            "step_respawns": step_stats["respawns"],
            "step_cryobank_injected": step_stats["cryobank_injected"],
            "vital_stats": vitals,
            "leaderboard": mature_lb,
            "bots": all_bots,
            "equity_curves": list(self.population.equity_curve_history)[-120:],
            "indicator_usage": self.population.indicator_distribution(),
            "genealogy": genealogy_events,
            "cryobank": self.cryobank.summary(),
            "recent_trades": list(self._recent_trades)[-150:],
            "controls": self.control_state.to_dict(),
        }

    def step(
        self,
        step_view: MarketStepView | None = None,
        regime_tag: RegimeTag | None = None,
        *,
        publish_telemetry: bool = True,
    ) -> dict[str, Any]:
        """Advance the causal ecosystem by one 1m step t -> t+1."""
        if step_view is None:
            pending_syn = self.control_state.pop_synthetic_params()
            if (
                pending_syn
                and isinstance(self.feed, MarketDataFeed)
                and self.feed.mode != "historical_only"
            ):
                self.feed.update_synthetic_params(**pending_syn)
            step_view = self.feed.next_step()

        eff_regime = (
            regime_tag
            if regime_tag is not None
            else (
                step_view.regime_tag if step_view.regime_tag is not None else RegimeTag.SIDEWAYS
            )
        )

        # Reconcile any external test/controller mutations to b.account before stepping
        self.population.sync_accounts_to_sim(self.sim)

        asset_switched = self._prev_step is not None and step_view.symbol != self._active_symbol
        if asset_switched:
            assert self._prev_step is not None
            new_constraints = resolve_pair_constraints(step_view.symbol, self.config.sim)
            switch_reports = self.sim.switch_asset(
                new_constraints=new_constraints,
                close_price=self._prev_step.candle_1m.close,
                step_idx=step_view.step_idx,
                ts_ms=step_view.candle_1m.ts_ms,
                bot_ids=[b.bot_id for b in self.population.bots],
            )
            self._record_step_trades(switch_reports)
            self.population.sync_accounts_from_sim(self.sim)
            for b, rep in zip(self.population.bots, switch_reports, strict=True):
                if rep.closed_trade_returns:
                    b.update_metrics(
                        step_idx=step_view.step_idx,
                        closed_returns=rep.closed_trade_returns,
                        config=self.config.ecology,
                    )
            self.constraints = new_constraints
            self._active_symbol = step_view.symbol
            self._asset_switches_total += 1
            self.feature_pipeline.reset()
            self._prev_step = None
            self._pending_decisions = None
            self._pending_timings = []

        if self._prev_step is None:
            self._active_symbol = step_view.symbol
            if self.constraints.symbol != step_view.symbol:
                new_constraints = resolve_pair_constraints(step_view.symbol, self.config.sim)
                self.constraints = new_constraints
                self.sim.constraints = new_constraints
            buf_idx = self.feature_pipeline.push_step(step_view)
            self.sim.seed_volatility(step_view.candle_1m)
            step_stats = self.population.process_deaths_and_respawns(
                sim=self.sim,
                cryobank=self.cryobank,
                regime_tag=eff_regime,
                prev_regime=None,
                step_idx=step_view.step_idx,
                ts_ms=step_view.candle_1m.ts_ms,
                small_mutation_rate=self.control_state.small_mutation_rate,
                large_mutation_rate=self.control_state.large_mutation_rate,
                crossover_rate=self.control_state.crossover_rate,
            )
        else:
            assert self._pending_decisions is not None
            reports = self.sim.step(
                decisions=self._pending_decisions,
                timing_genes=self._pending_timings,
                prev_close=self._prev_step.candle_1m.close,
                candle_next=step_view.candle_1m,
                step_idx=step_view.step_idx,
                is_funding_step=step_view.is_funding_step,
                bot_ids=[b.bot_id for b in self.population.bots],
            )
            self._record_step_trades(reports)
            self.population.sync_accounts_from_sim(self.sim)

            for b, rep in zip(self.population.bots, reports, strict=True):
                b.age_candles += 1
                if b.account.inactive_candles == 0:
                    b.metabolic_drained = False
                b.update_metrics(
                    step_idx=step_view.step_idx,
                    closed_returns=rep.closed_trade_returns,
                    config=self.config.ecology,
                )

            buf_idx = self.feature_pipeline.push_step(step_view)

            # Apply delayed metabolic decay
            eco_cfg = self.config.ecology
            drains = np.zeros(len(self.population.bots), dtype=np.float64)
            for i, b in enumerate(self.population.bots):
                if not b.account.liquidated:
                    d = compute_metabolic_decay(
                        equity=b.account.equity,
                        age_candles=b.age_candles,
                        inactive_candles=b.account.inactive_candles,
                        newborn_grace_candles=eco_cfg.newborn_grace_candles,
                        inactivity_grace_hours=eco_cfg.inactivity_grace_hours,
                        metabolic_decay_per_hour=eco_cfg.metabolic_decay_per_hour,
                    )
                    drains[i] = d
                    b.last_metabolic_drain = d
            if np.any(drains > 0.0):
                self.sim.apply_metabolic_drain(drains)
                self.population.sync_accounts_from_sim(self.sim)
                for i, b in enumerate(self.population.bots):
                    if drains[i] > 0.0:
                        b.metabolic_drained = True

            self.population.archive_elites(
                cryobank=self.cryobank,
                regime_tag=eff_regime,
                step_idx=step_view.step_idx,
            )

            step_stats = self.population.process_deaths_and_respawns(
                sim=self.sim,
                cryobank=self.cryobank,
                regime_tag=eff_regime,
                prev_regime=self._prev_regime,
                step_idx=step_view.step_idx,
                ts_ms=step_view.candle_1m.ts_ms,
                small_mutation_rate=self.control_state.small_mutation_rate,
                large_mutation_rate=self.control_state.large_mutation_rate,
                crossover_rate=self.control_state.crossover_rate,
            )

        self.population.record_equity_point(step_view.step_idx, step_view.candle_1m.ts_ms)
        causal_atr = self.sim.causal_atr if self.sim.causal_atr > 0.0 else self.feature_pipeline.atr
        self._pending_decisions, self._pending_timings = self._evaluate_population(
            buf_idx=buf_idx,
            current_price=step_view.candle_1m.close,
            causal_atr=causal_atr,
        )
        self._prev_step = step_view
        self._prev_regime = eff_regime
        self._steps_executed += 1

        auto_every = int(self.config.server.auto_checkpoint_steps)
        if auto_every > 0 and (self._steps_executed % auto_every) == 0:
            ckpt_path = Path(self.config.server.checkpoint_dir) / "auto_latest.json.gz"
            self.save_checkpoint(ckpt_path, name="auto_latest")

        if not publish_telemetry:
            return {}

        tel = self._build_telemetry(
            step_view=step_view,
            regime=eff_regime,
            step_stats=step_stats,
        )
        self._last_telemetry = tel
        self.telemetry_buffer.publish(tel)
        return copy.deepcopy(tel)

    def run_steps(self, n_steps: int) -> dict[str, Any]:
        """Execute `n_steps` unthrottled causal steps (Headless Turbo)."""
        total = max(0, int(n_steps))
        for i in range(total):
            self.step(publish_telemetry=(i == total - 1))
        return self.get_telemetry()

    run_headless_turbo = run_steps

    def get_telemetry(self) -> dict[str, Any]:
        """Return latest full telemetry dictionary."""
        return copy.deepcopy(self._last_telemetry)

    snapshot = get_telemetry

    def decide_single_action_preview(self, step_idx: int) -> list[AgentDecision]:
        """Helper returning current pending decisions as AgentDecision objects if needed."""
        if self._pending_decisions is None:
            return []
        bd = self._pending_decisions
        out: list[AgentDecision] = []
        from evotrade.core.types import OrderType, PositionSide

        dirs = bd.direction.tolist()
        sizes = bd.size_pct.tolist()
        otypes = bd.order_type.tolist()
        offsets = bd.limit_offset_atr.tolist()
        posts = bd.post_only.tolist()
        sls = bd.sl_atr_mult.tolist()
        tps = bd.tp_atr_mult.tolist()
        for i in range(len(dirs)):
            out.append(
                AgentDecision(
                    direction=PositionSide(int(dirs[i])),
                    size_pct=float(sizes[i]),
                    order_type=OrderType.LIMIT if int(otypes[i]) == 1 else OrderType.MARKET,
                    limit_offset_atr=float(offsets[i]),
                    post_only=bool(posts[i]),
                    sl_atr_mult=float(sls[i]),
                    tp_atr_mult=float(tps[i]),
                )
            )
        _ = step_idx
        return out


EcologyRunner = ArenaRunner
HeadlessRunner = ArenaRunner
