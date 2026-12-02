"""Population management, 10% breed floor speciation, genealogy, and indicator telemetry."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from evotrade.breeds.base import aggregate_indicator_usage
from evotrade.breeds.registry import BreedRegistry
from evotrade.core.config import ArenaConfig, EcologyConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.core.rng import derive_seed, make_numpy_rng
from evotrade.core.types import AccountState, BreedType, DeathReason, PositionSide, RegimeTag
from evotrade.ecology.metabolism import check_death
from evotrade.evolution.cryobank import CryobankEntry, MultiRegimeCryobank
from evotrade.evolution.fitness import FitnessBreakdown, compute_fitness_breakdown
from evotrade.evolution.selection import (
    compute_breed_floors,
    is_mature,
    plan_breed_allocations,
    reproduce_offspring,
)
from evotrade.features.schema import FEATURE_NAMES
from evotrade.sim.engine import BatchedSimulatorEngine


@dataclass(slots=True)
class BotRecord:
    """Mutable ecological state wrapper around an immutable-genome BaseAgent."""

    slot_idx: int
    bot_id: str
    breed: BreedType
    agent: BaseAgent
    genome_hash: str
    account: AccountState
    parent_ids: tuple[str, ...] = ()
    generation: int = 0
    birth_step: int = 0
    age_candles: int = 0
    closed_trades: int = 0
    rolling_trade_returns: deque[tuple[int, float]] = field(default_factory=deque)
    rolling_equities: deque[float] = field(default_factory=deque)
    fitness: float = 0.0
    mature: bool = False
    metabolic_drained: bool = False
    last_metabolic_drain: float = 0.0
    bloat_penalty: float = 0.0
    recent_trades: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=120))
    last_breakdown: FitnessBreakdown | None = None

    def update_metrics(
        self,
        step_idx: int,
        closed_returns: Sequence[float],
        config: EcologyConfig,
    ) -> None:
        """Append step equity and closed trade returns, then recompute rolling fitness."""
        win_len = max(1, int(config.rolling_window_candles))
        self.rolling_equities.append(float(self.account.equity))
        while len(self.rolling_equities) > win_len:
            self.rolling_equities.popleft()

        for ret in closed_returns:
            self.rolling_trade_returns.append((int(step_idx), float(ret)))
        self.closed_trades += len(closed_returns)

        cutoff = int(step_idx) - win_len
        while self.rolling_trade_returns and self.rolling_trade_returns[0][0] < cutoff:
            self.rolling_trade_returns.popleft()

        rolling_dd = 0.0
        peak = 0.0
        for eq in self.rolling_equities:
            if eq > peak:
                peak = eq
            elif peak > 0.0:
                dd = (peak - eq) / peak
                if dd > rolling_dd:
                    rolling_dd = dd

        window_rets = [r for _, r in self.rolling_trade_returns]
        breakdown = compute_fitness_breakdown(
            trade_returns=window_rets,
            max_drawdown=rolling_dd,
            closed_trades=len(window_rets),
            bloat_penalty=self.bloat_penalty,
            config=config,
        )
        self.last_breakdown = breakdown
        self.fitness = breakdown.score
        self.mature = is_mature(
            age_candles=self.age_candles,
            closed_trades=self.closed_trades,
            min_age_candles=config.min_age_candles,
            min_closed_trades=config.min_closed_trades,
        )


LivingBot = BotRecord


@dataclass(frozen=True, slots=True)
class VitalEvent:
    """Birth, death, or Cryobank re-injection event for genealogy and vital rates."""

    event_type: Literal["birth", "death", "cryobank_reinjection"]
    step_idx: int
    ts_ms: int
    bot_id: str
    breed: BreedType
    parent_ids: tuple[str, ...]
    generation: int
    reason: str | None = None
    final_equity: float = 100.0
    fitness: float = 0.0


GenealogyEvent = VitalEvent


def _finite_or_zero(value: float, fallback: float = 0.0) -> float:
    f = float(value)
    return f if math.isfinite(f) else fallback


def _extract_bloat(agent: BaseAgent, lambda_bloat: float) -> float:
    fn = getattr(agent, "bloat_penalty", None)
    if callable(fn):
        return float(fn(lambda_bloat))
    return 0.0


def _extract_genome_hash(agent: BaseAgent) -> str:
    gh = getattr(agent, "genome_hash", None)
    if isinstance(gh, str) and gh:
        return gh
    from evotrade.breeds.genome_ops import genome_hash

    return genome_hash(agent.export_genome())


class PopulationManager:
    """Manages 144-bot steady-state ecosystem, speciation floor, deaths, and genealogy."""

    def __init__(
        self,
        config: ArenaConfig,
        registry: BreedRegistry | None = None,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.ecology_config = config.ecology
        self.breeds_config = config.breeds
        self.registry = registry or BreedRegistry(config.breeds)
        self.seed = int(seed)

        self.total_population = int(self.ecology_config.total_population)
        self.enabled_breeds: tuple[BreedType, ...] = tuple(self.breeds_config.enabled_breeds)
        self.breed_floors: dict[BreedType, int] = compute_breed_floors(
            self.total_population,
            self.enabled_breeds,
            self.ecology_config.breed_floor_pct,
        )

        self._next_seq: int = 0
        self.bots: list[BotRecord] = []
        self.births_total: int = 0
        self.deaths_total: int = 0
        self.death_counts_by_reason: dict[str, int] = {r.value: 0 for r in DeathReason}
        self._recent_death_steps: deque[int] = deque()
        self._recent_birth_steps: deque[int] = deque()
        self.genealogy_log: deque[VitalEvent] = deque(maxlen=512)
        self.equity_curve_history: deque[dict[str, Any]] = deque(maxlen=512)

        self._initialize_population()

    def _next_bot_id(self, breed: BreedType) -> str:
        seq = self._next_seq
        self._next_seq += 1
        return f"bot_{seq:06d}_{breed.value[:4]}"

    def _initial_breed_layout(self) -> list[BreedType]:
        n_breeds = len(self.enabled_breeds)
        per_breed = int(self.ecology_config.initial_per_breed)
        if n_breeds * per_breed == self.total_population:
            layout: list[BreedType] = []
            for br in self.enabled_breeds:
                layout.extend([br] * per_breed)
            return layout

        # General allocation respecting floors and summing exactly to total_population
        counts: dict[BreedType, int] = dict(self.breed_floors)
        remaining = self.total_population - sum(counts.values())
        idx = 0
        while remaining > 0:
            br = self.enabled_breeds[idx % n_breeds]
            counts[br] += 1
            remaining -= 1
            idx += 1
        out: list[BreedType] = []
        for br in self.enabled_breeds:
            out.extend([br] * counts[br])
        return out[: self.total_population]

    def _initialize_population(self) -> None:
        init_cap = float(self.config.sim.initial_capital)
        layout = self._initial_breed_layout()
        lam_bloat = float(self.breeds_config.gp_anti_bloat_lambda)

        for slot_idx, breed in enumerate(layout):
            bot_id = self._next_bot_id(breed)
            bot_seed = derive_seed(self.seed, "init", slot_idx, breed.value)
            agent = self.registry.random_agent(breed=breed, bot_id=bot_id, seed=bot_seed)
            acct = AccountState(
                wallet_balance=init_cap,
                equity=init_cap,
                peak_equity=init_cap,
                entry_wallet_balance=init_cap,
            )
            rec = BotRecord(
                slot_idx=slot_idx,
                bot_id=bot_id,
                breed=breed,
                agent=agent,
                genome_hash=_extract_genome_hash(agent),
                account=acct,
                parent_ids=(),
                generation=0,
                birth_step=0,
                age_candles=0,
                closed_trades=0,
                rolling_equities=deque([init_cap]),
                fitness=0.0,
                mature=False,
                bloat_penalty=_extract_bloat(agent, lam_bloat),
            )
            self.bots.append(rec)

    def breed_counts(self) -> dict[BreedType, int]:
        counts = {br: 0 for br in self.enabled_breeds}
        for b in self.bots:
            counts[b.breed] = counts.get(b.breed, 0) + 1
        return counts

    def get_leaderboard(
        self,
        mature_only: bool = True,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return sorted bots ranked by rolling fitness (mature-only by default)."""
        cfg = self.ecology_config
        candidates = [
            b
            for b in self.bots
            if (
                not mature_only
                or is_mature(
                    b.age_candles,
                    b.closed_trades,
                    cfg.min_age_candles,
                    cfg.min_closed_trades,
                )
            )
        ]
        candidates.sort(key=lambda b: (-b.fitness, -b.account.equity, b.slot_idx))
        if limit is not None:
            candidates = candidates[: max(0, int(limit))]
        return [
            {
                "slot_idx": b.slot_idx,
                "bot_id": b.bot_id,
                "breed": b.breed.value,
                "genome_hash": b.genome_hash,
                "fitness": round(_finite_or_zero(b.fitness), 6),
                "equity": round(_finite_or_zero(b.account.equity), 4),
                "wallet_balance": round(_finite_or_zero(b.account.wallet_balance), 4),
                "peak_equity": round(_finite_or_zero(b.account.peak_equity), 4),
                "closed_trades": int(b.closed_trades),
                "total_trades": int(b.account.total_trades),
                "age_candles": int(b.age_candles),
                "generation": int(b.generation),
                "parent_ids": list(b.parent_ids),
                "mature": bool(b.mature),
                "position_side": int(b.account.position_side),
            }
            for b in candidates
        ]

    def indicator_distribution(self) -> dict[str, int]:
        """Aggregate indicator reference counts across all currently living bots."""
        return aggregate_indicator_usage([b.agent for b in self.bots], feature_names=FEATURE_NAMES)

    def sync_accounts_to_sim(self, sim: BatchedSimulatorEngine) -> None:
        """Reconcile any external mutations on b.account into BatchedSimulatorEngine arrays."""
        for i, b in enumerate(self.bots):
            acc = b.account
            if acc.liquidated and acc.position_side != PositionSide.FLAT:
                acc.position_side = PositionSide.FLAT
                acc.position_qty = 0.0
                acc.entry_price = 0.0
                acc.sl_price = None
                acc.tp_price = None
                acc.liq_price = None
                acc.hold_candles = 0

            changed = (
                float(sim.wallet_balance[i]) != float(acc.wallet_balance)
                or float(sim.equity[i]) != float(acc.equity)
                or float(sim.peak_equity[i]) != float(acc.peak_equity)
                or bool(sim.liquidated[i]) != bool(acc.liquidated)
                or int(sim.position_side[i]) != int(acc.position_side)
                or float(sim.position_qty[i]) != float(acc.position_qty)
                or float(sim.entry_price[i]) != float(acc.entry_price)
                or int(sim.hold_candles[i]) != int(acc.hold_candles)
                or int(sim.cooldown_remaining[i]) != int(acc.cooldown_remaining)
                or int(sim.total_trades[i]) != int(acc.total_trades)
                or int(sim.inactive_candles[i]) != int(acc.inactive_candles)
            )
            if changed:
                sim.wallet_balance[i] = float(acc.wallet_balance)
                sim.equity[i] = float(acc.equity)
                sim.peak_equity[i] = float(acc.peak_equity)
                sim.entry_wallet_balance[i] = float(acc.entry_wallet_balance)
                sim.position_side[i] = int(acc.position_side)
                sim.position_qty[i] = float(acc.position_qty)
                sim.entry_price[i] = float(acc.entry_price)
                sim.sl_price[i] = np.nan if acc.sl_price is None else float(acc.sl_price)
                sim.tp_price[i] = np.nan if acc.tp_price is None else float(acc.tp_price)
                sim.liq_price[i] = np.nan if acc.liq_price is None else float(acc.liq_price)
                sim.hold_candles[i] = int(acc.hold_candles)
                sim.cooldown_remaining[i] = int(acc.cooldown_remaining)
                sim.total_trades[i] = int(acc.total_trades)
                sim.inactive_candles[i] = int(acc.inactive_candles)
                sim.liquidated[i] = bool(acc.liquidated)

    def sync_accounts_from_sim(self, sim: BatchedSimulatorEngine) -> None:
        """Write BatchedSimulatorEngine snapshots back onto each BotRecord.account."""
        snaps = sim.snapshots()
        for i, snap in enumerate(snaps):
            self.bots[i].account = snap

    def archive_elites(
        self,
        cryobank: MultiRegimeCryobank,
        regime_tag: RegimeTag,
        step_idx: int,
    ) -> int:
        """Archive mature positive/top surviving strategies into the MultiRegimeCryobank."""
        archived = 0
        cfg = self.ecology_config
        mature_bots = [
            b
            for b in self.bots
            if b.mature
            and is_mature(
                b.age_candles,
                b.closed_trades,
                cfg.min_age_candles,
                cfg.min_closed_trades,
            )
            and not b.account.liquidated
            and b.account.equity >= cfg.min_tradable_equity
        ]
        mature_bots.sort(key=lambda b: (-b.fitness, -b.account.equity, b.slot_idx))
        for b in mature_bots[: max(4, cfg.cryobank_capacity_per_regime // 2)]:
            if cryobank.archive(
                regime=regime_tag,
                breed=b.breed,
                genome=b.agent.export_genome(),
                fitness=b.fitness,
                bot_id=b.bot_id,
                generation=b.generation,
                step_idx=step_idx,
                parent_ids=b.parent_ids,
                closed_trades=b.closed_trades,
            ):
                archived += 1
        return archived

    def _make_spawned_record(
        self,
        slot_idx: int,
        breed: BreedType,
        genome: dict[str, Any],
        parent_ids: tuple[str, ...],
        generation: int,
        step_idx: int,
        ts_ms: int,
        event_type: Literal["birth", "cryobank_reinjection"] = "birth",
    ) -> BotRecord:
        init_cap = float(self.config.sim.initial_capital)
        bot_id = self._next_bot_id(breed)
        spawn_seed = derive_seed(self.seed, "agent_spawn", step_idx, slot_idx, bot_id)
        agent = self.registry.create_agent(
            breed=breed,
            bot_id=bot_id,
            seed=spawn_seed,
            genome=genome,
        )
        lam_bloat = float(self.breeds_config.gp_anti_bloat_lambda)
        acct = AccountState(
            wallet_balance=init_cap,
            equity=init_cap,
            peak_equity=init_cap,
            entry_wallet_balance=init_cap,
        )
        rec = BotRecord(
            slot_idx=slot_idx,
            bot_id=bot_id,
            breed=breed,
            agent=agent,
            genome_hash=_extract_genome_hash(agent),
            account=acct,
            parent_ids=parent_ids,
            generation=generation,
            birth_step=int(step_idx),
            age_candles=0,
            closed_trades=0,
            rolling_equities=deque([init_cap]),
            fitness=0.0,
            mature=False,
            bloat_penalty=_extract_bloat(agent, lam_bloat),
        )
        self.births_total += 1
        self._recent_birth_steps.append(int(step_idx))
        self.genealogy_log.append(
            VitalEvent(
                event_type=event_type,
                step_idx=int(step_idx),
                ts_ms=int(ts_ms),
                bot_id=bot_id,
                breed=breed,
                parent_ids=parent_ids,
                generation=generation,
                final_equity=init_cap,
                fitness=0.0,
            )
        )
        return rec

    def process_deaths_and_respawns(
        self,
        sim: BatchedSimulatorEngine,
        cryobank: MultiRegimeCryobank,
        regime_tag: RegimeTag,
        prev_regime: RegimeTag | None,
        step_idx: int,
        ts_ms: int,
        *,
        small_mutation_rate: float | None = None,
        large_mutation_rate: float | None = None,
        crossover_rate: float | None = None,
    ) -> dict[str, int]:
        """Classify dead bots, handle Cryobank re-injection, and respawn preserving breed floors."""
        cfg = self.ecology_config
        step_rng = make_numpy_rng(self.seed, "ecology_step", int(step_idx))

        # 1. Identify deaths
        dead_slots: list[int] = []
        survivors: list[BotRecord] = []
        step_natural_deaths = 0
        step_displacements = 0
        step_deaths = 0
        for i, b in enumerate(self.bots):
            reason = check_death(
                account=b.account,
                age_candles=b.age_candles,
                dd_threshold=cfg.critical_drawdown_pct,
                min_tradable_equity=cfg.min_tradable_equity,
                metabolic_drained=b.metabolic_drained,
            )
            if reason is not None:
                dead_slots.append(i)
                step_natural_deaths += 1
                step_deaths += 1
                self.deaths_total += 1
                self.death_counts_by_reason[reason.value] = (
                    self.death_counts_by_reason.get(reason.value, 0) + 1
                )
                self._recent_death_steps.append(int(step_idx))
                self.genealogy_log.append(
                    VitalEvent(
                        event_type="death",
                        step_idx=int(step_idx),
                        ts_ms=int(ts_ms),
                        bot_id=b.bot_id,
                        breed=b.breed,
                        parent_ids=b.parent_ids,
                        generation=b.generation,
                        reason=reason.value,
                        final_equity=_finite_or_zero(b.account.equity),
                        fitness=_finite_or_zero(b.fitness),
                    )
                )
            else:
                survivors.append(b)

        # Prune vital event windows
        spike_cutoff = int(step_idx) - int(cfg.mortality_spike_window_candles)
        while self._recent_death_steps and self._recent_death_steps[0] <= spike_cutoff:
            self._recent_death_steps.popleft()
        while self._recent_birth_steps and self._recent_birth_steps[0] <= spike_cutoff:
            self._recent_birth_steps.popleft()

        mortality_rate_window = len(self._recent_death_steps) / float(max(1, self.total_population))
        regime_shifted = prev_regime is not None and regime_tag != prev_regime
        mortality_spike = mortality_rate_window >= float(cfg.mortality_spike_threshold)

        # Build survivor pools per breed BEFORE spawning replacements
        survivor_counts: dict[BreedType, int] = {br: 0 for br in self.enabled_breeds}
        mature_pools: dict[BreedType, list[tuple[str, dict[str, Any], float, int]]] = {
            br: [] for br in self.enabled_breeds
        }
        immature_scores: dict[BreedType, list[float]] = {br: [] for br in self.enabled_breeds}
        breed_scores: dict[BreedType, float] = {br: 0.0 for br in self.enabled_breeds}
        breed_score_lists: dict[BreedType, list[float]] = {br: [] for br in self.enabled_breeds}

        for b in survivors:
            survivor_counts[b.breed] += 1
            if b.mature and is_mature(
                b.age_candles,
                b.closed_trades,
                cfg.min_age_candles,
                cfg.min_closed_trades,
            ):
                item = (b.bot_id, b.agent.export_genome(), float(b.fitness), int(b.generation))
                mature_pools[b.breed].append(item)
                breed_score_lists[b.breed].append(float(b.fitness))
            else:
                immature_scores[b.breed].append(float(b.fitness))
        for br in self.enabled_breeds:
            if breed_score_lists[br]:
                breed_scores[br] = float(np.mean(breed_score_lists[br]))
            elif immature_scores[br]:
                breed_scores[br] = float(np.mean(immature_scores[br]))
            else:
                breed_scores[br] = -1.0

        cryo_pools: dict[BreedType, list[tuple[str, dict[str, Any], float, int]]] = {
            br: [
                (e.bot_id, e.genome, float(e.fitness), int(e.generation))
                for e in cryobank.get_entries(regime=regime_tag, breed=br)
            ]
            for br in self.enabled_breeds
        }

        # 2. Cryobank re-injection check (regime shift or mortality spike)
        cryo_offspring: list[CryobankEntry] = []
        cryo_trigger = "regime_shift" if regime_shifted else "mortality_spike"
        if (regime_shifted or mortality_spike) and cryobank.can_reinject(step_idx):
            cryo_offspring = cryobank.sample_offspring(
                regime=regime_tag,
                population_size=self.total_population,
                step_idx=step_idx,
                seed=derive_seed(self.seed, "cryo_inject", step_idx),
                respect_cooldown=True,
                fallback_other_regimes=mortality_spike,
                reason=cryo_trigger,
                commit_count=False,
            )

        # 3. Assign dead slots respecting 10% breed floor first
        replaced_slots: list[int] = []
        if dead_slots:
            target_breeds = plan_breed_allocations(
                current_counts=survivor_counts,
                n_slots=len(dead_slots),
                breed_scores=breed_scores,
                floors=self.breed_floors,
                rng=step_rng,
            )
            # Match Cryobank offspring to non-floor / compatible dead slots if available
            cryo_by_breed: dict[BreedType, deque[CryobankEntry]] = {
                br: deque() for br in self.enabled_breeds
            }
            for entry in cryo_offspring:
                if entry.breed in cryo_by_breed:
                    cryo_by_breed[entry.breed].append(entry)

            for slot_idx, target_breed in zip(dead_slots, target_breeds, strict=True):
                if cryo_by_breed[target_breed]:
                    c_entry = cryo_by_breed[target_breed].popleft()
                    self.bots[slot_idx] = self._make_spawned_record(
                        slot_idx=slot_idx,
                        breed=target_breed,
                        genome=c_entry.genome,
                        parent_ids=c_entry.parent_ids,
                        generation=c_entry.generation,
                        step_idx=step_idx,
                        ts_ms=ts_ms,
                        event_type="cryobank_reinjection",
                    )
                else:
                    child_seed = derive_seed(self.seed, "respawn", step_idx, slot_idx)
                    child_g, parent_ids, gen = reproduce_offspring(
                        target_breed=target_breed,
                        mature_candidates=mature_pools[target_breed],
                        fallback_candidates=(),
                        cryobank_candidates=cryo_pools[target_breed],
                        config=cfg,
                        breeds_config=self.breeds_config,
                        seed=child_seed,
                        small_mutation_rate=small_mutation_rate,
                        large_mutation_rate=large_mutation_rate,
                        crossover_rate=crossover_rate,
                    )
                    self.bots[slot_idx] = self._make_spawned_record(
                        slot_idx=slot_idx,
                        breed=target_breed,
                        genome=child_g,
                        parent_ids=parent_ids,
                        generation=gen,
                        step_idx=step_idx,
                        ts_ms=ts_ms,
                        event_type="birth",
                    )
                survivor_counts[target_breed] += 1
                replaced_slots.append(slot_idx)

            # Collect leftover Cryobank offspring not yet placed into dead slots
            remaining_cryo = [
                entry for q in cryo_by_breed.values() for entry in q
            ]
        else:
            remaining_cryo = list(cryo_offspring)

        # 4. Place remaining Cryobank offspring onto surplus bots without violating floors
        cryo_injected_count = len(cryo_offspring) - len(remaining_cryo)
        if remaining_cryo:
            current_counts = self.breed_counts()
            replaced_set = set(replaced_slots)
            # Candidates eligible for displacement: non-profitable bots not just spawned this step
            # (protects winning strategies from artificial mid-run equity drops/jumps)
            init_cap = float(self.config.sim.initial_capital)
            candidates = [
                b
                for b in self.bots
                if b.slot_idx not in replaced_set and float(b.account.equity) < init_cap
            ]
            candidates.sort(key=lambda b: (b.mature, b.fitness, b.account.equity, b.slot_idx))
            for entry in remaining_cryo:
                if entry.breed not in current_counts:
                    continue
                target_victim: BotRecord | None = None
                for cand in candidates:
                    if cand.slot_idx in replaced_set:
                        continue
                    floor_req = self.breed_floors.get(cand.breed, 0)
                    if cand.breed == entry.breed or current_counts[cand.breed] > floor_req:
                        target_victim = cand
                        break
                if target_victim is None:
                    break
                # Record displacement death (never feeds _recent_death_steps to avoid self-loop)
                self.deaths_total += 1
                step_deaths += 1
                step_displacements += 1
                self.death_counts_by_reason[DeathReason.CRYOBANK_DISPLACEMENT.value] = (
                    self.death_counts_by_reason.get(DeathReason.CRYOBANK_DISPLACEMENT.value, 0) + 1
                )
                self.genealogy_log.append(
                    VitalEvent(
                        event_type="death",
                        step_idx=int(step_idx),
                        ts_ms=int(ts_ms),
                        bot_id=target_victim.bot_id,
                        breed=target_victim.breed,
                        parent_ids=target_victim.parent_ids,
                        generation=target_victim.generation,
                        reason=DeathReason.CRYOBANK_DISPLACEMENT.value,
                        final_equity=_finite_or_zero(target_victim.account.equity),
                        fitness=_finite_or_zero(target_victim.fitness),
                    )
                )
                current_counts[target_victim.breed] -= 1
                current_counts[entry.breed] += 1
                self.bots[target_victim.slot_idx] = self._make_spawned_record(
                    slot_idx=target_victim.slot_idx,
                    breed=entry.breed,
                    genome=entry.genome,
                    parent_ids=entry.parent_ids,
                    generation=entry.generation,
                    step_idx=step_idx,
                    ts_ms=ts_ms,
                    event_type="cryobank_reinjection",
                )
                replaced_slots.append(target_victim.slot_idx)
                replaced_set.add(target_victim.slot_idx)
                cryo_injected_count += 1

        if cryo_injected_count > 0:
            cryobank.commit_reinjection(
                actual_count=cryo_injected_count,
                step_idx=step_idx,
                reason=cryo_trigger,
            )

        if replaced_slots:
            sim.reset_slots(replaced_slots, initial_capital=self.config.sim.initial_capital)
            self.sync_accounts_from_sim(sim)

        return {
            "deaths": step_deaths,
            "natural_deaths": step_natural_deaths,
            "displacements": step_displacements,
            "respawns": len(replaced_slots),
            "cryobank_injected": cryo_injected_count,
        }

    def record_equity_point(self, step_idx: int, ts_ms: int) -> dict[str, Any]:
        """Record per-breed mean and best equity point for dashboard curves."""
        by_breed: dict[str, list[float]] = {br.value: [] for br in self.enabled_breeds}
        for b in self.bots:
            by_breed[b.breed.value].append(_finite_or_zero(b.account.equity))
        point: dict[str, Any] = {
            "step_idx": int(step_idx),
            "ts_ms": int(ts_ms),
            "mean_equity": {
                br: round(float(np.mean(vals)), 4) if vals else 0.0
                for br, vals in by_breed.items()
            },
            "best_equity": {
                br: round(float(np.max(vals)), 4) if vals else 0.0
                for br, vals in by_breed.items()
            },
        }
        self.equity_curve_history.append(point)
        return point

    def vital_stats(self, step_idx: int) -> dict[str, Any]:
        """Return birth, death, mortality rate, maturity, and equity aggregates."""
        win = max(1, int(self.ecology_config.mortality_spike_window_candles))
        cutoff = int(step_idx) - win
        recent_deaths = sum(1 for s in self._recent_death_steps if s > cutoff)
        recent_births = sum(1 for s in self._recent_birth_steps if s > cutoff)
        pop = float(max(1, self.total_population))
        equities = [_finite_or_zero(b.account.equity) for b in self.bots]
        mature_cnt = sum(1 for b in self.bots if b.mature)
        return {
            "births_total": int(self.births_total),
            "deaths_total": int(self.deaths_total),
            "recent_births": int(recent_births),
            "recent_deaths": int(recent_deaths),
            "birth_rate": round(recent_births / pop, 6),
            "mortality_rate": round(recent_deaths / pop, 6),
            "death_counts_by_reason": dict(self.death_counts_by_reason),
            "mature_count": int(mature_cnt),
            "mean_equity": round(float(np.mean(equities)), 4) if equities else 0.0,
            "max_equity": round(float(np.max(equities)), 4) if equities else 0.0,
        }

    def get_bot_by_id(self, bot_id: str) -> BotRecord | None:
        """Locate a living BotRecord by its bot_id."""
        for b in self.bots:
            if b.bot_id == bot_id:
                return b
        return None

    def get_state(self) -> dict[str, Any]:
        """Serialize complete living population, genealogy, and equity curves for checkpoints."""
        bots_payload: list[dict[str, Any]] = []
        for b in self.bots:
            acc = b.account
            bots_payload.append(
                {
                    "slot_idx": int(b.slot_idx),
                    "bot_id": b.bot_id,
                    "breed": b.breed.value,
                    "genome": b.agent.export_genome(),
                    "genome_hash": b.genome_hash,
                    "parent_ids": list(b.parent_ids),
                    "generation": int(b.generation),
                    "birth_step": int(b.birth_step),
                    "age_candles": int(b.age_candles),
                    "closed_trades": int(b.closed_trades),
                    "rolling_trade_returns": [
                        [int(s), float(r)] for s, r in b.rolling_trade_returns
                    ],
                    "rolling_equities": [float(e) for e in b.rolling_equities],
                    "fitness": float(b.fitness),
                    "mature": bool(b.mature),
                    "metabolic_drained": bool(b.metabolic_drained),
                    "last_metabolic_drain": float(b.last_metabolic_drain),
                    "bloat_penalty": float(b.bloat_penalty),
                    "recent_trades": list(b.recent_trades),
                    "account": {
                        "wallet_balance": float(acc.wallet_balance),
                        "equity": float(acc.equity),
                        "peak_equity": float(acc.peak_equity),
                        "position_side": int(acc.position_side),
                        "position_qty": float(acc.position_qty),
                        "entry_price": float(acc.entry_price),
                        "sl_price": None if acc.sl_price is None else float(acc.sl_price),
                        "tp_price": None if acc.tp_price is None else float(acc.tp_price),
                        "liq_price": None if acc.liq_price is None else float(acc.liq_price),
                        "hold_candles": int(acc.hold_candles),
                        "cooldown_remaining": int(acc.cooldown_remaining),
                        "total_trades": int(acc.total_trades),
                        "liquidated": bool(acc.liquidated),
                        "inactive_candles": int(acc.inactive_candles),
                        "entry_wallet_balance": float(acc.entry_wallet_balance),
                    },
                }
            )

        genealogy_payload = [
            {
                "event_type": ev.event_type,
                "step_idx": int(ev.step_idx),
                "ts_ms": int(ev.ts_ms),
                "bot_id": ev.bot_id,
                "breed": ev.breed.value,
                "parent_ids": list(ev.parent_ids),
                "generation": int(ev.generation),
                "reason": ev.reason,
                "final_equity": float(ev.final_equity),
                "fitness": float(ev.fitness),
            }
            for ev in self.genealogy_log
        ]

        return {
            "next_seq": int(self._next_seq),
            "births_total": int(self.births_total),
            "deaths_total": int(self.deaths_total),
            "death_counts_by_reason": dict(self.death_counts_by_reason),
            "recent_death_steps": list(self._recent_death_steps),
            "recent_birth_steps": list(self._recent_birth_steps),
            "genealogy_log": genealogy_payload,
            "equity_curve_history": list(self.equity_curve_history),
            "bots": bots_payload,
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore living population, genealogy, and equity history from a checkpoint."""
        raw_bots = state.get("bots", [])
        if not isinstance(raw_bots, list) or len(raw_bots) != self.total_population:
            raise ValueError(
                f"Checkpoint population size mismatch: expected {self.total_population}, "
                f"got {len(raw_bots) if isinstance(raw_bots, list) else 'invalid'}"
            )

        self._next_seq = int(state.get("next_seq", len(raw_bots)))
        self.births_total = int(state.get("births_total", 0))
        self.deaths_total = int(state.get("deaths_total", 0))
        raw_reasons = state.get("death_counts_by_reason", {})
        self.death_counts_by_reason = {r.value: 0 for r in DeathReason}
        if isinstance(raw_reasons, dict):
            for k, v in raw_reasons.items():
                self.death_counts_by_reason[str(k)] = int(v)

        self._recent_death_steps = deque(int(s) for s in state.get("recent_death_steps", []))
        self._recent_birth_steps = deque(int(s) for s in state.get("recent_birth_steps", []))

        self.genealogy_log = deque(maxlen=512)
        for ev in state.get("genealogy_log", []):
            if not isinstance(ev, dict):
                continue
            ev_type = str(ev.get("event_type", "birth"))
            if ev_type not in ("birth", "death", "cryobank_reinjection"):
                ev_type = "birth"
            self.genealogy_log.append(
                VitalEvent(
                    event_type=ev_type,  # type: ignore[arg-type]
                    step_idx=int(ev.get("step_idx", 0)),
                    ts_ms=int(ev.get("ts_ms", 0)),
                    bot_id=str(ev.get("bot_id", "")),
                    breed=BreedType(str(ev["breed"])),
                    parent_ids=tuple(str(p) for p in ev.get("parent_ids", [])),
                    generation=int(ev.get("generation", 0)),
                    reason=None if ev.get("reason") is None else str(ev["reason"]),
                    final_equity=float(ev.get("final_equity", 100.0)),
                    fitness=float(ev.get("fitness", 0.0)),
                )
            )

        self.equity_curve_history = deque(
            (dict(pt) for pt in state.get("equity_curve_history", []) if isinstance(pt, dict)),
            maxlen=512,
        )

        restored_bots: list[BotRecord] = []
        lam_bloat = float(self.breeds_config.gp_anti_bloat_lambda)
        for item in raw_bots:
            slot_idx = int(item["slot_idx"])
            bot_id = str(item["bot_id"])
            breed = BreedType(str(item["breed"]))
            genome = item["genome"]
            agent_seed = derive_seed(self.seed, "restore", slot_idx, bot_id)
            agent = self.registry.create_agent(
                breed=breed,
                bot_id=bot_id,
                seed=agent_seed,
                genome=genome,
            )
            acc_d = item["account"]
            acct = AccountState(
                wallet_balance=float(acc_d["wallet_balance"]),
                equity=float(acc_d["equity"]),
                peak_equity=float(acc_d["peak_equity"]),
                position_side=PositionSide(int(acc_d["position_side"])),
                position_qty=float(acc_d["position_qty"]),
                entry_price=float(acc_d["entry_price"]),
                sl_price=None if acc_d.get("sl_price") is None else float(acc_d["sl_price"]),
                tp_price=None if acc_d.get("tp_price") is None else float(acc_d["tp_price"]),
                liq_price=None if acc_d.get("liq_price") is None else float(acc_d["liq_price"]),
                hold_candles=int(acc_d.get("hold_candles", 0)),
                cooldown_remaining=int(acc_d.get("cooldown_remaining", 0)),
                total_trades=int(acc_d.get("total_trades", 0)),
                liquidated=bool(acc_d.get("liquidated", False)),
                inactive_candles=int(acc_d.get("inactive_candles", 0)),
                entry_wallet_balance=float(
                    acc_d.get("entry_wallet_balance", acc_d["wallet_balance"])
                ),
            )
            r_trades = deque(
                (int(pair[0]), float(pair[1])) for pair in item.get("rolling_trade_returns", [])
            )
            r_eqs = deque(float(x) for x in item.get("rolling_equities", [acct.equity]))
            bot_trades: deque[dict[str, Any]] = deque(
                (dict(t) for t in item.get("recent_trades", []) if isinstance(t, dict)),
                maxlen=120,
            )
            bloat = float(item.get("bloat_penalty", _extract_bloat(agent, lam_bloat)))
            window_rets = [r for _, r in r_trades]
            rolling_dd = 0.0
            peak = 0.0
            for eq in r_eqs:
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
                bloat_penalty=bloat,
                config=self.ecology_config,
            )
            rec = BotRecord(
                slot_idx=slot_idx,
                bot_id=bot_id,
                breed=breed,
                agent=agent,
                genome_hash=str(item.get("genome_hash") or _extract_genome_hash(agent)),
                account=acct,
                parent_ids=tuple(str(p) for p in item.get("parent_ids", [])),
                generation=int(item.get("generation", 0)),
                birth_step=int(item.get("birth_step", 0)),
                age_candles=int(item.get("age_candles", 0)),
                closed_trades=int(item.get("closed_trades", 0)),
                rolling_trade_returns=r_trades,
                rolling_equities=r_eqs,
                fitness=float(item.get("fitness", breakdown.score)),
                mature=bool(item.get("mature", False)),
                metabolic_drained=bool(item.get("metabolic_drained", False)),
                last_metabolic_drain=float(item.get("last_metabolic_drain", 0.0)),
                bloat_penalty=bloat,
                recent_trades=bot_trades,
                last_breakdown=breakdown,
            )
            restored_bots.append(rec)

        restored_bots.sort(key=lambda b: b.slot_idx)
        self.bots = restored_bots


Population = PopulationManager
