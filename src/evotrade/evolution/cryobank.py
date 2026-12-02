"""Multi-Regime Cryobank Hall-of-Fame archiving and regime-shift/mortality re-injection."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from evotrade.breeds.genome_ops import genome_hash, mutate_small
from evotrade.core.config import BreedsConfig
from evotrade.core.rng import derive_seed, make_numpy_rng
from evotrade.core.types import BreedType, RegimeTag


@dataclass(frozen=True, slots=True)
class CryobankEntry:
    """Archived elite strategy tagged by market regime and breed."""

    bot_id: str
    breed: BreedType
    regime: RegimeTag
    genome: dict[str, Any]
    genome_hash: str
    fitness: float
    generation: int
    parent_ids: tuple[str, ...]
    archived_step: int
    closed_trades: int = 0


def _coerce_regime(
    regime: RegimeTag | str | None = None,
    regime_tag: RegimeTag | str | None = None,
) -> RegimeTag:
    raw = regime if regime is not None else regime_tag
    if raw is None:
        return RegimeTag.SIDEWAYS
    return raw if isinstance(raw, RegimeTag) else RegimeTag(str(raw))


def _coerce_breed(breed: BreedType | str) -> BreedType:
    return breed if isinstance(breed, BreedType) else BreedType(str(breed))


class MultiRegimeCryobank:
    """Regime-indexed Hall-of-Fame maintaining deduplicated elite genomes across 4 regimes."""

    def __init__(
        self,
        capacity_per_regime: int = 24,
        reinjection_pct: float = 0.12,
        cooldown_candles: int = 120,
        *,
        cryobank_reinjection_pct: float | None = None,
        regime_shift_cooldown_candles: int | None = None,
        seed: int = 42,
        breeds_config: BreedsConfig | None = None,
        small_mutation_sigma: float = 0.05,
    ) -> None:
        self.capacity_per_regime = max(1, int(capacity_per_regime))
        self.reinjection_pct = float(
            cryobank_reinjection_pct if cryobank_reinjection_pct is not None else reinjection_pct
        )
        self.cooldown_candles = max(
            0,
            int(
                regime_shift_cooldown_candles
                if regime_shift_cooldown_candles is not None
                else cooldown_candles
            ),
        )
        self.seed = int(seed)
        self.breeds_config = breeds_config or BreedsConfig()
        self.small_mutation_sigma = float(small_mutation_sigma)

        self._buckets: dict[RegimeTag, list[CryobankEntry]] = {reg: [] for reg in RegimeTag}
        self._last_reinjection_step: int | None = None
        self._reinjections_total: int = 0
        self._last_reinjection_reason: str | None = None

    @property
    def last_reinjection_step(self) -> int | None:
        return self._last_reinjection_step

    @property
    def reinjections_total(self) -> int:
        return self._reinjections_total

    def can_reinject(self, step_idx: int) -> bool:
        """Return True iff cooldown has elapsed (first trigger is never blocked)."""
        if self._last_reinjection_step is None:
            return True
        return (int(step_idx) - self._last_reinjection_step) >= self.cooldown_candles

    def archive(
        self,
        regime: RegimeTag | str | None = None,
        *,
        regime_tag: RegimeTag | str | None = None,
        breed: BreedType | str,
        genome: dict[str, Any],
        fitness: float,
        bot_id: str,
        generation: int = 0,
        step_idx: int = 0,
        parent_ids: Sequence[str] = (),
        closed_trades: int = 0,
    ) -> bool:
        """Store an elite genome in the requested regime bucket, deduplicated by genome_hash."""
        fit = float(fitness)
        if not math.isfinite(fit):
            return False
        reg = _coerce_regime(regime, regime_tag)
        br = _coerce_breed(breed)
        genome_copy = copy.deepcopy(genome)
        g_hash = genome_hash(genome_copy)
        entry = CryobankEntry(
            bot_id=str(bot_id),
            breed=br,
            regime=reg,
            genome=genome_copy,
            genome_hash=g_hash,
            fitness=fit,
            generation=int(generation),
            parent_ids=tuple(str(p) for p in parent_ids),
            archived_step=int(step_idx),
            closed_trades=int(closed_trades),
        )

        bucket = self._buckets[reg]
        for idx, existing in enumerate(bucket):
            if existing.genome_hash == g_hash:
                if fit > existing.fitness:
                    bucket[idx] = entry
                    bucket.sort(key=lambda e: (-e.fitness, e.archived_step, e.bot_id))
                    return True
                return False

        bucket.append(entry)
        bucket.sort(key=lambda e: (-e.fitness, e.archived_step, e.bot_id))
        if len(bucket) > self.capacity_per_regime:
            del bucket[self.capacity_per_regime :]
        return any(e.genome_hash == g_hash for e in bucket)

    record = archive
    add = archive
    insert = archive
    push = archive
    store = archive

    def get_entries(
        self,
        regime: RegimeTag | str | None = None,
        breed: BreedType | None = None,
    ) -> list[CryobankEntry]:
        """Return archived entries for a specific regime (or all regimes), optionally by breed."""
        if regime is not None:
            entries = list(self._buckets[_coerce_regime(regime)])
        else:
            entries = [e for reg in RegimeTag for e in self._buckets[reg]]
        if breed is not None:
            entries = [e for e in entries if e.breed == breed]
        entries.sort(key=lambda e: (-e.fitness, e.archived_step, e.bot_id))
        return entries

    def total_archived(self) -> int:
        return sum(len(b) for b in self._buckets.values())

    def commit_reinjection(
        self,
        actual_count: int,
        step_idx: int,
        reason: str = "regime_shift",
    ) -> None:
        """Record the actual number of placed Cryobank offspring after slot allocation."""
        cnt = max(0, int(actual_count))
        if cnt <= 0:
            return
        self._last_reinjection_step = int(step_idx)
        self._reinjections_total += cnt
        self._last_reinjection_reason = reason

    def sample_offspring(
        self,
        regime: RegimeTag | str | None = None,
        *,
        regime_tag: RegimeTag | str | None = None,
        n: int | None = None,
        count: int | None = None,
        population_size: int = 144,
        step_idx: int = 0,
        seed: int | None = None,
        respect_cooldown: bool = True,
        fallback_other_regimes: bool = False,
        reason: str = "regime_shift",
        commit_count: bool = True,
    ) -> list[CryobankEntry]:
        """Sample mutated Cryobank offspring for re-injection (10-15% of population)."""
        if respect_cooldown and not self.can_reinject(step_idx):
            return []

        reg = _coerce_regime(regime, regime_tag)
        bucket = list(self._buckets[reg])
        if not bucket and fallback_other_regimes:
            bucket = self.get_entries(regime=None)
        if not bucket:
            return []

        req_n = n if n is not None else count
        if req_n is None:
            target_n = round(float(population_size) * self.reinjection_pct)
        else:
            target_n = int(req_n)
        if target_n <= 0:
            return []

        eff_seed = self.seed if seed is None else int(seed)
        rng = make_numpy_rng(eff_seed, "cryobank_sample", reg.value, int(step_idx))

        # Favor higher-fitness entries deterministically via rank weights
        ranks = np.arange(len(bucket), 0, -1, dtype=np.float64)
        probs = ranks / float(np.sum(ranks))
        chosen_indices = rng.choice(len(bucket), size=target_n, replace=True, p=probs)

        offspring: list[CryobankEntry] = []
        for idx_out, b_idx in enumerate(chosen_indices):
            template = bucket[int(b_idx)]
            mut_seed = derive_seed(eff_seed, "cryo_mut", int(step_idx), idx_out, template.bot_id)
            mutated_g = mutate_small(
                genome=template.genome,
                seed=mut_seed,
                sigma=self.small_mutation_sigma,
                config=self.breeds_config,
                breed=template.breed,
            )
            offspring.append(
                CryobankEntry(
                    bot_id=template.bot_id,
                    breed=template.breed,
                    regime=reg,
                    genome=mutated_g,
                    genome_hash=genome_hash(mutated_g),
                    fitness=template.fitness,
                    generation=template.generation + 1,
                    parent_ids=(template.bot_id,),
                    archived_step=int(step_idx),
                    closed_trades=0,
                )
            )

        if commit_count:
            self.commit_reinjection(
                actual_count=len(offspring),
                step_idx=step_idx,
                reason=reason,
            )
        return offspring

    sample_for_injection = sample_offspring
    get_reinjection_genomes = sample_offspring
    reinject = sample_offspring
    sample = sample_offspring

    def summary(self) -> dict[str, Any]:
        """Return JSON-serializable summary for M4 telemetry & /api/cryobank."""
        by_regime: dict[str, list[dict[str, Any]]] = {}
        counts_by_regime: dict[str, int] = {}
        for reg in RegimeTag:
            entries = self._buckets[reg]
            counts_by_regime[reg.value] = len(entries)
            by_regime[reg.value] = [
                {
                    "bot_id": e.bot_id,
                    "breed": e.breed.value,
                    "genome_hash": e.genome_hash,
                    "fitness": round(e.fitness, 6),
                    "generation": e.generation,
                    "archived_step": e.archived_step,
                    "closed_trades": e.closed_trades,
                }
                for e in entries[:8]
            ]
        return {
            "total_archived": self.total_archived(),
            "capacity_per_regime": self.capacity_per_regime,
            "reinjection_pct": self.reinjection_pct,
            "cooldown_candles": self.cooldown_candles,
            "last_reinjection_step": self._last_reinjection_step,
            "reinjections_total": self._reinjections_total,
            "last_reinjection_reason": self._last_reinjection_reason,
            "counts_by_regime": counts_by_regime,
            "top_by_regime": by_regime,
        }

    def get_state(self) -> dict[str, Any]:
        """Serialize full Cryobank Hall-of-Fame (including genomes) for checkpointing."""
        buckets_out: dict[str, list[dict[str, Any]]] = {}
        for reg in RegimeTag:
            buckets_out[reg.value] = [
                {
                    "bot_id": e.bot_id,
                    "breed": e.breed.value,
                    "regime": e.regime.value,
                    "genome": copy.deepcopy(e.genome),
                    "genome_hash": e.genome_hash,
                    "fitness": float(e.fitness),
                    "generation": int(e.generation),
                    "parent_ids": list(e.parent_ids),
                    "archived_step": int(e.archived_step),
                    "closed_trades": int(e.closed_trades),
                }
                for e in self._buckets[reg]
            ]
        return {
            "capacity_per_regime": self.capacity_per_regime,
            "reinjection_pct": self.reinjection_pct,
            "cooldown_candles": self.cooldown_candles,
            "last_reinjection_step": self._last_reinjection_step,
            "reinjections_total": self._reinjections_total,
            "last_reinjection_reason": self._last_reinjection_reason,
            "buckets": buckets_out,
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore full Cryobank Hall-of-Fame from a checkpoint dictionary."""
        last_step = state.get("last_reinjection_step")
        self._last_reinjection_step = None if last_step is None else int(last_step)
        self._reinjections_total = int(state.get("reinjections_total", 0))
        last_reason = state.get("last_reinjection_reason")
        self._last_reinjection_reason = None if last_reason is None else str(last_reason)

        self._buckets = {reg: [] for reg in RegimeTag}
        raw_buckets = state.get("buckets", {})
        if isinstance(raw_buckets, dict):
            for reg in RegimeTag:
                raw_list = raw_buckets.get(reg.value, [])
                if not isinstance(raw_list, list):
                    continue
                entries: list[CryobankEntry] = []
                for item in raw_list:
                    if not isinstance(item, dict):
                        continue
                    genome_copy = copy.deepcopy(item.get("genome", {}))
                    g_hash = str(item.get("genome_hash") or genome_hash(genome_copy))
                    entries.append(
                        CryobankEntry(
                            bot_id=str(item["bot_id"]),
                            breed=BreedType(str(item["breed"])),
                            regime=reg,
                            genome=genome_copy,
                            genome_hash=g_hash,
                            fitness=float(item.get("fitness", 0.0)),
                            generation=int(item.get("generation", 0)),
                            parent_ids=tuple(str(p) for p in item.get("parent_ids", [])),
                            archived_step=int(item.get("archived_step", 0)),
                            closed_trades=int(item.get("closed_trades", 0)),
                        )
                    )
                entries.sort(key=lambda e: (-e.fitness, e.archived_step, e.bot_id))
                self._buckets[reg] = entries[: self.capacity_per_regime]


Cryobank = MultiRegimeCryobank
