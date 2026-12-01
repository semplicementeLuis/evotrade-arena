"""Maturity gate, speciation breed floor allocation, tournament selection, and reproduction."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from evotrade.breeds.genome_ops import (
    crossover_genomes,
    mutate_large,
    mutate_small,
    random_genome,
)
from evotrade.core.config import BreedsConfig, EcologyConfig
from evotrade.core.rng import derive_seed, make_numpy_rng
from evotrade.core.types import BreedType


def is_mature(
    age_candles: int,
    closed_trades: int,
    min_age_candles: int = 720,
    min_closed_trades: int = 25,
) -> bool:
    """Return True iff bot meets both minimum age and minimum closed trades."""
    return int(age_candles) >= int(min_age_candles) and int(closed_trades) >= int(min_closed_trades)


check_maturity = is_mature


def compute_breed_floors(
    total_population: int,
    enabled_breeds: Sequence[BreedType],
    breed_floor_pct: float = 0.10,
) -> dict[BreedType, int]:
    """Compute reserved carrying-capacity floor slots per enabled breed."""
    floor_n = max(0, math.floor(float(total_population) * float(breed_floor_pct)))
    return {breed: floor_n for breed in enabled_breeds}


def plan_breed_allocations(
    current_counts: dict[BreedType, int],
    n_slots: int,
    breed_scores: dict[BreedType, float],
    floors: dict[BreedType, int],
    rng: np.random.Generator,
) -> list[BreedType]:
    """Assign replacement slots to enforce 10% breed floors first, then contest by fitness."""
    if n_slots <= 0:
        return []
    ordered_breeds = list(floors.keys())
    if not ordered_breeds:
        raise ValueError("floors must contain at least one BreedType")

    assigned: list[BreedType] = []
    # Phase 1: Satisfy carrying-capacity floor deficits deterministically
    deficits: list[tuple[int, int, BreedType]] = []
    for idx, br in enumerate(ordered_breeds):
        cur = int(current_counts.get(br, 0))
        req = int(floors.get(br, 0))
        deficit = max(0, req - cur)
        if deficit > 0:
            deficits.append((-deficit, idx, br))
    deficits.sort()

    for neg_def, _, br in deficits:
        need = -neg_def
        while need > 0 and len(assigned) < n_slots:
            assigned.append(br)
            need -= 1
        if len(assigned) >= n_slots:
            break

    # Phase 2: Allocate remaining contested slots across breeds proportional to breed fitness
    remaining = n_slots - len(assigned)
    if remaining > 0:
        raw_scores = np.array(
            [
                float(breed_scores.get(br, 0.0))
                if math.isfinite(float(breed_scores.get(br, 0.0)))
                else 0.0
                for br in ordered_breeds
            ],
            dtype=np.float64,
        )
        shifted = np.clip(raw_scores - float(np.max(raw_scores)), -20.0, 0.0)
        weights = np.exp(shifted)
        total_w = float(np.sum(weights))
        probs = (
            weights / total_w
            if total_w > 0.0 and math.isfinite(total_w)
            else np.full(len(ordered_breeds), 1.0 / len(ordered_breeds), dtype=np.float64)
        )
        chosen_indices = rng.choice(len(ordered_breeds), size=remaining, replace=True, p=probs)
        for ci in chosen_indices:
            assigned.append(ordered_breeds[int(ci)])

    return assigned


def tournament_select[T](
    candidates: Sequence[T],
    score_fn: Callable[[T], float],
    k: int,
    rng: np.random.Generator,
) -> T:
    """Deterministically select highest-scoring candidate from a k-sample tournament."""
    if not candidates:
        raise ValueError("tournament_select requires at least one candidate")
    n = len(candidates)
    eff_k = max(1, min(int(k), n))
    sample_idx = rng.choice(n, size=eff_k, replace=False)
    best_idx = int(sample_idx[0])
    best_score = float(score_fn(candidates[best_idx]))
    if not math.isfinite(best_score):
        best_score = -1e18
    for idx in sample_idx[1:]:
        i_int = int(idx)
        sc = float(score_fn(candidates[i_int]))
        if not math.isfinite(sc):
            sc = -1e18
        if sc > best_score:
            best_score = sc
            best_idx = i_int
    return candidates[best_idx]


def select_parents_tournament[T](
    candidates: Sequence[T],
    score_fn: Callable[[T], float],
    rng: np.random.Generator,
    tournament_k: int = 4,
    crossover_rate: float = 0.65,
    is_mature_fn: Callable[[T], bool] | None = None,
) -> list[T]:
    """Select 1 or 2 intra-breed parents, prioritizing mature candidates when available."""
    if not candidates:
        return []
    pool: Sequence[T] = candidates
    if is_mature_fn is not None:
        mature_pool = [c for c in candidates if is_mature_fn(c)]
        if not mature_pool:
            return []
        pool = mature_pool

    p1 = tournament_select(pool, score_fn=score_fn, k=tournament_k, rng=rng)
    if len(pool) >= 2 and float(rng.random()) < float(crossover_rate):
        remaining = [c for c in pool if c is not p1]
        if remaining:
            p2 = tournament_select(remaining, score_fn=score_fn, k=tournament_k, rng=rng)
            return [p1, p2]
    return [p1]


def reproduce_offspring(
    target_breed: BreedType,
    mature_candidates: Sequence[tuple[str, dict[str, Any], float, int]],
    fallback_candidates: Sequence[tuple[str, dict[str, Any], float, int]],
    cryobank_candidates: Sequence[tuple[str, dict[str, Any], float, int]],
    config: EcologyConfig,
    breeds_config: BreedsConfig,
    seed: int,
    *,
    small_mutation_rate: float | None = None,
    large_mutation_rate: float | None = None,
    crossover_rate: float | None = None,
) -> tuple[dict[str, Any], tuple[str, ...], int]:
    """Produce a fresh offspring genome without ever mutating living parent genomes."""
    rng = make_numpy_rng(seed, "reproduce", target_breed.value)
    eff_crossover = float(
        config.crossover_rate if crossover_rate is None else crossover_rate
    )
    eff_small_rate = float(
        config.small_mutation_rate if small_mutation_rate is None else small_mutation_rate
    )
    eff_large_rate = float(
        config.large_mutation_rate if large_mutation_rate is None else large_mutation_rate
    )

    _ = fallback_candidates  # Immature living bots must never reproduce
    pool: Sequence[tuple[str, dict[str, Any], float, int]] = ()
    if mature_candidates:
        pool = mature_candidates
    elif cryobank_candidates:
        pool = cryobank_candidates

    if not pool:
        fresh_seed = derive_seed(seed, "fresh", target_breed.value)
        genome = random_genome(target_breed, seed=fresh_seed, config=breeds_config)
        return genome, (), 1

    parents = select_parents_tournament(
        pool,
        score_fn=lambda item: item[2],
        rng=rng,
        tournament_k=config.tournament_k,
        crossover_rate=eff_crossover,
    )

    if len(parents) == 2:
        p1, p2 = parents
        cross_seed = derive_seed(seed, "cross", p1[0], p2[0])
        child_genome = crossover_genomes(
            genome_a=p1[1],
            genome_b=p2[1],
            seed=cross_seed,
            breed=target_breed,
            config=breeds_config,
        )
        parent_ids: tuple[str, ...] = (p1[0], p2[0])
        generation = max(int(p1[3]), int(p2[3])) + 1
    else:
        p1 = parents[0]
        child_genome = copy.deepcopy(p1[1])
        parent_ids = (p1[0],)
        generation = int(p1[3]) + 1

    if float(rng.random()) < eff_small_rate:
        small_seed = derive_seed(seed, "small_mut", target_breed.value)
        child_genome = mutate_small(
            genome=child_genome,
            seed=small_seed,
            sigma=config.small_mutation_sigma,
            config=breeds_config,
            breed=target_breed,
        )
    if float(rng.random()) < eff_large_rate:
        large_seed = derive_seed(seed, "large_mut", target_breed.value)
        child_genome = mutate_large(
            genome=child_genome,
            seed=large_seed,
            sigma=config.large_mutation_sigma,
            config=breeds_config,
            breed=target_breed,
        )

    return child_genome, parent_ids, generation
