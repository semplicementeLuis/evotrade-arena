"""Unit tests for evotrade.evolution.selection and evotrade.evolution.cryobank."""

from __future__ import annotations

import copy

from evotrade.breeds.genome_ops import genome_hash, random_genome
from evotrade.core.config import BreedsConfig, EcologyConfig
from evotrade.core.rng import make_numpy_rng
from evotrade.core.types import BreedType, RegimeTag
from evotrade.evolution.cryobank import Cryobank, MultiRegimeCryobank
from evotrade.evolution.selection import (
    check_maturity,
    compute_breed_floors,
    is_mature,
    plan_breed_allocations,
    reproduce_offspring,
    select_parents_tournament,
)


def test_maturity_gate_exact_boundaries() -> None:
    min_age = 180
    assert is_mature(min_age - 1, 25, min_age_candles=min_age, min_closed_trades=25) is False
    assert is_mature(min_age, 24, min_age_candles=min_age, min_closed_trades=25) is False
    assert is_mature(min_age, 25, min_age_candles=min_age, min_closed_trades=25) is True
    assert check_maturity(min_age + 50, 40, min_age_candles=min_age, min_closed_trades=25) is True


def test_breed_floors_and_contested_allocation() -> None:
    breeds = list(BreedType)
    floors = compute_breed_floors(144, breeds, breed_floor_pct=0.10)
    assert all(v == 14 for v in floors.values())
    assert sum(floors.values()) == 84

    # Suppose Breed 0 was wiped to 0 while others have 24
    counts = {br: 24 for br in breeds}
    counts[breeds[0]] = 0
    rng = make_numpy_rng(123)
    alloc = plan_breed_allocations(
        current_counts=counts,
        n_slots=24,
        breed_scores={br: 0.1 for br in breeds},
        floors=floors,
        rng=rng,
    )
    assert len(alloc) == 24
    assert alloc.count(breeds[0]) >= 14


def test_tournament_selection_filters_immature_and_preserves_parent_genomes() -> None:
    breeds_cfg = BreedsConfig()
    eco_cfg = EcologyConfig(
        crossover_rate=0.70,
        small_mutation_rate=0.80,
        large_mutation_rate=0.20,
    )
    breed = BreedType.LINEAR_LOGISTIC
    g1 = random_genome(breed, seed=10, config=breeds_cfg)
    g2 = random_genome(breed, seed=11, config=breeds_cfg)
    g1_snap = copy.deepcopy(g1)
    g2_snap = copy.deepcopy(g2)

    candidates = [
        ("mature_1", g1, 1.5, 1, True),
        ("mature_2", g2, 1.2, 2, True),
        ("immature_high", random_genome(breed, seed=12, config=breeds_cfg), 99.0, 0, False),
    ]
    rng = make_numpy_rng(77)
    picked = select_parents_tournament(
        candidates,
        score_fn=lambda c: c[2],
        rng=rng,
        tournament_k=4,
        crossover_rate=0.65,
        is_mature_fn=lambda c: c[4],
    )
    assert all(c[4] is True for c in picked)

    mature_pool = [(c[0], c[1], c[2], c[3]) for c in candidates if c[4]]
    child_a, p_ids_a, gen_a = reproduce_offspring(
        target_breed=breed,
        mature_candidates=mature_pool,
        fallback_candidates=[],
        cryobank_candidates=[],
        config=eco_cfg,
        breeds_config=breeds_cfg,
        seed=999,
    )
    child_b, p_ids_b, gen_b = reproduce_offspring(
        target_breed=breed,
        mature_candidates=mature_pool,
        fallback_candidates=[],
        cryobank_candidates=[],
        config=eco_cfg,
        breeds_config=breeds_cfg,
        seed=999,
    )
    assert child_a == child_b
    assert p_ids_a == p_ids_b
    assert gen_a == gen_b
    assert gen_a >= 2
    assert len(p_ids_a) in (1, 2)
    assert child_a["breed"] == breed.value
    # Living parent genomes must remain untouched
    assert g1 == g1_snap
    assert g2 == g2_snap


def test_reproduce_fallback_when_no_mature_or_cryobank() -> None:
    breeds_cfg = BreedsConfig()
    eco_cfg = EcologyConfig()
    g, parents, gen = reproduce_offspring(
        target_breed=BreedType.GP_TREE,
        mature_candidates=[],
        fallback_candidates=[],
        cryobank_candidates=[],
        config=eco_cfg,
        breeds_config=breeds_cfg,
        seed=42,
    )
    assert g["breed"] == BreedType.GP_TREE.value
    assert parents == ()
    assert gen == 1


def test_immature_bots_never_reproduce_even_with_fallback_candidates() -> None:
    breeds_cfg = BreedsConfig()
    eco_cfg = EcologyConfig()
    breed = BreedType.RULE_SPECIALIST
    immature_g = random_genome(breed, seed=77, config=breeds_cfg)

    rng = make_numpy_rng(88)
    picked = select_parents_tournament(
        [("immature_0", immature_g, 99.0, 0, False)],
        score_fn=lambda c: c[2],
        rng=rng,
        tournament_k=4,
        crossover_rate=0.65,
        is_mature_fn=lambda c: c[4],
    )
    assert picked == []

    child_g, parents, gen = reproduce_offspring(
        target_breed=breed,
        mature_candidates=[],
        fallback_candidates=[("immature_0", immature_g, 99.0, 0)],
        cryobank_candidates=[],
        config=eco_cfg,
        breeds_config=breeds_cfg,
        seed=123,
    )
    assert child_g["breed"] == breed.value
    assert parents == ()
    assert gen == 1


def test_cryobank_per_regime_capacity_dedup_and_cooldown() -> None:
    cb = MultiRegimeCryobank(
        capacity_per_regime=4,
        cryobank_reinjection_pct=0.12,
        regime_shift_cooldown_candles=20,
        seed=42,
    )
    assert isinstance(cb, Cryobank)

    # Empty regime returns [] and does NOT trigger cooldown
    assert cb.sample_offspring(regime=RegimeTag.BEAR_TREND, n=16, step_idx=5) == []
    assert cb.can_reinject(5) is True

    # Archive 6 distinct genomes in BULL_TREND -> capacity 4 retains top 4 by fitness
    for i in range(6):
        g = random_genome(BreedType.RULE_SPECIALIST, seed=100 + i)
        cb.archive(
            regime=RegimeTag.BULL_TREND,
            breed=BreedType.RULE_SPECIALIST,
            genome=g,
            fitness=float(i + 1),
            bot_id=f"elite_{i}",
            generation=1,
            step_idx=10 + i,
        )
    entries = cb.get_entries(regime=RegimeTag.BULL_TREND)
    assert len(entries) == 4
    assert [e.fitness for e in entries] == [6.0, 5.0, 4.0, 3.0]

    # Duplicate genome_hash with lower fitness is ignored; higher fitness updates
    dup_g = entries[0].genome
    assert (
        cb.archive(
            regime=RegimeTag.BULL_TREND,
            breed=BreedType.RULE_SPECIALIST,
            genome=dup_g,
            fitness=1.0,
            bot_id="dup_low",
            step_idx=20,
        )
        is False
    )
    assert (
        cb.archive(
            regime=RegimeTag.BULL_TREND,
            breed=BreedType.RULE_SPECIALIST,
            genome=dup_g,
            fitness=10.0,
            bot_id="dup_high",
            generation=1,
            step_idx=21,
        )
        is True
    )
    assert cb.get_entries(regime=RegimeTag.BULL_TREND)[0].fitness == 10.0

    # First re-injection succeeds (17 = round(144 * 0.12), within 10-15%)
    first_batch = cb.sample_offspring(
        regime=RegimeTag.BULL_TREND,
        population_size=144,
        step_idx=30,
    )
    assert 14 <= len(first_batch) <= 22
    assert all(e.generation >= 2 and len(e.parent_ids) == 1 for e in first_batch)
    assert all(genome_hash(e.genome) == e.genome_hash for e in first_batch)

    # Inside cooldown window -> blocked
    assert cb.can_reinject(40) is False
    assert cb.sample_offspring(regime=RegimeTag.BULL_TREND, population_size=144, step_idx=40) == []

    # At exact cooldown expiration (30 + 20 = 50) -> allowed
    assert cb.can_reinject(50) is True
    second_batch = cb.sample_offspring(
        regime=RegimeTag.BULL_TREND,
        population_size=144,
        step_idx=50,
    )
    assert 14 <= len(second_batch) <= 22
