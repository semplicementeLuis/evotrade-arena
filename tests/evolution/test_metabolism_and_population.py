"""Unit tests for evotrade.ecology.metabolism and evotrade.ecology.population."""

from __future__ import annotations

import numpy as np

from evotrade.breeds.genome_ops import random_genome
from evotrade.core.config import load_config
from evotrade.core.types import (
    AccountState,
    BreedType,
    Candle1m,
    DeathReason,
    MarketStepView,
    PartialCandle5m,
    RegimeTag,
)
from evotrade.ecology.metabolism import (
    apply_metabolic_decay,
    check_death,
    classify_death,
    compute_metabolic_decay,
    evaluate_death,
)
from evotrade.ecology.population import PopulationManager
from evotrade.ecology.runner import ArenaRunner
from evotrade.evolution.cryobank import MultiRegimeCryobank
from evotrade.sim.constraints import resolve_pair_constraints
from evotrade.sim.engine import BatchedSimulatorEngine


def test_death_classification_exact_boundaries_and_precedence() -> None:
    assert check_death is evaluate_death and check_death is classify_death

    # 50% Critical drawdown boundary
    assert (
        check_death(
            AccountState(wallet_balance=50.01, equity=50.01, peak_equity=100.0),
            dd_threshold=0.50,
        )
        is None
    )
    assert (
        check_death(
            AccountState(wallet_balance=50.00, equity=50.00, peak_equity=100.0),
            dd_threshold=0.50,
        )
        == DeathReason.CRITICAL_DRAWDOWN
    )

    # Liquidation takes precedence over critical drawdown
    assert (
        check_death(
            AccountState(wallet_balance=10.0, equity=10.0, peak_equity=100.0, liquidated=True),
            dd_threshold=0.50,
        )
        == DeathReason.LIQUIDATION
    )

    # Metabolic decay takes precedence when drain caused bankruptcy/DD/liquidation
    assert (
        check_death(
            AccountState(wallet_balance=4.9, equity=4.9, peak_equity=5.0),
            dd_threshold=0.50,
            min_tradable_equity=5.0,
            metabolic_drained=True,
        )
        == DeathReason.METABOLIC_DECAY
    )

    # < min_tradable_equity boundary
    assert (
        check_death(
            AccountState(wallet_balance=5.0, equity=5.0, peak_equity=5.0),
            min_tradable_equity=5.0,
        )
        is None
    )
    assert (
        check_death(
            AccountState(wallet_balance=4.99, equity=4.99, peak_equity=5.0),
            min_tradable_equity=5.0,
        )
        == DeathReason.BANKRUPTCY_MIN_NOTIONAL
    )


def test_metabolic_decay_dual_grace_periods_and_sim_drain() -> None:
    assert compute_metabolic_decay is apply_metabolic_decay

    # During newborn or inactivity grace -> 0.0
    assert (
        compute_metabolic_decay(
            equity=100.0,
            age_candles=59,
            inactive_candles=200,
            newborn_grace_candles=60,
            inactivity_grace_candles=120,
        )
        == 0.0
    )
    assert (
        compute_metabolic_decay(
            equity=100.0,
            age_candles=119,
            inactive_candles=119,
            newborn_grace_candles=60,
            inactivity_grace_candles=120,
        )
        == 0.0
    )
    # Exact boundary -> positive drain
    drain = compute_metabolic_decay(
        equity=100.0,
        age_candles=120,
        inactive_candles=120,
        newborn_grace_candles=60,
        inactivity_grace_candles=120,
        metabolic_decay_per_hour=0.60,
    )
    assert drain > 0.0

    # Simulator drain integration eventually forces death via METABOLIC_DECAY
    constraints = resolve_pair_constraints("BTC/USDT")
    sim = BatchedSimulatorEngine(batch_size=2, constraints=constraints, initial_capital=100.0)
    drains = np.array([96.0, 0.0], dtype=np.float64)
    sim.apply_metabolic_drain(drains)
    snaps = sim.snapshots()
    assert check_death(snaps[0], min_tradable_equity=5.0, metabolic_drained=True) == (
        DeathReason.METABOLIC_DECAY
    )
    assert check_death(snaps[1], min_tradable_equity=5.0, metabolic_drained=False) is None


def test_population_144_breed_floor_wipeout_and_leaderboard() -> None:
    cfg = load_config(
        overrides={
            "ecology": {
                "min_age_candles": 100,
                "min_closed_trades": 25,
            }
        }
    )
    pop = PopulationManager(cfg, seed=7)
    assert len(pop.bots) == 144
    for br in BreedType:
        assert pop.breed_counts()[br] == 24
    for b in pop.bots:
        assert b.account.equity == 100.0
        assert b.account.wallet_balance == 100.0
        assert b.generation == 0
        assert b.parent_ids == ()

    # Mature-only leaderboard must exclude immature bots even with high fitness
    pop.bots[0].fitness = 10.0
    pop.bots[0].age_candles = 100
    pop.bots[0].closed_trades = 24
    assert pop.get_leaderboard(mature_only=True) == []

    pop.bots[0].closed_trades = 25
    pop.bots[0].mature = True
    lb = pop.get_leaderboard(mature_only=True)
    assert len(lb) == 1
    assert lb[0]["bot_id"] == pop.bots[0].bot_id
    assert lb[0]["closed_trades"] == 25

    # Wipe out all 24 bots of LINEAR_LOGISTIC -> immediately restores >= 14
    sim = BatchedSimulatorEngine(
        batch_size=144,
        constraints=resolve_pair_constraints(cfg.sim.symbol, cfg.sim),
        initial_capital=100.0,
    )
    cryobank = MultiRegimeCryobank()
    for b in pop.bots:
        if b.breed == BreedType.LINEAR_LOGISTIC:
            b.account.equity = 0.0
            b.account.wallet_balance = 0.0
            b.account.liquidated = True
    pop.sync_accounts_to_sim(sim)
    stats = pop.process_deaths_and_respawns(
        sim=sim,
        cryobank=cryobank,
        regime_tag=RegimeTag.SIDEWAYS,
        prev_regime=RegimeTag.SIDEWAYS,
        step_idx=1,
        ts_ms=1_736_917_260_000,
    )
    assert stats["deaths"] == 24
    assert stats["respawns"] == 24
    assert len(pop.bots) == 144
    assert pop.breed_counts()[BreedType.LINEAR_LOGISTIC] >= 14
    for b in pop.bots:
        assert b.bot_id not in b.parent_ids


def test_population_maturity_gate_blocks_immature_reproduction_on_early_death() -> None:
    cfg = load_config(
        overrides={
            "ecology": {
                "min_age_candles": 720,
                "min_closed_trades": 25,
            }
        }
    )
    pop = PopulationManager(cfg, seed=19)
    sim = BatchedSimulatorEngine(
        batch_size=144,
        constraints=resolve_pair_constraints(cfg.sim.symbol, cfg.sim),
        initial_capital=100.0,
    )
    cryobank = MultiRegimeCryobank()

    # Make all survivors old enough (800) except still 1 trade shy (24 < 25) -> all immature
    for b in pop.bots:
        b.age_candles = 800
        b.closed_trades = 24
        b.mature = False

    victim_slot = 0
    victim = pop.bots[victim_slot]
    victim.age_candles = 1
    victim.closed_trades = 0
    victim.account.equity = 0.0
    victim.account.wallet_balance = 0.0
    victim.account.liquidated = True
    pop.sync_accounts_to_sim(sim)

    stats = pop.process_deaths_and_respawns(
        sim=sim,
        cryobank=cryobank,
        regime_tag=RegimeTag.SIDEWAYS,
        prev_regime=RegimeTag.SIDEWAYS,
        step_idx=1,
        ts_ms=1_736_917_260_000,
    )
    assert stats["deaths"] == 1
    assert stats["respawns"] == 1
    respawned = pop.bots[victim_slot]
    assert respawned.bot_id != victim.bot_id
    assert respawned.parent_ids == ()

    # Also verify via ArenaRunner killing a bot at step 1 (all survivors immature)
    runner = ArenaRunner(
        config=load_config(
            overrides={
                "data": {"mode": "synthetic_only"},
                "ecology": {"min_age_candles": 720, "min_closed_trades": 25},
            }
        ),
        seed=29,
        device="cpu",
    )
    runner.step()
    kill_bot = runner.population.bots[108]
    old_id = kill_bot.bot_id
    kill_bot.account.equity = 0.0
    kill_bot.account.wallet_balance = 0.0
    kill_bot.account.liquidated = True
    runner.step()
    new_bot = runner.population.bots[108]
    assert new_bot.bot_id != old_id
    assert new_bot.parent_ids == ()


def test_cryobank_displacement_does_not_self_trigger_and_deaths_reconcile() -> None:
    cfg = load_config(
        overrides={
            "data": {"mode": "synthetic_only"},
            "ecology": {
                "min_tradable_equity": 0.0,
                "critical_drawdown_pct": 0.99,
                "newborn_grace_candles": 10000,
                "mortality_spike_window_candles": 60,
                "mortality_spike_threshold": 0.10,
                "cryobank_reinjection_pct": 0.12,
                "regime_shift_cooldown_candles": 30,
            },
        }
    )
    runner = ArenaRunner(config=cfg, seed=77, device="cpu")
    champ_g = random_genome(BreedType.RULE_SPECIALIST, seed=999, config=cfg.breeds)
    runner.cryobank.archive(
        regime=RegimeTag.SIDEWAYS,
        breed=BreedType.RULE_SPECIALIST,
        genome=champ_g,
        fitness=5.0,
        bot_id="champ_sideways",
        generation=2,
        step_idx=0,
    )

    base_ts = 1_736_917_200_000
    tels = []
    for i in range(96):
        ts = base_ts + i * 60_000
        c = Candle1m(
            ts_ms=ts,
            open=50_000.0,
            high=50_010.0,
            low=49_990.0,
            close=50_000.0,
            volume=10.0,
        )
        b_ts = (ts // 300_000) * 300_000
        partial = PartialCandle5m(
            bucket_ts_ms=b_ts,
            open=50_000.0,
            high=50_010.0,
            low=49_990.0,
            close=50_000.0,
            volume=10.0,
            elapsed_minutes=(i % 5) + 1,
            progress=((i % 5) + 1) / 5.0,
            is_5m_close=((i % 5) == 4),
        )
        view = MarketStepView(
            step_idx=i,
            symbol="BTC/USDT",
            candle_1m=c,
            last_closed_5m=None,
            partial_5m=partial,
            is_funding_step=False,
            source_mode="synthetic",
            regime_tag=RegimeTag.BULL_TREND if i == 0 else RegimeTag.SIDEWAYS,
        )
        if i == 50:
            # Also inject 2 natural deaths to verify natural + displacement death reconciliation
            for b in runner.population.bots[:2]:
                b.account.equity = 0.0
                b.account.wallet_balance = 0.0
                b.account.liquidated = True
        tels.append(runner.step(view))

    assert runner.population.death_counts_by_reason["cryobank_displacement"] == 17
    assert runner.population.death_counts_by_reason["liquidation"] == 2
    assert sum(int(t["step_deaths"]) for t in tels) == runner.population.deaths_total == 19
