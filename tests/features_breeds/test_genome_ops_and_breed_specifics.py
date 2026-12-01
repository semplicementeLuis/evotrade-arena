"""Tests for genetic operators and breed-specific invariants across all 6 breeds (R2-05)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

from evotrade.breeds import (
    GeneticProgrammingTree,
    MixtureOfExperts,
    NeuralNEAT,
    RuleBasedSpecialist,
    anti_bloat_penalty,
    complexity_penalty,
    compute_bloat_penalty,
    create_agent,
    create_evaluator,
    crossover,
    crossover_genomes,
    genome_hash,
    mutate_genome,
    mutate_large,
    mutate_small,
    random_genome,
)
from evotrade.breeds.gp_tree import tree_stats
from evotrade.breeds.neural_neat import NEAT_HIDDEN_TIERS
from evotrade.breeds.rule_specialist import RULE_ARCHETYPES
from evotrade.core.config import BreedsConfig
from evotrade.core.types import DEFAULT_PAIR_CONSTRAINTS, BreedType, OrderType
from evotrade.features import F_MKT, F_STATE, get_feature_index


@pytest.mark.parametrize("breed", list(BreedType))
def test_genetic_operators_pure_deterministic_and_valid(breed: BreedType) -> None:
    ga = random_genome(breed, seed=11)
    gb = random_genome(breed, seed=22)
    hash_a = genome_hash(ga)
    hash_b = genome_hash(gb)

    child1 = crossover(ga, gb, seed=33)
    child2 = crossover_genomes(parent_a=ga, parent_b=gb, breed=breed, seed=33)
    assert genome_hash(child1) == genome_hash(child2)
    assert genome_hash(ga) == hash_a and genome_hash(gb) == hash_b

    ms1 = mutate_small(child1, seed=44)
    ms2 = mutate_genome(child1, breed=breed, seed=44, exploratory=False)
    assert genome_hash(ms1) == genome_hash(ms2)
    assert genome_hash(ms1) != genome_hash(child1)

    ml = mutate_large(child1, seed=55)
    assert genome_hash(ml) != genome_hash(child1)

    # Cross-breed crossover must fail
    other = BreedType.GP_TREE if breed != BreedType.GP_TREE else BreedType.LINEAR_LOGISTIC
    with pytest.raises(ValueError):
        crossover(ga, random_genome(other, seed=9), seed=1)

    # All mutated/crossed children construct valid agents
    ag = create_agent(breed, bot_id="child", genome=ml)
    assert ag.timing_genes.min_hold_candles <= ag.timing_genes.max_hold_candles
    assert all(0 <= fi < F_MKT for fi in ag.used_feature_indices())


def test_gp_tree_anti_bloat_depth_node_caps_and_pdiv_safety() -> None:
    assert anti_bloat_penalty is compute_bloat_penalty is complexity_penalty
    p_small = anti_bloat_penalty(depth=2, num_nodes=5)
    p_large = anti_bloat_penalty(depth=10, num_nodes=90)
    assert p_large > p_small >= 0.0

    cfg = BreedsConfig(gp_max_depth=6, gp_max_nodes=63)
    g1 = random_genome(BreedType.GP_TREE, seed=1, config=cfg)
    g2 = random_genome(BreedType.GP_TREE, seed=2, config=cfg)
    cur = g1
    for step in range(50):
        cur = mutate_large(cur, seed=100 + step, config=cfg)
        if step % 5 == 0:
            cur = crossover(cur, g2, seed=200 + step, config=cfg)
        ag = GeneticProgrammingTree.from_genome("gp_test", cur, config=cfg)
        assert ag.tree_depth <= cfg.gp_max_depth
        assert ag.tree_nodes <= cfg.gp_max_nodes
        assert ag.bloat_penalty() >= 0.0
        d1, n1 = tree_stats(ag._signal_tree)
        d2, n2 = tree_stats(ag._risk_tree)
        assert max(d1, d2) <= cfg.gp_max_depth
        assert (n1 + n2) <= cfg.gp_max_nodes

    # Explicit division-by-zero tree stays finite
    div_zero_genome = {
        "breed": BreedType.GP_TREE.value,
        "required_window": 32,
        "num_features": F_MKT,
        "timing": {"cooldown_candles": 0, "min_hold_candles": 1, "max_hold_candles": 10},
        "signal_tree": {
            "op": "pdiv",
            "children": [{"op": "const", "value": 5.0}, {"op": "const", "value": 0.0}],
        },
        "risk_tree": {
            "op": "pdiv",
            "children": [{"op": "feat", "feat_idx": 0, "lag": 0}, {"op": "const", "value": 1e-12}],
        },
        "threshold": 0.1,
    }
    gp_div = GeneticProgrammingTree.from_genome("gp_div", div_zero_genome)
    win = np.zeros((32, F_MKT), dtype=np.float32)
    dec = gp_div.decide(win, np.zeros(6, dtype=np.float32), DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"])
    assert math.isfinite(dec.size_pct) and math.isfinite(dec.sl_atr_mult)


def test_neural_neat_structural_mutations_weights_export_and_pop144() -> None:
    cfg = BreedsConfig(neural_max_hidden=64)
    g = random_genome(BreedType.NEURAL_NEAT, seed=17, config=cfg)
    assert "weights" in g
    for s in range(30):
        g = mutate_large(g, seed=s + 1, config=cfg)
        ag = NeuralNEAT.from_genome("neat_m", g, config=cfg)
        hidden = [n for n in ag._nodes if int(n["tier"]) in NEAT_HIDDEN_TIERS]
        assert len(hidden) <= cfg.neural_max_hidden
        tiers = {int(n["id"]): int(n["tier"]) for n in ag._nodes}
        assert all(tiers[int(c["src"])] < tiers[int(c["dst"])] for c in ag._connections)
        assert "weights" in ag.export_genome()

    # Batch B=144 forward pass fits cleanly on CPU / MPS
    agents = [create_agent(BreedType.NEURAL_NEAT, f"n_{i}", seed=i, config=cfg) for i in range(144)]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ev = create_evaluator(BreedType.NEURAL_NEAT, device=dev, config=cfg)
    win_t = torch.randn((32, F_MKT), dtype=torch.float32, device=dev)
    states_t = torch.zeros((144, 6), dtype=torch.float32, device=dev)
    out = ev.evaluate_batch(agents, win_t, states_t, DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"])
    assert out.direction.shape == (144,)
    assert torch.all(torch.isfinite(out.size_pct))


def test_moe_rule_specialist_and_hybrid_specifics() -> None:
    # MixtureOfExperts regime gating weights sum to 1.0 and react to regime shifts
    moe = create_agent(BreedType.MIXTURE_OF_EXPERTS, "moe_1", seed=8)
    assert isinstance(moe, MixtureOfExperts)
    assert "weights" in moe.export_genome()
    win_calm = np.zeros((32, F_MKT), dtype=np.float32)
    win_crash = np.zeros((32, F_MKT), dtype=np.float32)
    win_crash[:, get_feature_index("atr_pct")] = 0.08
    win_crash[:, get_feature_index("adx_14")] = 0.9
    win_crash[:, get_feature_index("vol_z_30")] = 4.0
    st = np.zeros(6, dtype=np.float32)
    g_calm = moe.compute_gate_weights(win_calm, st)
    g_crash = moe.compute_gate_weights(win_crash, st)
    assert np.isclose(float(np.sum(g_calm)), 1.0, atol=1e-5)
    assert np.isclose(float(np.sum(g_crash)), 1.0, atol=1e-5)
    assert not np.allclose(g_calm, g_crash)

    # RuleBasedSpecialist covers all 3 archetypes
    seen_archetypes = set()
    for s in range(15):
        ag = create_agent(BreedType.RULE_SPECIALIST, f"r_{s}", seed=s)
        assert isinstance(ag, RuleBasedSpecialist)
        seen_archetypes.add(ag.archetype)
    assert seen_archetypes == set(RULE_ARCHETYPES)

    # HybridEnsemble exports weights cleanly
    hyb = create_agent(BreedType.HYBRID_ENSEMBLE, "hyb_1", seed=12)
    assert "weights" in hyb.export_genome()


@pytest.mark.parametrize(
    "breed",
    [
        BreedType.LINEAR_LOGISTIC,
        BreedType.NEURAL_NEAT,
        BreedType.MIXTURE_OF_EXPERTS,
        BreedType.HYBRID_ENSEMBLE,
    ],
)
def test_mutate_small_and_large_modify_weights_for_all_weight_bearing_breeds(
    breed: BreedType,
) -> None:
    parent = random_genome(breed, seed=7)
    small_child = mutate_small(parent, seed=8)
    large_child = mutate_large(parent, seed=9)
    assert small_child["weights"] != parent["weights"]
    assert large_child["weights"] != parent["weights"]


def test_moe_crossover_mismatched_num_experts_produces_valid_agent() -> None:
    ga = random_genome(BreedType.MIXTURE_OF_EXPERTS, seed=1, config=BreedsConfig(moe_num_experts=2))
    gb = random_genome(BreedType.MIXTURE_OF_EXPERTS, seed=2, config=BreedsConfig(moe_num_experts=4))
    child = crossover(ga, gb, seed=3)
    ag = create_agent(BreedType.MIXTURE_OF_EXPERTS, "moe_mismatch", genome=child)
    assert isinstance(ag, MixtureOfExperts)
    assert ag.num_experts in (2, 4)
    win = np.zeros((32, F_MKT), dtype=np.float32)
    st = np.zeros(6, dtype=np.float32)
    dec = ag.decide(win, st, DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"])
    assert math.isfinite(dec.size_pct)


def test_neural_neat_large_input_parity_cpu_and_mps_pop144() -> None:
    rng = np.random.default_rng(123)
    agents: list[NeuralNEAT] = []
    for i in range(144):
        gn = random_genome(BreedType.NEURAL_NEAT, seed=i)
        for s in range(3):
            gn = mutate_large(gn, seed=1000 * i + s)
        ag = create_agent(BreedType.NEURAL_NEAT, f"neat_large_{i}", genome=gn)
        assert isinstance(ag, NeuralNEAT)
        agents.append(ag)

    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for scale in (500.0, 1e4):
        win_np = rng.uniform(-scale, scale, size=(32, F_MKT)).astype(np.float32)
        states_np = rng.uniform(-1.0, 1.0, size=(144, 6)).astype(np.float32)
        states_np[:, 0] = 0.0
        states_np[:, 3] = 0.0
        scalar_decs = [ag.decide(win_np, states_np[i], constraints) for i, ag in enumerate(agents)]

        for dev in devices:
            ev = create_evaluator(BreedType.NEURAL_NEAT, device=dev)
            batch = ev.evaluate_batch(
                agents,
                torch.from_numpy(win_np).to(dev),
                torch.from_numpy(states_np).to(dev),
                constraints,
            )
            for i, dec in enumerate(scalar_decs):
                assert int(batch.direction[i].item()) == int(dec.direction)
                assert math.isclose(
                    float(batch.size_pct[i].item()), dec.size_pct, rel_tol=0.0, abs_tol=1e-5
                )
                assert math.isclose(
                    float(batch.limit_offset_atr[i].item()),
                    dec.limit_offset_atr,
                    rel_tol=0.0,
                    abs_tol=1e-5,
                )
                assert math.isclose(
                    float(batch.sl_atr_mult[i].item()), dec.sl_atr_mult, rel_tol=0.0, abs_tol=1e-5
                )
                assert math.isclose(
                    float(batch.tp_atr_mult[i].item()), dec.tp_atr_mult, rel_tol=0.0, abs_tol=1e-5
                )


def test_neural_neat_20x_mutated_multiseed_parity_cpu_and_mps_pop144() -> None:
    cfg = BreedsConfig()
    agents: list[NeuralNEAT] = []
    for i in range(144):
        gn = random_genome(BreedType.NEURAL_NEAT, seed=100 + i, config=cfg)
        for m in range(20):
            gn = mutate_large(gn, seed=1000 + i * 30 + m, config=cfg)
        ag = create_agent(BreedType.NEURAL_NEAT, f"neat_20x_{i}", genome=gn, config=cfg)
        assert isinstance(ag, NeuralNEAT)
        agents.append(ag)

    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    evaluators = {
        dev: create_evaluator(BreedType.NEURAL_NEAT, device=dev, config=cfg) for dev in devices
    }

    for input_seed in range(7000, 7030):
        rng = np.random.default_rng(input_seed)
        for scale in (15.0, 500.0, 1e4):
            win_np = rng.uniform(-scale, scale, size=(32, F_MKT)).astype(np.float32)
            states_np = rng.uniform(-1.0, 1.0, size=(144, 6)).astype(np.float32)
            states_np[:, 0] = 0.0
            states_np[:, 3] = 0.0
            scalar_decs = [
                ag.decide(win_np, states_np[i], constraints) for i, ag in enumerate(agents)
            ]

            for dev, ev in evaluators.items():
                batch = ev.evaluate_batch(
                    agents,
                    torch.from_numpy(win_np).to(dev),
                    torch.from_numpy(states_np).to(dev),
                    constraints,
                )
                for i, dec in enumerate(scalar_decs):
                    assert int(batch.direction[i].item()) == int(dec.direction)
                    exp_ot = 1 if dec.order_type == OrderType.LIMIT else 0
                    assert int(batch.order_type[i].item()) == exp_ot
                    assert bool(batch.post_only[i].item()) == bool(dec.post_only)
                    assert math.isclose(
                        float(batch.size_pct[i].item()), dec.size_pct, rel_tol=0.0, abs_tol=1e-5
                    )
                    assert math.isclose(
                        float(batch.limit_offset_atr[i].item()),
                        dec.limit_offset_atr,
                        rel_tol=0.0,
                        abs_tol=1e-5,
                    )
                    assert math.isclose(
                        float(batch.sl_atr_mult[i].item()),
                        dec.sl_atr_mult,
                        rel_tol=0.0,
                        abs_tol=1e-5,
                    )
                    assert math.isclose(
                        float(batch.tp_atr_mult[i].item()),
                        dec.tp_atr_mult,
                        rel_tol=0.0,
                        abs_tol=1e-5,
                    )


def test_gp_tree_20x_mutated_multiseed_parity_cpu_and_mps_pop144() -> None:
    cfg = BreedsConfig()
    agents: list[GeneticProgrammingTree] = []
    for i in range(144):
        ga = random_genome(BreedType.GP_TREE, seed=100 + i, config=cfg)
        gb = random_genome(BreedType.GP_TREE, seed=500 + i, config=cfg)
        for m in range(20):
            ga = mutate_large(ga, seed=1000 + i * 50 + m, config=cfg)
            if m % 4 == 3:
                gb = mutate_large(gb, seed=2000 + i * 50 + m, config=cfg)
                ga = crossover(ga, gb, seed=3000 + i * 50 + m, config=cfg)
        ag = create_agent(BreedType.GP_TREE, f"gp_tree_20x_{i}", genome=ga, config=cfg)
        assert isinstance(ag, GeneticProgrammingTree)
        agents.append(ag)

    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    evaluators = {
        dev: create_evaluator(BreedType.GP_TREE, device=dev, config=cfg) for dev in devices
    }
    funding_idx = get_feature_index("funding_rate_bps")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for input_seed in range(7100, 7112):
            rng = np.random.default_rng(input_seed)
            win_15 = rng.uniform(-15.0, 15.0, size=(cfg.default_window, F_MKT)).astype(np.float32)
            win_500 = rng.uniform(-500.0, 500.0, size=(cfg.default_window, F_MKT)).astype(
                np.float32
            )
            win_1e4 = rng.uniform(-1e4, 1e4, size=(cfg.default_window, F_MKT)).astype(np.float32)
            win_funding = win_15.copy()
            win_funding[:, funding_idx] = rng.uniform(
                -500.0, 500.0, size=(cfg.default_window,)
            ).astype(np.float32)

            states_np = rng.uniform(-1.0, 1.0, size=(144, F_STATE)).astype(np.float32)
            states_np[:, 0] = 0.0
            states_np[:, 3] = 0.0
            states_np[:24, 0] = 1.0
            states_np[24:48, 0] = -1.0

            for case_name, win_np in (
                ("scale_15", win_15),
                ("scale_500", win_500),
                ("scale_1e4", win_1e4),
                ("funding_bps", win_funding),
            ):
                scalar_decs = [
                    ag.decide(win_np, states_np[i], constraints) for i, ag in enumerate(agents)
                ]
                for dev, ev in evaluators.items():
                    batch = ev.evaluate_batch(
                        agents,
                        torch.from_numpy(win_np).to(dev),
                        torch.from_numpy(states_np).to(dev),
                        constraints,
                    )
                    for i, dec in enumerate(scalar_decs):
                        assert int(batch.direction[i].item()) == int(dec.direction), (
                            f"gp_tree {case_name} seed={input_seed} dev={dev} idx={i} dir mismatch"
                        )
                        exp_ot = 1 if dec.order_type == OrderType.LIMIT else 0
                        assert int(batch.order_type[i].item()) == exp_ot
                        assert bool(batch.post_only[i].item()) == bool(dec.post_only)
                        assert math.isclose(
                            float(batch.size_pct[i].item()), dec.size_pct, rel_tol=0.0, abs_tol=1e-5
                        )
                        assert math.isclose(
                            float(batch.limit_offset_atr[i].item()),
                            dec.limit_offset_atr,
                            rel_tol=0.0,
                            abs_tol=1e-5,
                        )
                        assert math.isclose(
                            float(batch.sl_atr_mult[i].item()),
                            dec.sl_atr_mult,
                            rel_tol=0.0,
                            abs_tol=1e-5,
                        )
                        assert math.isclose(
                            float(batch.tp_atr_mult[i].item()),
                            dec.tp_atr_mult,
                            rel_tol=0.0,
                            abs_tol=1e-5,
                        )

    assert len(caught) == 0, [str(w.message) for w in caught]
