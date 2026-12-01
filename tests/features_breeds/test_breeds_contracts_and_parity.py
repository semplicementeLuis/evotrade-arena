"""Contract, determinism, 2D/3D batched parity, and MPS parity tests across all 6 breeds."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
import torch

from evotrade.breeds import (
    AGENT_CLASSES,
    EVALUATOR_CLASSES,
    BreedRegistry,
    MixtureOfExperts,
    aggregate_indicator_usage,
    create_agent,
    create_evaluator,
    get_evaluator,
    mutate_large,
    random_agent,
    random_genome,
)
from evotrade.core.interfaces import BaseAgent, BatchedBreedEvaluator
from evotrade.core.types import DEFAULT_PAIR_CONSTRAINTS, BreedType, Candle1m, OrderType
from evotrade.features import F_MKT, FEATURE_NAMES, FeaturePipeline, get_feature_index


def _build_window(
    n: int = 96, seed: int = 12, flat: bool = False
) -> tuple[np.ndarray, torch.Tensor]:
    rng = np.random.default_rng(seed)
    pipe = FeaturePipeline(capacity=256, device="cpu")
    px = 30_000.0
    for i in range(n):
        if flat:
            c = Candle1m(
                ts_ms=1_704_067_200_000 + i * 60_000,
                open=100.0,
                high=100.0,
                low=100.0,
                close=100.0,
                volume=0.0,
                spread_bps=0.0,
            )
        else:
            ret = float(rng.normal(0.0, 0.0025))
            o = px
            cl = max(10.0, o * (1.0 + ret))
            hi = max(o, cl) * (1.0 + abs(float(rng.normal(0.0, 0.001))))
            lo = min(o, cl) * max(0.5, 1.0 - abs(float(rng.normal(0.0, 0.001))))
            c = Candle1m(
                ts_ms=1_704_067_200_000 + i * 60_000,
                open=o,
                high=hi,
                low=lo,
                close=cl,
                volume=max(0.1, float(rng.lognormal(2.0, 0.5))),
            )
            px = cl
        pipe.push_candle(c, symbol="BTC/USDT")
    return pipe.get_causal_numpy(n - 1, 32), pipe.get_causal_tensor(n - 1, 32)


@pytest.mark.parametrize("breed", list(BreedType))
def test_protocol_determinism_json_roundtrip_and_usage(breed: BreedType) -> None:
    assert breed in AGENT_CLASSES and breed in EVALUATOR_CLASSES
    reg = BreedRegistry()
    assert breed in reg.all_breeds()

    a1 = random_agent(breed, bot_id="b1", seed=42)
    a2 = create_agent(breed, bot_id="b1", seed=42)
    ev1 = create_evaluator(breed, device="cpu")
    ev2 = get_evaluator(breed, device="cpu")
    assert isinstance(a1, BaseAgent)
    assert isinstance(ev1, BatchedBreedEvaluator)
    assert ev1.breed == ev2.breed == breed

    win_np, _ = _build_window()
    state = np.zeros(6, dtype=np.float32)
    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]

    d1 = a1.decide(win_np, state, constraints)
    d2 = a2.decide(win_np, state, constraints)
    assert d1 == d2

    genome_json = json.loads(json.dumps(a1.export_genome()))
    reloaded = type(a1).from_genome(bot_id="b1_re", genome=genome_json, seed=42)
    assert reloaded.decide(win_np, state, constraints) == d1
    assert reloaded.genome_hash == a1.genome_hash

    used = a1.used_feature_indices()
    assert len(used) >= 1
    assert all(0 <= idx < F_MKT for idx in used)
    agg = aggregate_indicator_usage([a1, a2], FEATURE_NAMES)
    assert len(agg) >= 1 and sum(agg.values()) >= 2


@pytest.mark.parametrize("breed", list(BreedType))
def test_single_vs_batched_parity_2d_and_3d_windows_and_empty_batch(breed: BreedType) -> None:
    win_np, win_t_2d = _build_window()
    constraints = DEFAULT_PAIR_CONSTRAINTS["ETH/USDT"]

    # Empty batch (B=0)
    ev = create_evaluator(breed, device="cpu")
    empty_out = ev.evaluate_batch(
        [],
        win_t_2d,
        torch.zeros((0, 6), dtype=torch.float32),
        constraints,
    )
    assert empty_out.direction.shape == (0,)

    # Batch B=12 covering flat, active long/short, cooldown, min_hold, max_hold, and random states
    agents = [create_agent(breed, bot_id=f"ag_{i}", seed=500 + i) for i in range(12)]
    rng = np.random.default_rng(77)
    states_np = rng.uniform(-0.2, 0.2, size=(12, 6)).astype(np.float32)
    states_np[0] = np.array([1.0, 0.03, 0.05, 0.0, 1.5, 2.5], dtype=np.float32)
    states_np[1] = np.array([-1.0, -0.02, 1.0, 0.0, 0.5, 3.0], dtype=np.float32)
    states_np[2] = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float32)
    states_t = torch.from_numpy(states_np)

    single_decs = [ag.decide(win_np, states_np[i], constraints) for i, ag in enumerate(agents)]

    # Test BOTH 2D (W, F_MKT) shared slice AND 3D (B, W, F_MKT) batched windows
    win_t_3d = win_t_2d.unsqueeze(0).expand(12, -1, -1).contiguous()
    for win_arg in (win_t_2d, win_t_3d):
        batch = ev.evaluate_batch(agents, win_arg, states_t, constraints)
        for i, dec in enumerate(single_decs):
            assert int(batch.direction[i].item()) == int(dec.direction)
            exp_ot = 1 if dec.order_type == OrderType.LIMIT else 0
            assert int(batch.order_type[i].item()) == exp_ot
            assert bool(batch.post_only[i].item()) == bool(dec.post_only)
            assert math.isclose(
                float(batch.size_pct[i].item()), dec.size_pct, rel_tol=1e-4, abs_tol=1e-5
            )
            assert math.isclose(
                float(batch.limit_offset_atr[i].item()),
                dec.limit_offset_atr,
                rel_tol=1e-4,
                abs_tol=1e-5,
            )
            assert math.isclose(
                float(batch.sl_atr_mult[i].item()), dec.sl_atr_mult, rel_tol=1e-4, abs_tol=1e-5
            )
            assert math.isclose(
                float(batch.tp_atr_mult[i].item()), dec.tp_atr_mult, rel_tol=1e-4, abs_tol=1e-5
            )

    # Zero-range / zero-volume window safety
    flat_np, flat_t = _build_window(flat=True)
    for ag in agents[:3]:
        df = ag.decide(flat_np, states_np[0], constraints)
        assert (
            math.isfinite(df.size_pct)
            and math.isfinite(df.sl_atr_mult)
            and math.isfinite(df.tp_atr_mult)
        )
    bf = ev.evaluate_batch(agents[:3], flat_t, states_t[:3], constraints)
    assert torch.all(torch.isfinite(bf.size_pct))


@pytest.mark.parametrize("breed", list(BreedType))
def test_all_6_breeds_mps_parity_when_available(breed: BreedType) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    _, win_t = _build_window()
    constraints = DEFAULT_PAIR_CONSTRAINTS["SOL/USDT"]
    agents = [create_agent(breed, bot_id=f"mps_{i}", seed=700 + i) for i in range(6)]
    states_t = torch.zeros((6, 6), dtype=torch.float32)

    ev_cpu = create_evaluator(breed, device="cpu")
    ev_mps = create_evaluator(breed, device="mps")

    out_cpu = ev_cpu.evaluate_batch(agents, win_t, states_t, constraints)
    out_mps = ev_mps.evaluate_batch(agents, win_t.to("mps"), states_t.to("mps"), constraints)

    assert torch.equal(out_cpu.direction, out_mps.direction.cpu())
    assert torch.equal(out_cpu.order_type, out_mps.order_type.cpu())
    assert torch.equal(out_cpu.post_only, out_mps.post_only.cpu())
    torch.testing.assert_close(out_cpu.size_pct, out_mps.size_pct.cpu(), rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(out_cpu.sl_atr_mult, out_mps.sl_atr_mult.cpu(), rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(out_cpu.tp_atr_mult, out_mps.tp_atr_mult.cpu(), rtol=1e-3, atol=1e-4)


def test_gp_tree_non_finite_inf_and_nan_scalar_vs_batch_parity() -> None:
    from evotrade.breeds import GeneticProgrammingTree, random_genome

    g = random_genome(BreedType.GP_TREE, seed=7)
    g["signal_tree"] = {
        "op": "add",
        "children": [
            {"op": "feat", "feat_idx": 0, "lag": 0},
            {"op": "const", "value": 0.25},
        ],
    }
    g["risk_tree"] = {"op": "state", "state_idx": 3}
    ag = GeneticProgrammingTree.from_genome("gp_nonfinite", g)
    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])

    for bad_val in (float("inf"), float("-inf"), float("nan")):
        win_np = np.zeros((32, F_MKT), dtype=np.float32)
        win_np[-1, 0] = np.float32(bad_val)
        state_np = np.zeros((6,), dtype=np.float32)
        state_np[3] = np.float32(bad_val)

        dec = ag.decide(win_np, state_np, constraints)
        assert math.isfinite(dec.size_pct)
        assert math.isfinite(dec.sl_atr_mult)
        assert math.isfinite(dec.tp_atr_mult)

        for dev in devices:
            ev = create_evaluator(BreedType.GP_TREE, device=dev)
            bd = ev.evaluate_batch(
                [ag],
                torch.from_numpy(win_np).to(dev),
                torch.from_numpy(state_np).unsqueeze(0).to(dev),
                constraints,
            )
            assert int(bd.direction[0].item()) == int(dec.direction)
            assert math.isclose(
                float(bd.size_pct[0].item()), dec.size_pct, rel_tol=0.0, abs_tol=1e-5
            )
            assert math.isclose(
                float(bd.sl_atr_mult[0].item()), dec.sl_atr_mult, rel_tol=0.0, abs_tol=1e-5
            )
            assert math.isclose(
                float(bd.tp_atr_mult[0].item()), dec.tp_atr_mult, rel_tol=0.0, abs_tol=1e-5
            )


@pytest.mark.parametrize(
    "breed",
    [
        BreedType.LINEAR_LOGISTIC,
        BreedType.MIXTURE_OF_EXPERTS,
        BreedType.HYBRID_ENSEMBLE,
    ],
)
def test_dense_matmul_breeds_b144_mps_parity_realistic_and_500(breed: BreedType) -> None:
    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    funding_idx = get_feature_index("funding_rate_bps")

    unmutated_agents = [create_agent(breed, bot_id=f"dm_u_{i}", seed=100 + i) for i in range(144)]
    mutated_agents: list[BaseAgent] = []
    for i in range(144):
        gn = random_genome(breed, seed=100 + i)
        for m in range(5):
            gn = mutate_large(gn, seed=5000 + i * 10 + m)
        mutated_agents.append(create_agent(breed, bot_id=f"dm_m_{i}", genome=gn))

    rng = np.random.default_rng(7001)
    # Case A: Realistic FeaturePipeline scale (non-funding in [-20, 20], funding in [-500, 500])
    win_real = rng.uniform(-20.0, 20.0, size=(144, 32, F_MKT)).astype(np.float32)
    win_real[:, :, funding_idx] = rng.uniform(-500.0, 500.0, size=(144, 32)).astype(np.float32)

    # Case B: Synthetic [-500, 500] across all 46 columns
    win_500 = rng.uniform(-500.0, 500.0, size=(144, 32, F_MKT)).astype(np.float32)

    states_np = rng.uniform(-1.0, 1.0, size=(144, 6)).astype(np.float32)
    states_np[:, 0] = 0.0
    states_np[:, 3] = 0.0

    for label, agents in (("unmutated", unmutated_agents), ("mutated", mutated_agents)):
        for case_name, win_np in (("realistic", win_real), ("synthetic_500", win_500)):
            scalar_decs = [
                ag.decide(win_np[i], states_np[i], constraints) for i, ag in enumerate(agents)
            ]
            for dev in devices:
                ev = create_evaluator(breed, device=dev)
                batch = ev.evaluate_batch(
                    agents,
                    torch.from_numpy(win_np).to(dev),
                    torch.from_numpy(states_np).to(dev),
                    constraints,
                )
                for i, dec in enumerate(scalar_decs):
                    assert int(batch.direction[i].item()) == int(dec.direction), (
                        f"{breed.value} {label} {case_name} {dev} idx={i} dir mismatch"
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


@pytest.mark.parametrize("breed", list(BreedType))
def test_all_6_breeds_nan_inf_extreme_zero_runtime_warnings_and_parity(breed: BreedType) -> None:
    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    agents = [create_agent(breed, bot_id=f"nf_{i}", seed=200 + i) for i in range(12)]
    evaluators = {dev: create_evaluator(breed, device=dev) for dev in devices}

    rng = np.random.default_rng(909)
    sparse_win = rng.normal(0.0, 1.0, size=(32, F_MKT)).astype(np.float32)
    sparse_vals = np.array([np.inf, -np.inf, np.nan, 1e38, -1e38], dtype=np.float32)
    for k, val in enumerate(sparse_vals):
        sparse_win[(k * 5) % 32, (k * 7) % F_MKT] = val
    sparse_states = rng.uniform(-0.5, 0.5, size=(12, 6)).astype(np.float32)
    sparse_states[:, 0] = 0.0
    sparse_states[:, 3] = 0.0
    for i in range(12):
        sparse_states[i, i % 6] = sparse_vals[i % len(sparse_vals)]
        if i % 6 in (0, 3):
            sparse_states[i, 0] = 0.0
            sparse_states[i, 3] = 0.0

    scenarios: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "all_nan",
            np.full((32, F_MKT), np.nan, dtype=np.float32),
            np.full((12, 6), np.nan, dtype=np.float32),
        ),
        (
            "all_pos_inf",
            np.full((32, F_MKT), np.inf, dtype=np.float32),
            np.full((12, 6), np.inf, dtype=np.float32),
        ),
        (
            "all_neg_inf",
            np.full((32, F_MKT), -np.inf, dtype=np.float32),
            np.full((12, 6), -np.inf, dtype=np.float32),
        ),
        ("sparse_extreme", sparse_win, sparse_states),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for name, win_np, states_np in scenarios:
            scalar_decs = [
                ag.decide(win_np, states_np[i], constraints) for i, ag in enumerate(agents)
            ]
            for dec in scalar_decs:
                assert math.isfinite(dec.size_pct)
                assert math.isfinite(dec.limit_offset_atr)
                assert math.isfinite(dec.sl_atr_mult)
                assert math.isfinite(dec.tp_atr_mult)

            if breed == BreedType.MIXTURE_OF_EXPERTS:
                for i, ag in enumerate(agents):
                    assert isinstance(ag, MixtureOfExperts)
                    gate_w = ag.compute_gate_weights(win_np, states_np[i])
                    assert np.all(np.isfinite(gate_w))
                    assert np.isclose(float(np.sum(gate_w)), 1.0, atol=1e-5)

            for dev, ev in evaluators.items():
                batch = ev.evaluate_batch(
                    agents,
                    torch.from_numpy(win_np).to(dev),
                    torch.from_numpy(states_np).to(dev),
                    constraints,
                )
                assert torch.all(torch.isfinite(batch.size_pct))
                assert torch.all(torch.isfinite(batch.limit_offset_atr))
                assert torch.all(torch.isfinite(batch.sl_atr_mult))
                assert torch.all(torch.isfinite(batch.tp_atr_mult))
                for i, dec in enumerate(scalar_decs):
                    assert int(batch.direction[i].item()) == int(dec.direction), (
                        f"{breed.value} {name} {dev} idx={i} dir mismatch"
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
