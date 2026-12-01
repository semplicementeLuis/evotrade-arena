"""Pure functional deterministic genetic operators across all 6 bot breeds."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from evotrade.breeds.base import compute_canonical_genome_hash
from evotrade.breeds.gp_tree import (
    BINARY_OPS,
    TERNARY_OPS,
    UNARY_OPS,
    default_gp_genome,
    enforce_tree_bounds,
    random_gp_tree,
    random_leaf,
)
from evotrade.breeds.hybrid_ensemble import default_hybrid_genome
from evotrade.breeds.linear_logistic import default_linear_genome
from evotrade.breeds.mixture_of_experts import default_moe_genome
from evotrade.breeds.neural_neat import (
    NEAT_ACTIVATIONS,
    NEAT_HIDDEN_TIERS,
    NeuralNEAT,
    default_neat_genome,
)
from evotrade.breeds.rule_specialist import CLAUSE_OPS, RULE_ARCHETYPES, default_rule_genome
from evotrade.core.config import BreedsConfig
from evotrade.core.rng import make_numpy_rng
from evotrade.core.types import BreedType
from evotrade.features.schema import F_MKT, F_STATE


def genome_hash(genome: dict[str, Any]) -> str:
    """Return canonical deterministic BLAKE2b digest of a genome dictionary."""
    return compute_canonical_genome_hash(genome)


def _coerce_breed(breed: BreedType | str | None, genome: dict[str, Any] | None = None) -> BreedType:
    if breed is not None:
        return breed if isinstance(breed, BreedType) else BreedType(str(breed))
    if genome is not None and "breed" in genome:
        return BreedType(str(genome["breed"]))
    raise ValueError("BreedType must be provided explicitly or present in genome['breed']")


def _clamp_round(val: float, lo: float = -10.0, hi: float = 10.0) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(max(lo, min(hi, float(val))), 6)


def _perturb_nested(obj: Any, rng: np.random.Generator, sigma: float, prob: float = 1.0) -> Any:
    if isinstance(obj, dict):
        return {k: _perturb_nested(v, rng, sigma, prob) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_perturb_nested(x, rng, sigma, prob) for x in obj]
    if isinstance(obj, float | int) and not isinstance(obj, bool):
        if float(rng.random()) <= prob:
            return _clamp_round(float(obj) + float(rng.normal(0.0, sigma)))
        return round(float(obj), 6)
    return copy.deepcopy(obj)


def _crossover_nested(a: Any, b: Any, rng: np.random.Generator, blend: bool = True) -> Any:
    if isinstance(a, dict) and isinstance(b, dict) and set(a.keys()) == set(b.keys()):
        return {k: _crossover_nested(a[k], b[k], rng, blend) for k in a}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [_crossover_nested(x, y, rng, blend) for x, y in zip(a, b, strict=True)]
    if isinstance(a, float | int) and isinstance(b, float | int) and not isinstance(a, bool):
        if blend:
            alpha = float(rng.uniform(0.0, 1.0))
            return _clamp_round(alpha * float(a) + (1.0 - alpha) * float(b))
        return round(float(a if rng.random() < 0.5 else b), 6)
    return copy.deepcopy(a if rng.random() < 0.5 else b)


def _mutate_timing(
    timing: dict[str, Any],
    rng: np.random.Generator,
    exploratory: bool,
) -> dict[str, int]:
    cooldown = max(0, int(timing.get("cooldown_candles", 0)))
    min_hold = max(1, int(timing.get("min_hold_candles", 1)))
    max_hold = max(min_hold, int(timing.get("max_hold_candles", 60)))
    step_scale = 5 if exploratory else 2
    if float(rng.random()) < (0.45 if exploratory else 0.25):
        cooldown = max(0, min(30, cooldown + int(rng.integers(-step_scale, step_scale + 1))))
    if float(rng.random()) < (0.45 if exploratory else 0.25):
        min_hold = max(1, min(60, min_hold + int(rng.integers(-step_scale, step_scale + 1))))
    if float(rng.random()) < (0.45 if exploratory else 0.25):
        max_hold = max(
            min_hold, min(240, max_hold + int(rng.integers(-step_scale * 2, step_scale * 2 + 1)))
        )
    max_hold = max(min_hold, min(240, max_hold))
    return {
        "cooldown_candles": cooldown,
        "min_hold_candles": min_hold,
        "max_hold_candles": max_hold,
    }


def _crossover_timing(
    ta: dict[str, Any], tb: dict[str, Any], rng: np.random.Generator
) -> dict[str, int]:
    cooldown = int(
        ta.get("cooldown_candles", 0) if rng.random() < 0.5 else tb.get("cooldown_candles", 0)
    )
    min_hold = int(
        ta.get("min_hold_candles", 1) if rng.random() < 0.5 else tb.get("min_hold_candles", 1)
    )
    max_hold = int(
        ta.get("max_hold_candles", 60) if rng.random() < 0.5 else tb.get("max_hold_candles", 60)
    )
    cooldown = max(0, min(30, cooldown))
    min_hold = max(1, min(60, min_hold))
    max_hold = max(min_hold, min(240, max_hold))
    return {
        "cooldown_candles": cooldown,
        "min_hold_candles": min_hold,
        "max_hold_candles": max_hold,
    }


def _mutate_taps(
    taps: list[dict[str, Any]],
    rng: np.random.Generator,
    num_features: int,
    required_window: int,
    rate: float,
) -> list[dict[str, int]]:
    out: list[dict[str, int]] = []
    for tp in taps:
        fi = int(tp["feat_idx"]) % num_features
        lg = max(0, min(required_window - 1, int(tp["lag"])))
        if float(rng.random()) < rate:
            if float(rng.random()) < 0.65:
                fi = int(rng.integers(0, num_features))
            else:
                lg = int(rng.integers(0, required_window))
        out.append({"feat_idx": fi, "lag": lg})
    return out


def _collect_subtrees(
    node: dict[str, Any],
) -> list[tuple[dict[str, Any] | None, int, dict[str, Any]]]:
    items: list[tuple[dict[str, Any] | None, int, dict[str, Any]]] = [(None, -1, node)]

    def _walk(cur: dict[str, Any]) -> None:
        for ci, ch in enumerate(cur.get("children", [])):
            items.append((cur, ci, ch))
            _walk(ch)

    _walk(node)
    return items


def _mutate_gp_tree(
    tree: dict[str, Any],
    rng: np.random.Generator,
    max_depth: int,
    max_nodes: int,
    num_features: int,
    required_window: int,
    exploratory: bool,
    sigma: float,
) -> dict[str, Any]:
    root = copy.deepcopy(tree)
    nodes = _collect_subtrees(root)
    if exploratory:
        # Subtree replacement or hoist or point mutation
        action = float(rng.random())
        if action < 0.55 or len(nodes) == 1:
            parent, idx, _ = nodes[int(rng.integers(0, len(nodes)))]
            new_sub = random_gp_tree(
                rng,
                max_depth=max(2, min(max_depth, 3)),
                num_features=num_features,
                required_window=required_window,
                grow=True,
            )
            if parent is None:
                root = new_sub
            else:
                parent["children"][idx] = new_sub
        elif action < 0.80:
            # Hoist a non-root subtree to control bloat
            _, _, chosen = nodes[int(rng.integers(1, len(nodes)))]
            root = copy.deepcopy(chosen)
        else:
            # Shrink an internal node into a leaf
            internals = [it for it in nodes if it[2].get("children")]
            if internals:
                parent, idx, _ = internals[int(rng.integers(0, len(internals)))]
                leaf = random_leaf(rng, num_features=num_features, required_window=required_window)
                if parent is None:
                    root = leaf
                else:
                    parent["children"][idx] = leaf
    else:
        # Point mutation on 1..2 random nodes
        for _ in range(int(rng.integers(1, 3))):
            nodes = _collect_subtrees(root)
            _, _, target = nodes[int(rng.integers(0, len(nodes)))]
            op = str(target.get("op", "const"))
            if op == "feat":
                if float(rng.random()) < 0.6:
                    target["feat_idx"] = int(rng.integers(0, num_features))
                else:
                    target["lag"] = int(rng.integers(0, required_window))
            elif op == "state":
                target["state_idx"] = int(rng.integers(0, F_STATE))
            elif op == "const":
                target["value"] = _clamp_round(
                    float(target.get("value", 0.0)) + float(rng.normal(0.0, sigma * 4.0)),
                    -10.0,
                    10.0,
                )
            elif op in UNARY_OPS:
                target["op"] = str(rng.choice(UNARY_OPS))
            elif op in BINARY_OPS:
                target["op"] = str(rng.choice(BINARY_OPS))
            elif op in TERNARY_OPS:
                target["op"] = "if_pos"

    return enforce_tree_bounds(root, max_depth, max_nodes, num_features, required_window, rng)


def _crossover_gp_tree(
    tree_a: dict[str, Any],
    tree_b: dict[str, Any],
    rng: np.random.Generator,
    max_depth: int,
    max_nodes: int,
    num_features: int,
    required_window: int,
) -> dict[str, Any]:
    child = copy.deepcopy(tree_a)
    nodes_a = _collect_subtrees(child)
    nodes_b = _collect_subtrees(tree_b)
    parent, idx, _ = nodes_a[int(rng.integers(0, len(nodes_a)))]
    _, _, donor = nodes_b[int(rng.integers(0, len(nodes_b)))]
    donor_copy = copy.deepcopy(donor)
    if parent is None:
        child = donor_copy
    else:
        parent["children"][idx] = donor_copy
    return enforce_tree_bounds(child, max_depth, max_nodes, num_features, required_window, rng)


def _mutate_clauses(
    clauses: list[dict[str, Any]],
    rng: np.random.Generator,
    num_features: int,
    required_window: int,
    exploratory: bool,
    sigma: float,
) -> list[dict[str, Any]]:
    out = copy.deepcopy(clauses)
    for cl in out:
        if exploratory and float(rng.random()) < 0.45:
            cl["feat_idx"] = int(rng.integers(0, num_features))
            cl["lag"] = int(rng.integers(0, min(required_window, 12)))
            cl["op"] = str(rng.choice(CLAUSE_OPS))
            cl["threshold"] = _clamp_round(float(rng.uniform(-1.5, 1.5)), -5.0, 5.0)
            cl["weight"] = _clamp_round(float(rng.uniform(0.1, 1.8)), 0.05, 3.0)
        else:
            cl["threshold"] = _clamp_round(
                float(cl["threshold"]) + float(rng.normal(0.0, sigma)), -5.0, 5.0
            )
            cl["weight"] = _clamp_round(
                float(cl["weight"]) + float(rng.normal(0.0, sigma)), 0.05, 3.0
            )
    return out


def random_genome(
    breed: BreedType | str,
    seed: int,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic initial genome for any of the 6 breeds."""
    b_type = _coerce_breed(breed)
    cfg = config or BreedsConfig()
    f_count = max(1, int(num_features or F_MKT))
    if b_type == BreedType.LINEAR_LOGISTIC:
        return default_linear_genome(seed=seed, config=cfg, num_features=f_count)
    if b_type == BreedType.GP_TREE:
        return default_gp_genome(seed=seed, config=cfg, num_features=f_count)
    if b_type == BreedType.NEURAL_NEAT:
        return default_neat_genome(seed=seed, config=cfg, num_features=f_count)
    if b_type == BreedType.MIXTURE_OF_EXPERTS:
        return default_moe_genome(seed=seed, config=cfg, num_features=f_count)
    if b_type == BreedType.RULE_SPECIALIST:
        return default_rule_genome(seed=seed, config=cfg, num_features=f_count)
    if b_type == BreedType.HYBRID_ENSEMBLE:
        return default_hybrid_genome(seed=seed, config=cfg, num_features=f_count)
    raise ValueError(f"Unsupported breed: {b_type}")


def mutate_genome(
    genome: dict[str, Any],
    breed: BreedType | str | None = None,
    seed: int = 0,
    exploratory: bool = False,
    sigma: float | None = None,
    config: BreedsConfig | None = None,
) -> dict[str, Any]:
    """Return a mutated copy of genome without mutating the input dictionary."""
    b_type = _coerce_breed(breed, genome)
    cfg = config or BreedsConfig()
    out = copy.deepcopy(genome)
    rng = make_numpy_rng(seed, "mutate", b_type.value, "large" if exploratory else "small")
    eff_sigma = float(sigma if sigma is not None else (0.30 if exploratory else 0.05))
    num_features = max(1, int(out.get("num_features", F_MKT)))
    req_win = max(16, int(out.get("required_window", cfg.default_window)))
    out["timing"] = _mutate_timing(out.get("timing", {}), rng, exploratory)

    if b_type == BreedType.LINEAR_LOGISTIC:
        out["weights"] = _perturb_nested(
            out["weights"], rng, eff_sigma, prob=0.85 if exploratory else 0.50
        )
        out["bias"] = _perturb_nested(
            out["bias"], rng, eff_sigma, prob=0.85 if exploratory else 0.50
        )
        out["margin_threshold"] = _clamp_round(
            float(out.get("margin_threshold", 0.05)) + float(rng.normal(0.0, eff_sigma * 0.25)),
            0.0,
            1.5,
        )
        tap_rate = 0.25 if exploratory else 0.05
        out["taps"] = _mutate_taps(out["taps"], rng, num_features, req_win, rate=tap_rate)
        return out

    if b_type == BreedType.GP_TREE:
        max_d = int(cfg.gp_max_depth)
        max_n = int(cfg.gp_max_nodes)
        sig_budget = max(5, (max_n * 3) // 4)
        risk_budget = max(1, max_n - sig_budget)
        out["signal_tree"] = _mutate_gp_tree(
            out["signal_tree"],
            rng,
            max_d,
            sig_budget,
            num_features,
            req_win,
            exploratory,
            eff_sigma,
        )
        out["risk_tree"] = _mutate_gp_tree(
            out.get("risk_tree", {"op": "const", "value": 0.0}),
            rng,
            max_d,
            risk_budget,
            num_features,
            req_win,
            exploratory,
            eff_sigma,
        )
        out["threshold"] = _clamp_round(
            float(out.get("threshold", 0.2)) + float(rng.normal(0.0, eff_sigma * 0.3)), 0.01, 3.0
        )
        rg = dict(out.get("risk_genes", {}))
        for k in list(rg.keys()):
            rg[k] = _clamp_round(float(rg[k]) + float(rng.normal(0.0, eff_sigma)), -5.0, 5.0)
        out["risk_genes"] = rg
        return out

    if b_type == BreedType.NEURAL_NEAT:
        nodes = list(out["nodes"])
        conns = list(out["connections"])
        next_node_id = int(
            out.get("next_node_id", max((int(n["id"]) for n in nodes), default=0) + 1)
        )
        next_innov = int(
            out.get("next_innovation", max((int(c["innovation"]) for c in conns), default=0) + 1)
        )

        # Perturb connection weights and node biases
        for c in conns:
            if float(rng.random()) < (0.85 if exploratory else 0.65):
                if exploratory and float(rng.random()) < 0.12:
                    c["weight"] = _clamp_round(float(rng.normal(0.0, 0.5)), -6.0, 6.0)
                else:
                    c["weight"] = _clamp_round(
                        float(c["weight"]) + float(rng.normal(0.0, eff_sigma)), -6.0, 6.0
                    )
        for n in nodes:
            if int(n["tier"]) > 0 and float(rng.random()) < 0.5:
                n["bias"] = _clamp_round(
                    float(n["bias"]) + float(rng.normal(0.0, eff_sigma * 0.5)), -4.0, 4.0
                )

        if exploratory:
            out["taps"] = _mutate_taps(out["taps"], rng, num_features, req_win, rate=0.20)
            hidden_count = sum(1 for n in nodes if int(n["tier"]) in NEAT_HIDDEN_TIERS)
            # Add node (respecting neural_max_hidden)
            if hidden_count < cfg.neural_max_hidden and conns and float(rng.random()) < 0.40:
                node_tier = {int(n["id"]): int(n["tier"]) for n in nodes}
                candidates = [
                    c
                    for c in conns
                    if c["enabled"] and (node_tier[int(c["dst"])] - node_tier[int(c["src"])]) >= 2
                ]
                if candidates:
                    chosen = candidates[int(rng.integers(0, len(candidates)))]
                    chosen["enabled"] = False
                    s_tier = node_tier[int(chosen["src"])]
                    d_tier = node_tier[int(chosen["dst"])]
                    new_tier = int(rng.integers(s_tier + 1, d_tier))
                    new_nid = next_node_id
                    next_node_id += 1
                    nodes.append(
                        {
                            "id": new_nid,
                            "tier": new_tier,
                            "bias": 0.0,
                            "act": str(rng.choice(NEAT_ACTIVATIONS)),
                        }
                    )
                    conns.append(
                        {
                            "src": int(chosen["src"]),
                            "dst": new_nid,
                            "weight": 1.0,
                            "enabled": True,
                            "innovation": next_innov,
                        }
                    )
                    conns.append(
                        {
                            "src": new_nid,
                            "dst": int(chosen["dst"]),
                            "weight": float(chosen["weight"]),
                            "enabled": True,
                            "innovation": next_innov + 1,
                        }
                    )
                    next_innov += 2
            # Add connection (strictly lower tier -> higher tier)
            if float(rng.random()) < 0.55:
                node_tier = {int(n["id"]): int(n["tier"]) for n in nodes}
                existing_pairs = {(int(c["src"]), int(c["dst"])) for c in conns}
                src_candidates = [n for n in nodes if int(n["tier"]) < 4]
                for _ in range(12):
                    src_n = src_candidates[int(rng.integers(0, len(src_candidates)))]
                    dst_pool = [n for n in nodes if int(n["tier"]) > int(src_n["tier"])]
                    if not dst_pool:
                        continue
                    dst_n = dst_pool[int(rng.integers(0, len(dst_pool)))]
                    pair = (int(src_n["id"]), int(dst_n["id"]))
                    if pair not in existing_pairs:
                        conns.append(
                            {
                                "src": pair[0],
                                "dst": pair[1],
                                "weight": _clamp_round(float(rng.normal(0.0, 0.45)), -6.0, 6.0),
                                "enabled": True,
                                "innovation": next_innov,
                            }
                        )
                        next_innov += 1
                        break
            # Toggle connection
            if len(conns) > 8 and float(rng.random()) < 0.25:
                tc = conns[int(rng.integers(0, len(conns)))]
                tc["enabled"] = not bool(tc["enabled"])

        out["nodes"] = nodes
        out["connections"] = conns
        out["next_node_id"] = next_node_id
        out["next_innovation"] = next_innov
        out["margin_threshold"] = _clamp_round(
            float(out.get("margin_threshold", 0.05)) + float(rng.normal(0.0, eff_sigma * 0.25)),
            0.0,
            1.5,
        )
        return NeuralNEAT(bot_id="mut", genome=out, config=cfg).export_genome()

    if b_type == BreedType.MIXTURE_OF_EXPERTS:
        out["weights"] = _perturb_nested(
            out["weights"], rng, eff_sigma, prob=0.80 if exploratory else 0.55
        )
        out["temperature"] = _clamp_round(
            float(out.get("temperature", 1.0)) + float(rng.normal(0.0, eff_sigma * 0.3)), 0.15, 5.0
        )
        out["margin_threshold"] = _clamp_round(
            float(out.get("margin_threshold", 0.05)) + float(rng.normal(0.0, eff_sigma * 0.25)),
            0.0,
            1.5,
        )
        tap_rate = 0.25 if exploratory else 0.05
        out["gate_taps"] = _mutate_taps(out["gate_taps"], rng, num_features, req_win, rate=tap_rate)
        out["exp_taps"] = _mutate_taps(out["exp_taps"], rng, num_features, req_win, rate=tap_rate)
        return out

    if b_type == BreedType.RULE_SPECIALIST:
        if exploratory and float(rng.random()) < 0.25:
            out["archetype"] = str(rng.choice(RULE_ARCHETYPES))
        out["long_clauses"] = _mutate_clauses(
            out["long_clauses"], rng, num_features, req_win, exploratory, eff_sigma
        )
        out["short_clauses"] = _mutate_clauses(
            out["short_clauses"], rng, num_features, req_win, exploratory, eff_sigma
        )
        out["long_threshold"] = _clamp_round(
            float(out.get("long_threshold", 0.8)) + float(rng.normal(0.0, eff_sigma)), 0.05, 5.0
        )
        out["short_threshold"] = _clamp_round(
            float(out.get("short_threshold", 0.8)) + float(rng.normal(0.0, eff_sigma)), 0.05, 5.0
        )
        rg = dict(out.get("risk_genes", {}))
        for k in list(rg.keys()):
            rg[k] = _clamp_round(float(rg[k]) + float(rng.normal(0.0, eff_sigma)), -5.0, 5.0)
        out["risk_genes"] = rg
        return out

    if b_type == BreedType.HYBRID_ENSEMBLE:
        out["weights"] = _perturb_nested(
            out["weights"], rng, eff_sigma, prob=0.80 if exploratory else 0.55
        )
        out["long_clauses"] = _mutate_clauses(
            out["long_clauses"], rng, num_features, req_win, exploratory, eff_sigma
        )
        out["short_clauses"] = _mutate_clauses(
            out["short_clauses"], rng, num_features, req_win, exploratory, eff_sigma
        )
        out["rule_threshold"] = _clamp_round(
            float(out.get("rule_threshold", 0.6)) + float(rng.normal(0.0, eff_sigma)), 0.05, 5.0
        )
        out["margin_threshold"] = _clamp_round(
            float(out.get("margin_threshold", 0.05)) + float(rng.normal(0.0, eff_sigma * 0.25)),
            0.0,
            1.5,
        )
        tap_rate = 0.25 if exploratory else 0.05
        out["lin_taps"] = _mutate_taps(out["lin_taps"], rng, num_features, req_win, rate=tap_rate)
        out["mlp_taps"] = _mutate_taps(out["mlp_taps"], rng, num_features, req_win, rate=tap_rate)
        return out

    raise ValueError(f"Unsupported breed: {b_type}")


def mutate_small(
    genome: dict[str, Any],
    seed: int = 0,
    sigma: float = 0.05,
    config: BreedsConfig | None = None,
    breed: BreedType | str | None = None,
) -> dict[str, Any]:
    """Fine-tuning small mutation preserving genome structure."""
    return mutate_genome(
        genome=genome,
        breed=breed,
        seed=seed,
        exploratory=False,
        sigma=sigma,
        config=config,
    )


def mutate_large(
    genome: dict[str, Any],
    seed: int = 0,
    sigma: float = 0.30,
    config: BreedsConfig | None = None,
    breed: BreedType | str | None = None,
) -> dict[str, Any]:
    """Exploratory large mutation allowing structural/tap/clause exploration."""
    return mutate_genome(
        genome=genome,
        breed=breed,
        seed=seed,
        exploratory=True,
        sigma=sigma,
        config=config,
    )


def crossover(
    genome_a: dict[str, Any] | None = None,
    genome_b: dict[str, Any] | None = None,
    seed: int = 0,
    breed: BreedType | str | None = None,
    config: BreedsConfig | None = None,
    parent_a: dict[str, Any] | None = None,
    parent_b: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Intra-breed deterministic crossover returning a fresh valid child genome."""
    ga = genome_a if genome_a is not None else parent_a
    gb = genome_b if genome_b is not None else parent_b
    if ga is None or gb is None:
        raise ValueError(
            "crossover requires two parent genomes (genome_a/genome_b or parent_a/parent_b)"
        )

    b_a = _coerce_breed(breed, ga)
    b_b = _coerce_breed(breed, gb)
    if b_a != b_b:
        raise ValueError(f"Intra-breed crossover mismatch: {b_a} vs {b_b}")

    cfg = config or BreedsConfig()
    rng = make_numpy_rng(seed, "crossover", b_a.value)
    out = copy.deepcopy(ga)
    num_features = max(1, int(ga.get("num_features", F_MKT)))
    req_win = max(16, int(ga.get("required_window", cfg.default_window)))
    out["timing"] = _crossover_timing(ga.get("timing", {}), gb.get("timing", {}), rng)

    if b_a == BreedType.LINEAR_LOGISTIC:
        out["taps"] = [
            copy.deepcopy(ta if rng.random() < 0.5 else tb)
            for ta, tb in zip(ga["taps"], gb["taps"], strict=True)
        ]
        out["weights"] = _crossover_nested(ga["weights"], gb["weights"], rng, blend=True)
        out["bias"] = _crossover_nested(ga["bias"], gb["bias"], rng, blend=True)
        out["margin_threshold"] = _crossover_nested(
            ga.get("margin_threshold", 0.05), gb.get("margin_threshold", 0.05), rng, blend=True
        )
        return out

    if b_a == BreedType.GP_TREE:
        max_d = int(cfg.gp_max_depth)
        max_n = int(cfg.gp_max_nodes)
        sig_budget = max(5, (max_n * 3) // 4)
        risk_budget = max(1, max_n - sig_budget)
        out["signal_tree"] = _crossover_gp_tree(
            ga["signal_tree"], gb["signal_tree"], rng, max_d, sig_budget, num_features, req_win
        )
        out["risk_tree"] = _crossover_gp_tree(
            ga.get("risk_tree", {"op": "const", "value": 0.0}),
            gb.get("risk_tree", {"op": "const", "value": 0.0}),
            rng,
            max_d,
            risk_budget,
            num_features,
            req_win,
        )
        out["threshold"] = _crossover_nested(
            ga.get("threshold", 0.2), gb.get("threshold", 0.2), rng, blend=True
        )
        rga = ga.get("risk_genes", {})
        rgb = gb.get("risk_genes", {})
        out["risk_genes"] = {
            k: _crossover_nested(rga.get(k, 0.0), rgb.get(k, 0.0), rng, blend=True)
            for k in set(rga.keys()) | set(rgb.keys())
        }
        return out

    if b_a == BreedType.NEURAL_NEAT:
        out["taps"] = [
            copy.deepcopy(ta if rng.random() < 0.5 else tb)
            for ta, tb in zip(ga["taps"], gb["taps"], strict=True)
        ]
        # Align connections by innovation ID while preserving valid nodes from parent A
        nodes_map = {int(n["id"]): copy.deepcopy(n) for n in ga["nodes"]}
        for nb in gb["nodes"]:
            nid = int(nb["id"])
            if nid in nodes_map and int(nb["tier"]) > 0:
                nodes_map[nid]["bias"] = _crossover_nested(
                    nodes_map[nid]["bias"], nb["bias"], rng, blend=True
                )
        conns_b = {int(c["innovation"]): c for c in gb["connections"]}
        child_conns: list[dict[str, Any]] = []
        for ca in ga["connections"]:
            cc = copy.deepcopy(ca)
            inn = int(ca["innovation"])
            if inn in conns_b:
                cb = conns_b[inn]
                cc["weight"] = _crossover_nested(ca["weight"], cb["weight"], rng, blend=True)
                cc["enabled"] = bool(ca["enabled"] if rng.random() < 0.5 else cb["enabled"])
            child_conns.append(cc)
        out["nodes"] = list(nodes_map.values())
        out["connections"] = child_conns
        out["margin_threshold"] = _crossover_nested(
            ga.get("margin_threshold", 0.05), gb.get("margin_threshold", 0.05), rng, blend=True
        )
        return NeuralNEAT(bot_id="cross", genome=out, config=cfg).export_genome()

    if b_a == BreedType.MIXTURE_OF_EXPERTS:
        out["gate_taps"] = [
            copy.deepcopy(ta if rng.random() < 0.5 else tb)
            for ta, tb in zip(ga["gate_taps"], gb["gate_taps"], strict=True)
        ]
        out["exp_taps"] = [
            copy.deepcopy(ta if rng.random() < 0.5 else tb)
            for ta, tb in zip(ga["exp_taps"], gb["exp_taps"], strict=True)
        ]
        exp_a = len(ga["weights"]["w1_exp"])
        exp_b = len(gb["weights"]["w1_exp"])
        if exp_a != exp_b:
            chosen = ga if rng.random() < 0.5 else gb
            out["num_experts"] = int(chosen.get("num_experts", len(chosen["weights"]["w1_exp"])))
            out["weights"] = copy.deepcopy(chosen["weights"])
        else:
            out["weights"] = {
                k: _crossover_nested(ga["weights"][k], gb["weights"][k], rng, blend=True)
                for k in ga["weights"]
            }
        out["temperature"] = _clamp_round(
            _crossover_nested(
                ga.get("temperature", 1.0), gb.get("temperature", 1.0), rng, blend=True
            ),
            0.15,
            5.0,
        )
        out["margin_threshold"] = _crossover_nested(
            ga.get("margin_threshold", 0.05), gb.get("margin_threshold", 0.05), rng, blend=True
        )
        return out

    if b_a == BreedType.RULE_SPECIALIST:
        out["archetype"] = str(ga["archetype"] if rng.random() < 0.5 else gb["archetype"])
        out["long_clauses"] = [
            copy.deepcopy(ca if rng.random() < 0.5 else cb)
            for ca, cb in zip(ga["long_clauses"], gb["long_clauses"], strict=True)
        ]
        out["short_clauses"] = [
            copy.deepcopy(ca if rng.random() < 0.5 else cb)
            for ca, cb in zip(ga["short_clauses"], gb["short_clauses"], strict=True)
        ]
        out["long_threshold"] = _crossover_nested(
            ga.get("long_threshold", 0.8), gb.get("long_threshold", 0.8), rng, blend=True
        )
        out["short_threshold"] = _crossover_nested(
            ga.get("short_threshold", 0.8), gb.get("short_threshold", 0.8), rng, blend=True
        )
        rga = ga.get("risk_genes", {})
        rgb = gb.get("risk_genes", {})
        out["risk_genes"] = {
            k: _crossover_nested(rga.get(k, 0.0), rgb.get(k, 0.0), rng, blend=True)
            for k in set(rga.keys()) | set(rgb.keys())
        }
        return out

    if b_a == BreedType.HYBRID_ENSEMBLE:
        out["lin_taps"] = [
            copy.deepcopy(ta if rng.random() < 0.5 else tb)
            for ta, tb in zip(ga["lin_taps"], gb["lin_taps"], strict=True)
        ]
        out["mlp_taps"] = [
            copy.deepcopy(ta if rng.random() < 0.5 else tb)
            for ta, tb in zip(ga["mlp_taps"], gb["mlp_taps"], strict=True)
        ]
        out["long_clauses"] = [
            copy.deepcopy(ca if rng.random() < 0.5 else cb)
            for ca, cb in zip(ga["long_clauses"], gb["long_clauses"], strict=True)
        ]
        out["short_clauses"] = [
            copy.deepcopy(ca if rng.random() < 0.5 else cb)
            for ca, cb in zip(ga["short_clauses"], gb["short_clauses"], strict=True)
        ]
        out["weights"] = {
            k: _crossover_nested(ga["weights"][k], gb["weights"][k], rng, blend=True)
            for k in ga["weights"]
        }
        out["rule_threshold"] = _crossover_nested(
            ga.get("rule_threshold", 0.6), gb.get("rule_threshold", 0.6), rng, blend=True
        )
        out["margin_threshold"] = _crossover_nested(
            ga.get("margin_threshold", 0.05), gb.get("margin_threshold", 0.05), rng, blend=True
        )
        return out

    raise ValueError(f"Unsupported breed: {b_a}")


crossover_genomes = crossover
