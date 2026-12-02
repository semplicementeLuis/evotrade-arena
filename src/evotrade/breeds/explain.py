"""Human-readable genome explainability across all 6 EvoTrade Arena bot breeds."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from evotrade.breeds.gp_tree import tree_stats
from evotrade.core.types import BreedType
from evotrade.features.schema import FEATURE_NAMES, STATE_FEATURE_NAMES

_OP_SYMBOLS: dict[str, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "pdiv": "/",
}

_CLAUSE_OP_TEXT: dict[str, str] = {
    "gt": ">",
    "lt": "<",
    "abs_gt": "|x| >",
}


def _feat_name(idx: int) -> str:
    n = len(FEATURE_NAMES)
    if n == 0:
        return f"f_{idx}"
    return FEATURE_NAMES[int(idx) % n]


def _state_name(idx: int) -> str:
    n = len(STATE_FEATURE_NAMES)
    if n == 0:
        return f"state_{idx}"
    return STATE_FEATURE_NAMES[int(idx) % n]


def _format_tap(feat_idx: int, lag: int) -> str:
    name = _feat_name(feat_idx)
    return name if int(lag) == 0 else f"{name}[t-{int(lag)}]"


def _format_gp_node(node: dict[str, Any], depth: int = 0) -> str:
    op = str(node.get("op", "const"))
    if op == "feat":
        return _format_tap(int(node.get("feat_idx", 0)), int(node.get("lag", 0)))
    if op == "state":
        return f"state.{_state_name(int(node.get('state_idx', 0)))}"
    if op == "const":
        val = float(node.get("value", 0.0))
        return f"{val:.3f}" if math.isfinite(val) else "0.000"

    children = node.get("children", [])
    if not isinstance(children, list) or not children:
        return "0.000"

    if op in ("neg", "abs", "tanh", "sin", "cos"):
        inner = _format_gp_node(children[0], depth + 1)
        if op == "neg":
            return f"(-{inner})"
        return f"{op}({inner})"

    if op in _OP_SYMBOLS and len(children) >= 2:
        lhs = _format_gp_node(children[0], depth + 1)
        rhs = _format_gp_node(children[1], depth + 1)
        return f"({lhs} {_OP_SYMBOLS[op]} {rhs})"

    if op in ("max", "min") and len(children) >= 2:
        lhs = _format_gp_node(children[0], depth + 1)
        rhs = _format_gp_node(children[1], depth + 1)
        return f"{op}({lhs}, {rhs})"

    if op == "if_pos" and len(children) >= 3:
        cond = _format_gp_node(children[0], depth + 1)
        t_br = _format_gp_node(children[1], depth + 1)
        f_br = _format_gp_node(children[2], depth + 1)
        return f"IF({cond} > 0 ? {t_br} : {f_br})"

    return f"{op}(...)"


def _format_clauses(clauses: list[dict[str, Any]], side_label: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for idx, cl in enumerate(clauses):
        if not isinstance(cl, dict):
            continue
        tap = _format_tap(int(cl.get("feat_idx", 0)), int(cl.get("lag", 0)))
        op_raw = str(cl.get("op", "gt"))
        thresh = float(cl.get("threshold", 0.0))
        weight = float(cl.get("weight", 1.0))
        if op_raw == "abs_gt":
            cond = f"|{tap}| > {thresh:.3f}"
        else:
            sym = _CLAUSE_OP_TEXT.get(op_raw, op_raw)
            cond = f"{tap} {sym} {thresh:.3f}"
        out.append(
            {
                "label": f"{side_label} #{idx + 1} (w={weight:.2f})",
                "formula": cond,
            }
        )
    return out


def _softmax(vals: list[float]) -> list[float]:
    if not vals:
        return []
    arr = np.asarray(vals, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    shifted = arr - np.max(arr)
    exps = np.exp(np.clip(shifted, -20.0, 20.0))
    total = float(np.sum(exps))
    if total <= 0.0:
        return [1.0 / len(vals)] * len(vals)
    return [float(x / total) for x in exps]


def explain_genome(breed: BreedType | str, genome: dict[str, Any]) -> dict[str, Any]:
    """Translate a raw bot genome dictionary into human-readable architecture & rules."""
    br = breed if isinstance(breed, BreedType) else BreedType(str(breed))
    timing_raw = genome.get("timing", {})
    timing = {
        "cooldown_candles": int(timing_raw.get("cooldown_candles", 0)),
        "min_hold_candles": int(timing_raw.get("min_hold_candles", 1)),
        "max_hold_candles": int(timing_raw.get("max_hold_candles", 60)),
    }

    top_features: list[dict[str, Any]] = []
    expressions: list[dict[str, str]] = []
    architecture_stats: dict[str, Any] = {
        "required_window": int(genome.get("required_window", 32)),
    }
    summary = ""

    if br == BreedType.LINEAR_LOGISTIC:
        taps = list(genome.get("taps", []))
        weights = np.asarray(genome.get("weights", []), dtype=np.float64)
        margin = float(genome.get("margin_threshold", 0.0))
        architecture_stats["num_taps"] = len(taps)
        architecture_stats["margin_threshold"] = round(margin, 4)

        if weights.ndim == 2 and weights.shape[1] >= 3:
            # Direction heads: col 0 = SHORT, col 1 = FLAT, col 2 = LONG
            for idx, tap in enumerate(taps):
                if idx >= weights.shape[0]:
                    break
                w_short = float(weights[idx, 0])
                w_long = float(weights[idx, 2])
                net_dir = w_long - w_short
                importance = float(np.sum(np.abs(weights[idx, :3])))
                top_features.append(
                    {
                        "name": _feat_name(int(tap.get("feat_idx", 0))),
                        "lag": int(tap.get("lag", 0)),
                        "weight": round(net_dir, 4),
                        "importance": round(importance, 4),
                        "role": "LONG bias" if net_dir >= 0 else "SHORT bias",
                    }
                )
            top_features.sort(key=lambda item: -abs(float(item["importance"])))
            top_features = top_features[:10]

            terms = []
            for f in top_features[:6]:
                fi = FEATURE_NAMES.index(f["name"]) if f["name"] in FEATURE_NAMES else 0
                sign = "+" if f["weight"] >= 0 else ""
                terms.append(f"{sign}{f['weight']:.2f}*{_format_tap(fi, f['lag'])}")
            expressions.append(
                {
                    "label": "Score Direzionale (LONG − SHORT)",
                    "formula": " ".join(terms) if terms else "0",
                }
            )
        summary = (
            f"Modello lineare su {len(taps)} tap scale-free con margine decisionale {margin:.3f}."
        )

    elif br == BreedType.GP_TREE:
        sig_tree = genome.get("signal_tree", {})
        risk_tree = genome.get("risk_tree", {})
        sig_d, sig_n = tree_stats(sig_tree) if isinstance(sig_tree, dict) else (0, 0)
        risk_d, risk_n = tree_stats(risk_tree) if isinstance(risk_tree, dict) else (0, 0)
        thresh = float(genome.get("threshold", 0.2))
        architecture_stats.update(
            {
                "signal_depth": sig_d,
                "signal_nodes": sig_n,
                "risk_depth": risk_d,
                "risk_nodes": risk_n,
                "signal_threshold": round(thresh, 4),
            }
        )
        if isinstance(sig_tree, dict):
            expressions.append(
                {
                    "label": f"Albero Segnale (|val| > {thresh:.3f})",
                    "formula": _format_gp_node(sig_tree),
                }
            )
        if isinstance(risk_tree, dict):
            expressions.append(
                {
                    "label": "Albero Rischio / Sizing",
                    "formula": _format_gp_node(risk_tree),
                }
            )
        # Count leaf feature usage
        feat_counts: dict[tuple[int, int], int] = {}

        def _walk(node: Any) -> None:
            if not isinstance(node, dict):
                return
            if node.get("op") == "feat":
                key = (int(node.get("feat_idx", 0)), int(node.get("lag", 0)))
                feat_counts[key] = feat_counts.get(key, 0) + 1
            for ch in node.get("children", []):
                _walk(ch)

        _walk(sig_tree)
        _walk(risk_tree)
        for (fi, lag), cnt in sorted(feat_counts.items(), key=lambda kv: -kv[1])[:10]:
            top_features.append(
                {
                    "name": _feat_name(fi),
                    "lag": lag,
                    "weight": float(cnt),
                    "importance": float(cnt),
                    "role": f"usato {cnt}x negli alberi",
                }
            )
        summary = (
            f"Albero genetico simbolico: segnale ({sig_n} nodi, prof. {sig_d}) e "
            f"rischio ({risk_n} nodi, prof. {risk_d}), soglia ±{thresh:.3f}."
        )

    elif br == BreedType.NEURAL_NEAT:
        taps = list(genome.get("taps", []))
        nodes = list(genome.get("nodes", []))
        conns = list(genome.get("connections", []))
        enabled_conns = [c for c in conns if isinstance(c, dict) and c.get("enabled", True)]
        hidden_nodes = [
            n for n in nodes if isinstance(n, dict) and int(n.get("tier", 0)) in (1, 2, 3)
        ]
        act_counts: dict[str, int] = {}
        for n in hidden_nodes:
            act = str(n.get("act", "tanh"))
            act_counts[act] = act_counts.get(act, 0) + 1
        architecture_stats.update(
            {
                "input_taps": len(taps),
                "hidden_nodes": len(hidden_nodes),
                "enabled_connections": len(enabled_conns),
                "total_connections": len(conns),
                "activations": act_counts,
            }
        )
        # Aggregate outgoing connection weight magnitude from each input tap
        out_strength: dict[int, float] = {}
        for c in enabled_conns:
            src = int(c.get("src", -1))
            w = abs(float(c.get("weight", 0.0)))
            out_strength[src] = out_strength.get(src, 0.0) + w
        for idx, tap in enumerate(taps):
            imp = out_strength.get(idx, 0.0)
            top_features.append(
                {
                    "name": _feat_name(int(tap.get("feat_idx", 0))),
                    "lag": int(tap.get("lag", 0)),
                    "weight": round(imp, 4),
                    "importance": round(imp, 4),
                    "role": "forza sinaptica out",
                }
            )
        top_features.sort(key=lambda item: -float(item["importance"]))
        top_features = top_features[:10]
        act_str = ", ".join(f"{k}:{v}" for k, v in sorted(act_counts.items())) or "none"
        expressions.append(
            {
                "label": "Topologia DAG NEAT",
                "formula": (
                    f"Input({len(taps)}+{len(STATE_FEATURE_NAMES)}) → "
                    f"Hidden({len(hidden_nodes)} nodi; {act_str}) → Output(9) | "
                    f"Sinapsi attive: {len(enabled_conns)}/{len(conns)}"
                ),
            }
        )
        summary = (
            f"Rete neurale NEAT a {len(hidden_nodes)} nodi nascosti e "
            f"{len(enabled_conns)} connessioni attive."
        )

    elif br == BreedType.MIXTURE_OF_EXPERTS:
        gate_taps = list(genome.get("gate_taps", []))
        exp_taps = list(genome.get("exp_taps", []))
        num_exp = int(genome.get("num_experts", 4))
        temp = float(genome.get("temperature", 1.0))
        architecture_stats.update(
            {
                "num_experts": num_exp,
                "temperature": round(temp, 4),
                "gate_taps": len(gate_taps),
                "expert_taps": len(exp_taps),
            }
        )
        weights_dict = genome.get("weights", {})
        w_gate = np.asarray(weights_dict.get("w_gate", []), dtype=np.float64)
        for idx, tap in enumerate(gate_taps):
            imp = (
                float(np.sum(np.abs(w_gate[idx])))
                if w_gate.ndim == 2 and idx < w_gate.shape[0]
                else 1.0
            )
            top_features.append(
                {
                    "name": _feat_name(int(tap.get("feat_idx", 0))),
                    "lag": int(tap.get("lag", 0)),
                    "weight": round(imp, 4),
                    "importance": round(imp, 4),
                    "role": "gating regime",
                }
            )
        for tap in exp_taps[:6]:
            top_features.append(
                {
                    "name": _feat_name(int(tap.get("feat_idx", 0))),
                    "lag": int(tap.get("lag", 0)),
                    "weight": 1.0,
                    "importance": 0.5,
                    "role": "input esperti",
                }
            )
        top_features.sort(key=lambda item: -float(item["importance"]))
        top_features = top_features[:10]
        gate_names = ", ".join(
            _format_tap(int(t.get("feat_idx", 0)), int(t.get("lag", 0))) for t in gate_taps[:6]
        )
        expressions.append(
            {
                "label": f"Gating Network ({num_exp} esperti, T={temp:.2f})",
                "formula": f"softmax(W_gate · [{gate_names}])",
            }
        )
        summary = (
            f"Mixture of Experts con {num_exp} specialisti coordinati da un gating network "
            f"(temperatura {temp:.2f})."
        )

    elif br == BreedType.RULE_SPECIALIST:
        archetype = str(genome.get("archetype", "breakout"))
        long_clauses = list(genome.get("long_clauses", []))
        short_clauses = list(genome.get("short_clauses", []))
        architecture_stats.update(
            {
                "archetype": archetype,
                "long_clauses": len(long_clauses),
                "short_clauses": len(short_clauses),
            }
        )
        expressions.extend(_format_clauses(long_clauses, "LONG"))
        expressions.extend(_format_clauses(short_clauses, "SHORT"))
        for role, cl_list in (("regola LONG", long_clauses), ("regola SHORT", short_clauses)):
            for cl in cl_list:
                if not isinstance(cl, dict):
                    continue
                w = float(cl.get("weight", 1.0))
                top_features.append(
                    {
                        "name": _feat_name(int(cl.get("feat_idx", 0))),
                        "lag": int(cl.get("lag", 0)),
                        "weight": round(w, 4),
                        "importance": round(abs(w), 4),
                        "role": role,
                    }
                )
        top_features.sort(key=lambda item: -float(item["importance"]))
        top_features = top_features[:10]
        summary = (
            f"Specialista a regole (archetipo '{archetype}') con "
            f"{len(long_clauses)} clausole LONG e {len(short_clauses)} clausole SHORT."
        )

    elif br == BreedType.HYBRID_ENSEMBLE:
        weights_dict = genome.get("weights", {})
        comb_logits = [float(x) for x in weights_dict.get("combiner_logits", [0.0, 0.0, 0.0])]
        probs = _softmax(comb_logits) if len(comb_logits) == 3 else [1 / 3, 1 / 3, 1 / 3]
        long_clauses = list(genome.get("long_clauses", []))
        short_clauses = list(genome.get("short_clauses", []))
        lin_taps = list(genome.get("lin_taps", []))
        mlp_taps = list(genome.get("mlp_taps", []))
        architecture_stats.update(
            {
                "combiner_weights": {
                    "linear": round(probs[0], 4),
                    "rules": round(probs[1], 4),
                    "mlp": round(probs[2], 4),
                },
                "linear_taps": len(lin_taps),
                "mlp_taps": len(mlp_taps),
                "clauses": len(long_clauses) + len(short_clauses),
            }
        )
        expressions.append(
            {
                "label": "Pesi Voto Ensemble",
                "formula": (
                    f"Linear {probs[0] * 100:.1f}% · Rules {probs[1] * 100:.1f}% · "
                    f"MLP {probs[2] * 100:.1f}%"
                ),
            }
        )
        expressions.extend(_format_clauses(long_clauses[:3], "RULE LONG"))
        expressions.extend(_format_clauses(short_clauses[:3], "RULE SHORT"))
        for role, cl_list in (("rule LONG", long_clauses), ("rule SHORT", short_clauses)):
            for cl in cl_list:
                if not isinstance(cl, dict):
                    continue
                w = float(cl.get("weight", 1.0))
                top_features.append(
                    {
                        "name": _feat_name(int(cl.get("feat_idx", 0))),
                        "lag": int(cl.get("lag", 0)),
                        "weight": round(w, 4),
                        "importance": round(abs(w), 4),
                        "role": role,
                    }
                )
        for tap in lin_taps[:4]:
            top_features.append(
                {
                    "name": _feat_name(int(tap.get("feat_idx", 0))),
                    "lag": int(tap.get("lag", 0)),
                    "weight": round(probs[0], 4),
                    "importance": round(probs[0], 4),
                    "role": "linear head",
                }
            )
        top_features.sort(key=lambda item: -float(item["importance"]))
        top_features = top_features[:10]
        summary = (
            f"Ensemble ibrido che combina Linear ({probs[0] * 100:.0f}%), "
            f"Rules ({probs[1] * 100:.0f}%) e MLP ({probs[2] * 100:.0f}%)."
        )

    return {
        "breed": br.value,
        "summary": summary,
        "timing": timing,
        "architecture_stats": architecture_stats,
        "top_features": top_features,
        "expressions": expressions,
    }


__all__ = ["explain_genome"]
