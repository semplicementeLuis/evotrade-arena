"""Meta-Portfolio ensemble combining promoted finalists with risk-parity / DSR weighting."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from evotrade.core.config import ArenaConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.core.types import (
    AgentDecision,
    BreedType,
    OrderType,
    PairConstraints,
    PositionSide,
    TimingGenes,
)
from evotrade.export.exporter import list_exported_finalists, load_finalist_bundle
from evotrade.features.schema import FEATURE_SCHEMA_HASH


def compute_portfolio_weights(
    reports: Sequence[dict[str, Any]],
    weighting: Literal["risk_parity", "dsr", "equal"] = "risk_parity",
) -> list[float]:
    """Compute normalized portfolio weights across finalist validation reports."""
    n = len(reports)
    if n == 0:
        return []
    if weighting == "equal" or n == 1:
        return [1.0 / n] * n

    raw: list[float] = []
    for rep in reports:
        dsr = float(rep.get("dsr", 0.5))
        if not math.isfinite(dsr):
            dsr = 0.5
        s1 = rep.get("stage1", {}) if isinstance(rep.get("stage1"), dict) else {}
        s2 = rep.get("stage2", {}) if isinstance(rep.get("stage2"), dict) else {}
        dd = float(s2.get("bootstrap_p95_dd", s1.get("oos_max_dd", 0.15)))
        if not math.isfinite(dd) or dd <= 0.0:
            dd = 0.15
        eff_dsr = max(0.05, dsr)
        if weighting == "dsr":
            raw.append(eff_dsr)
        else:
            # Inverse-volatility / risk-parity weighted by statistical confidence (DSR)
            raw.append(eff_dsr / max(0.05, dd))

    total = sum(raw)
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / n] * n
    return [float(w / total) for w in raw]


class MetaPortfolioAgent:
    """Ensemble BaseAgent aggregating weighted decisions across multiple promoted finalists."""

    def __init__(
        self,
        members: Sequence[BaseAgent],
        weights: Sequence[float],
        *,
        bot_id: str = "meta_portfolio",
        min_consensus: float = 0.15,
    ) -> None:
        if not members:
            raise ValueError("MetaPortfolioAgent requires at least one member agent")
        if len(members) != len(weights):
            raise ValueError("members and weights must have identical length")
        self._members: tuple[BaseAgent, ...] = tuple(members)
        w_sum = sum(max(0.0, float(w)) for w in weights)
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            self._weights: tuple[float, ...] = tuple(1.0 / len(members) for _ in members)
        else:
            self._weights = tuple(max(0.0, float(w)) / w_sum for w in weights)

        self.bot_id: str = str(bot_id)
        self.breed: BreedType = BreedType.HYBRID_ENSEMBLE
        self._min_consensus = max(0.01, min(0.95, float(min_consensus)))
        self.required_window: int = max(m.required_window for m in self._members)
        self.timing_genes: TimingGenes = TimingGenes(
            cooldown_candles=int(
                np.median([m.timing_genes.cooldown_candles for m in self._members])
            ),
            min_hold_candles=max(
                1, int(np.median([m.timing_genes.min_hold_candles for m in self._members]))
            ),
            max_hold_candles=max(
                2, int(np.median([m.timing_genes.max_hold_candles for m in self._members]))
            ),
        )

    @property
    def members(self) -> tuple[BaseAgent, ...]:
        return self._members

    @property
    def weights(self) -> tuple[float, ...]:
        return self._weights

    def decide(
        self,
        market_window: np.ndarray,
        agent_state: np.ndarray,
        constraints: PairConstraints,
    ) -> AgentDecision:
        """Aggregate member decisions via weighted directional consensus and risk-parity sizing."""
        member_decisions = [
            m.decide(market_window, agent_state, constraints) for m in self._members
        ]
        weighted_vote = 0.0
        for w, dec in zip(self._weights, member_decisions, strict=True):
            weighted_vote += w * float(int(dec.direction)) * max(0.1, float(dec.size_pct))

        if weighted_vote >= self._min_consensus:
            target_dir = PositionSide.LONG
        elif weighted_vote <= -self._min_consensus:
            target_dir = PositionSide.SHORT
        else:
            return AgentDecision(
                direction=PositionSide.FLAT,
                size_pct=0.0,
                order_type=OrderType.MARKET,
                limit_offset_atr=0.0,
                post_only=False,
                sl_atr_mult=2.0,
                tp_atr_mult=3.0,
            )

        aligned = [
            (w, dec)
            for w, dec in zip(self._weights, member_decisions, strict=True)
            if dec.direction == target_dir
        ]
        w_aligned = sum(w for w, _ in aligned)
        if w_aligned <= 0.0:
            w_aligned = 1.0

        size_pct = min(1.0, max(0.05, abs(weighted_vote)))
        sl_mult = sum(w * float(d.sl_atr_mult) for w, d in aligned) / w_aligned
        tp_mult = sum(w * float(d.tp_atr_mult) for w, d in aligned) / w_aligned
        limit_vote = sum(
            w for w, d in aligned if d.order_type == OrderType.LIMIT
        ) / w_aligned
        use_limit = limit_vote >= 0.5
        limit_aligned = [(w, d) for w, d in aligned if d.order_type == OrderType.LIMIT]
        limit_offset = (
            sum(w * float(d.limit_offset_atr) for w, d in limit_aligned)
            / max(1e-8, sum(w for w, _ in limit_aligned))
            if use_limit
            else 0.0
        )
        post_only = use_limit and (
            sum(w for w, d in aligned if d.post_only) / w_aligned >= 0.5
        )

        return AgentDecision(
            direction=target_dir,
            size_pct=float(size_pct),
            order_type=OrderType.LIMIT if use_limit else OrderType.MARKET,
            limit_offset_atr=max(0.0, float(limit_offset)),
            post_only=bool(post_only),
            sl_atr_mult=max(0.5, float(sl_mult)),
            tp_atr_mult=max(0.5, float(tp_mult)),
        )

    def export_genome(self) -> dict[str, Any]:
        return {
            "breed": "meta_portfolio",
            "bot_id": self.bot_id,
            "min_consensus": self._min_consensus,
            "members": [
                {"bot_id": m.bot_id, "breed": m.breed.value, "weight": round(w, 6)}
                for m, w in zip(self._members, self._weights, strict=True)
            ],
        }

    @classmethod
    def from_genome(cls, bot_id: str, genome: dict[str, Any], seed: int) -> BaseAgent:
        _ = (bot_id, genome, seed)
        raise NotImplementedError("Use load_meta_portfolio() to load a MetaPortfolioAgent")

    def used_feature_indices(self) -> set[int]:
        used: set[int] = set()
        for m in self._members:
            fn = getattr(m, "used_feature_indices", None)
            if callable(fn):
                used.update(int(i) for i in fn())
        return used


def build_and_export_meta_portfolio(
    export_dir: Path | str,
    *,
    output_dir: Path | str | None = None,
    weighting: Literal["risk_parity", "dsr", "equal"] = "risk_parity",
    min_consensus: float = 0.15,
    max_members: int = 5,
) -> dict[str, Any]:
    """Assemble a risk-parity Meta-Portfolio manifest from exported finalists."""
    exp_root = Path(export_dir)
    finalists = list_exported_finalists(exp_root)
    compatible = [
        f for f in finalists if str(f.get("feature_schema_hash", "")) == FEATURE_SCHEMA_HASH
    ]
    if not compatible:
        raise ValueError(
            f"No schema-compatible exported finalists found in {exp_root}. "
            "Run 3-stage validation first."
        )

    passed = [f for f in compatible if bool(f.get("validation_passed"))]
    selected = (passed if len(passed) >= 2 else compatible)[: max(1, int(max_members))]
    reports = [
        f.get("validation_report", {"dsr": f.get("dsr", 0.5)})
        if isinstance(f.get("validation_report"), dict)
        else {"dsr": f.get("dsr", 0.5)}
        for f in selected
    ]
    weights = compute_portfolio_weights(reports, weighting=weighting)

    target_dir = Path(output_dir) if output_dir is not None else (exp_root / "_meta_portfolio")
    target_dir.mkdir(parents=True, exist_ok=True)

    members_meta = [
        {
            "bot_id": str(f["bot_id"]),
            "breed": str(f["breed"]),
            "symbol": str(f.get("symbol", "BTC/USDT")),
            "dsr": round(float(f.get("dsr", 0.0)), 6),
            "validation_passed": bool(f.get("validation_passed", False)),
            "weight": round(float(w), 6),
            "bundle_dir": str(f["bundle_dir"]),
        }
        for f, w in zip(selected, weights, strict=True)
    ]

    manifest: dict[str, Any] = {
        "name": "EvoTrade Meta-Portfolio",
        "created_at": datetime.now(UTC).isoformat(),
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "weighting": weighting,
        "min_consensus": float(min_consensus),
        "symbol": members_meta[0]["symbol"],
        "member_count": len(members_meta),
        "members": members_meta,
        "bundle_dir": str(target_dir),
    }

    manifest_path = target_dir / "meta_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_meta_portfolio(
    meta_dir: Path | str,
) -> tuple[MetaPortfolioAgent, dict[str, Any], ArenaConfig]:
    """Load and schema-verify a Meta-Portfolio manifest and all constituent finalist agents."""
    root = Path(meta_dir)
    manifest_path = root / "meta_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing meta_manifest.json in {root}")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if str(manifest.get("feature_schema_hash", "")) != FEATURE_SCHEMA_HASH:
        raise ValueError("Meta-Portfolio feature_schema_hash mismatch")

    members: list[BaseAgent] = []
    weights: list[float] = []
    base_cfg: ArenaConfig | None = None
    for item in manifest.get("members", []):
        agent, _, cfg = load_finalist_bundle(item["bundle_dir"])
        members.append(agent)
        weights.append(float(item["weight"]))
        if base_cfg is None:
            base_cfg = cfg

    if not members or base_cfg is None:
        raise ValueError("Meta-Portfolio manifest contains no loadable member bundles")

    meta_agent = MetaPortfolioAgent(
        members=members,
        weights=weights,
        bot_id="meta_portfolio",
        min_consensus=float(manifest.get("min_consensus", 0.15)),
    )
    return meta_agent, manifest, base_cfg


__all__ = [
    "MetaPortfolioAgent",
    "build_and_export_meta_portfolio",
    "compute_portfolio_weights",
    "load_meta_portfolio",
]
