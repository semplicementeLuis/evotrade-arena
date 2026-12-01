"""Standalone finalist bundle exporter, schema-checked loader, and top-K selector."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from pydantic import BaseModel

from evotrade.breeds.registry import create_agent
from evotrade.core.config import ArenaConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.core.types import BreedType
from evotrade.features.schema import F_MKT, FEATURE_SCHEMA_HASH

_TORCH_BREEDS = {
    BreedType.NEURAL_NEAT,
    BreedType.MIXTURE_OF_EXPERTS,
    BreedType.HYBRID_ENSEMBLE,
}

_AGENT_RUNNER_TEMPLATE = '''#!/usr/bin/env python3
"""Standalone paper-trading runner for exported EvoTrade Arena finalist."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml


def _ensure_evotrade_on_path() -> None:
    try:
        import evotrade  # noqa: F401
        return
    except ImportError:
        pass
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "src"
        if (candidate / "evotrade").is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return


_ensure_evotrade_on_path()

from evotrade.breeds.registry import create_agent  # noqa: E402
from evotrade.core.config import ArenaConfig  # noqa: E402
from evotrade.core.interfaces import BaseAgent  # noqa: E402
from evotrade.export.paper_trader import PaperTrader, PaperTradingSummary  # noqa: E402
from evotrade.features.schema import FEATURE_SCHEMA_HASH  # noqa: E402
from evotrade.sim.constraints import resolve_pair_constraints  # noqa: E402


def load_bundle(bundle_dir: Path | str) -> tuple[BaseAgent, dict[str, Any], ArenaConfig]:
    """Load and schema-verify a finalist bundle BEFORE any exchange/network call."""
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_hash = str(manifest.get("feature_schema_hash", ""))
    if bundle_hash != FEATURE_SCHEMA_HASH:
        raise ValueError(
            f"Feature schema hash mismatch: bundle={bundle_hash!r}, "
            f"runtime={FEATURE_SCHEMA_HASH!r}"
        )

    genome: dict[str, Any] = json.loads((root / "genome.json").read_text(encoding="utf-8"))
    raw_cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8")) or {}
    arena_cfg = ArenaConfig.model_validate(raw_cfg)

    weights_path = root / "weights.pt"
    if weights_path.is_file():
        state_tensors = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state_tensors, dict) and "weights" not in genome:
            genome["weights"] = {k: v.tolist() for k, v in state_tensors.items()}

    agent = create_agent(
        breed=str(manifest["breed"]),
        bot_id=str(manifest["bot_id"]),
        seed=arena_cfg.seed,
        genome=genome,
        config=arena_cfg.breeds,
    )
    return agent, manifest, arena_cfg


def run_agent(
    bundle_dir: Path | str,
    mode: str = "dry_run",
    symbol: str | None = None,
    steps: int = 10,
    offline: bool = False,
    api_key: str | None = None,
    api_secret: str | None = None,
) -> PaperTradingSummary:
    """Verify schema hash, reconstruct finalist agent, and execute paper-trading steps."""
    agent, manifest, cfg = load_bundle(bundle_dir)
    eff_symbol = symbol or str(manifest.get("symbol", cfg.sim.symbol))
    constraints = resolve_pair_constraints(eff_symbol, cfg.sim)
    trader = PaperTrader(
        agent=agent,
        mode=mode,
        symbol=eff_symbol,
        constraints=constraints,
        initial_capital=cfg.sim.initial_capital,
        api_key=api_key,
        api_secret=api_secret,
        config=cfg,
        expected_schema_hash=str(manifest["feature_schema_hash"]),
        offline=offline,
    )
    return trader.run(max_steps=steps, steps=steps)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run exported EvoTrade Arena finalist.")
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to finalist bundle directory.",
    )
    parser.add_argument(
        "--mode",
        choices=["dry_run", "binance_testnet", "binance_demo", "bybit_demo", "bybit_testnet"],
        default="dry_run",
        help="Paper-trading execution mode.",
    )
    parser.add_argument("--symbol", default=None, help="Trading symbol override (e.g. BTC/USDT).")
    parser.add_argument("--steps", type=int, default=10, help="Number of 1m steps to execute.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use committed offline fixture bars in dry_run mode.",
    )
    parser.add_argument("--api-key", default=None, help="Exchange API key (or EVOTRADE_API_KEY).")
    parser.add_argument(
        "--api-secret", default=None, help="Exchange API secret (or EVOTRADE_API_SECRET)."
    )
    args = parser.parse_args(argv)

    try:
        summary = run_agent(
            bundle_dir=args.bundle_dir,
            mode=args.mode,
            symbol=args.symbol,
            steps=args.steps,
            offline=args.offline,
            api_key=args.api_key,
            api_secret=args.api_secret,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "bot_id": summary.bot_id,
                "mode": summary.mode,
                "symbol": summary.symbol,
                "schema_hash": summary.schema_hash,
                "steps_executed": summary.steps_executed,
                "final_equity": summary.final_equity,
                "total_trades": summary.total_trades,
                "orders_submitted": summary.orders_submitted,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _to_json_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Expected dict or BaseModel, got {type(obj).__name__}")


def _coerce_config(config: ArenaConfig | dict[str, Any] | None) -> ArenaConfig:
    if config is None:
        return ArenaConfig()
    if isinstance(config, ArenaConfig):
        return config
    return ArenaConfig.model_validate(config)


def export_finalist(
    agent: BaseAgent,
    config: ArenaConfig | dict[str, Any] | None = None,
    validation_report: dict[str, Any] | BaseModel | None = None,
    output_dir: Path | str | None = None,
    schema_hash: str | None = None,
    *,
    export_dir: Path | str | None = None,
) -> Path:
    """Export a validated BaseAgent into a standalone paper-trading finalist bundle."""
    target_root = Path(
        output_dir if output_dir is not None else (export_dir or "exports/finalists")
    )
    bundle_dir = target_root / agent.bot_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    arena_cfg = _coerce_config(config)
    eff_hash = schema_hash if schema_hash is not None else FEATURE_SCHEMA_HASH
    genome = agent.export_genome()
    report_dict = (
        _to_json_dict(validation_report) if validation_report is not None else {"passed": True}
    )

    weights_file: str | None = None
    raw_weights = genome.get("weights")
    if (agent.breed in _TORCH_BREEDS or isinstance(raw_weights, dict)) and isinstance(
        raw_weights, dict
    ):
        tensor_dict = {
            str(k): torch.as_tensor(v, dtype=torch.float32)
            for k, v in raw_weights.items()
        }
        torch.save(tensor_dict, bundle_dir / "weights.pt")
        weights_file = "weights.pt"

    manifest = {
        "bot_id": agent.bot_id,
        "breed": agent.breed.value,
        "symbol": arena_cfg.sim.symbol,
        "feature_schema_hash": eff_hash,
        "num_features": F_MKT,
        "required_window": int(agent.required_window),
        "timing_genes": {
            "cooldown_candles": int(agent.timing_genes.cooldown_candles),
            "min_hold_candles": int(agent.timing_genes.min_hold_candles),
            "max_hold_candles": int(agent.timing_genes.max_hold_candles),
        },
        "weights_file": weights_file,
        "validation_passed": bool(report_dict.get("passed", False)),
        "dsr": float(report_dict.get("dsr", 0.0)),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }

    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "genome.json").write_text(json.dumps(genome, indent=2), encoding="utf-8")
    (bundle_dir / "config.yaml").write_text(
        yaml.safe_dump(arena_cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    (bundle_dir / "validation_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )

    runner_path = bundle_dir / "agent_runner.py"
    runner_path.write_text(_AGENT_RUNNER_TEMPLATE, encoding="utf-8")
    os.chmod(runner_path, 0o755)

    readme_text = (
        f"# EvoTrade Arena Finalist: {agent.bot_id}\n\n"
        f"- **Breed**: `{agent.breed.value}`\n"
        f"- **Primary Symbol**: `{arena_cfg.sim.symbol}`\n"
        f"- **Feature Schema Hash**: `{eff_hash}`\n"
        f"- **Validation Passed**: `{manifest['validation_passed']}` "
        f"(DSR: `{manifest['dsr']:.4f}`)\n\n"
        "## Quickstart\n"
        "```bash\n"
        "# Live Public Dry-Run (no API keys required)\n"
        "python agent_runner.py --mode dry_run --steps 10\n\n"
        "# Offline fixture dry-run\n"
        "python agent_runner.py --mode dry_run --offline --steps 10\n\n"
        "# Binance USDT-M Testnet / Bybit Demo\n"
        "EVOTRADE_API_KEY=... EVOTRADE_API_SECRET=... "
        "python agent_runner.py --mode binance_testnet --steps 10\n"
        "```\n"
    )
    (bundle_dir / "README.md").write_text(readme_text, encoding="utf-8")
    return bundle_dir


export_finalist_bundle = export_finalist


def load_finalist_bundle(bundle_dir: Path | str) -> tuple[BaseAgent, dict[str, Any], ArenaConfig]:
    """Load an exported finalist bundle, failing fast on feature_schema_hash mismatch."""
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_hash = str(manifest.get("feature_schema_hash", ""))
    if bundle_hash != FEATURE_SCHEMA_HASH:
        raise ValueError(
            f"Feature schema hash mismatch: bundle={bundle_hash!r}, "
            f"runtime={FEATURE_SCHEMA_HASH!r}"
        )

    genome: dict[str, Any] = json.loads((root / "genome.json").read_text(encoding="utf-8"))
    raw_cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8")) or {}
    arena_cfg = ArenaConfig.model_validate(raw_cfg)

    weights_path = root / "weights.pt"
    if weights_path.is_file():
        tensors = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(tensors, dict) and "weights" not in genome:
            genome["weights"] = {str(k): v.tolist() for k, v in tensors.items()}

    agent = create_agent(
        breed=str(manifest["breed"]),
        bot_id=str(manifest["bot_id"]),
        seed=arena_cfg.seed,
        genome=genome,
        config=arena_cfg.breeds,
    )
    return agent, manifest, arena_cfg


def list_exported_finalists(output_dir: Path | str = "exports/finalists") -> list[dict[str, Any]]:
    """List exported finalist bundle summaries (helper for M4B /api/finalists)."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        manifest_path = child / "manifest.json"
        if not child.is_dir() or not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        val_path = child / "validation_report.json"
        val_report = json.loads(val_path.read_text(encoding="utf-8")) if val_path.is_file() else {}
        entries.append(
            {
                "bot_id": manifest.get("bot_id", child.name),
                "breed": manifest.get("breed"),
                "symbol": manifest.get("symbol"),
                "feature_schema_hash": manifest.get("feature_schema_hash"),
                "validation_passed": manifest.get("validation_passed", False),
                "dsr": manifest.get("dsr", 0.0),
                "bundle_dir": str(child),
                "validation_report": val_report,
            }
        )
    return entries


def select_and_export_finalists(
    candidates_and_reports: Sequence[tuple[BaseAgent, dict[str, Any] | BaseModel]],
    config: ArenaConfig,
    output_dir: Path | str = "exports/finalists",
    min_k: int | None = None,
    top_k: int | None = None,
    schema_hash: str | None = None,
) -> list[Path]:
    """Select top 3..5 validated finalists and export standalone bundles."""
    eff_min_k = min_k if min_k is not None else config.validation.export_min_k
    eff_top_k = top_k if top_k is not None else config.validation.export_top_k
    eff_top_k = max(eff_min_k, eff_top_k)

    validated: list[tuple[float, float, BaseAgent, dict[str, Any]]] = []
    for agent, report in candidates_and_reports:
        r_dict = _to_json_dict(report)
        if not bool(r_dict.get("passed", False)):
            continue
        dsr = float(r_dict.get("dsr", 0.0))
        s1 = r_dict.get("stage1", {})
        sharpe = float(s1.get("oos_sharpe", 0.0)) if isinstance(s1, dict) else 0.0
        validated.append((dsr, sharpe, agent, r_dict))

    validated.sort(key=lambda item: (item[0], item[1], item[2].bot_id), reverse=True)
    chosen = validated[:eff_top_k]

    exported: list[Path] = []
    for _, _, agent, r_dict in chosen:
        exported.append(
            export_finalist(
                agent=agent,
                config=config,
                validation_report=r_dict,
                output_dir=output_dir,
                schema_hash=schema_hash,
            )
        )
    return exported


__all__ = [
    "export_finalist",
    "export_finalist_bundle",
    "list_exported_finalists",
    "load_finalist_bundle",
    "select_and_export_finalists",
]
