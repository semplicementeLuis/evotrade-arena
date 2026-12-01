#!/usr/bin/env python3
"""Run 3-stage validation on Arena candidates and export standalone finalist bundles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evotrade.breeds.genome_ops import genome_hash  # noqa: E402
from evotrade.breeds.registry import create_agent  # noqa: E402
from evotrade.core.config import ArenaConfig, load_config  # noqa: E402
from evotrade.core.interfaces import BaseAgent  # noqa: E402
from evotrade.data.feed_manager import MarketDataFeed  # noqa: E402
from evotrade.ecology.runner import ArenaRunner  # noqa: E402
from evotrade.export.exporter import select_and_export_finalists  # noqa: E402
from evotrade.features.schema import FEATURE_SCHEMA_HASH  # noqa: E402
from evotrade.validation.pipeline import (  # noqa: E402
    FinalistValidationReport,
    ValidationPipeline,
)


def collect_candidates(
    runner: ArenaRunner,
    limit: int = 12,
) -> list[BaseAgent]:
    """Collect deduplicated top mature, living, and Cryobank candidate agents."""
    seen_hashes: set[str] = set()
    candidates: list[BaseAgent] = []

    sorted_bots = sorted(
        runner.population.bots,
        key=lambda b: (1 if b.mature else 0, b.fitness, b.account.equity),
        reverse=True,
    )
    for bot in sorted_bots:
        if bot.genome_hash in seen_hashes:
            continue
        seen_hashes.add(bot.genome_hash)
        candidates.append(bot.agent)
        if len(candidates) >= limit:
            return candidates

    for entry in runner.cryobank.get_entries():
        g_hash = entry.genome_hash or genome_hash(entry.genome)
        if g_hash in seen_hashes:
            continue
        seen_hashes.add(g_hash)
        agent = create_agent(
            breed=entry.breed,
            bot_id=entry.bot_id,
            seed=runner.seed,
            genome=entry.genome,
            config=runner.config.breeds,
        )
        candidates.append(agent)
        if len(candidates) >= limit:
            break
    return candidates


def run_validate_and_export(
    config_path: Path | str | None = None,
    output_dir: Path | str = Path("exports/finalists"),
    offline: bool = False,
    steps: int = 240,
    seed: int | None = None,
    device: str | None = None,
    min_k: int | None = None,
    top_k: int | None = None,
    candidate_limit: int = 12,
    validation_bars: int = 2400,
) -> dict[str, Any]:
    """Execute Arena evolution, 3-stage validation, and finalist bundle export."""
    overrides: dict[str, Any] = {}
    if offline:
        overrides["data.offline_fallback"] = True
        overrides["data.exhaustion_policy"] = "synthetic_continuation"
    if seed is not None:
        overrides["seed"] = int(seed)
    if device is not None:
        overrides["server.device"] = str(device)

    resolved_path: Path | None
    if config_path is not None:
        cfg_path_obj = Path(config_path)
        if not cfg_path_obj.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path_obj}")
        resolved_path = cfg_path_obj
    else:
        default_cfg = Path("configs/default.yaml")
        resolved_path = default_cfg if default_cfg.is_file() else None
    cfg: ArenaConfig = load_config(resolved_path, overrides=overrides or None)
    eff_seed = cfg.seed if seed is None else int(seed)
    eff_device = device if device is not None else cfg.server.device

    feed = MarketDataFeed.from_config(cfg, seed=eff_seed)
    runner = ArenaRunner(
        config=cfg,
        seed=eff_seed,
        device=eff_device,
        feed=feed,
    )
    if steps > 0:
        runner.run_steps(steps)

    candidates = collect_candidates(runner, limit=max(1, int(candidate_limit)))
    pipeline = ValidationPipeline(config=cfg)
    windows = pipeline.build_windows(
        total_bars=max(2400, int(validation_bars)),
        seed=eff_seed,
        offline=offline,
    )
    n_trials = max(len(candidates), int(runner.population.births_total), 1)

    results: list[tuple[BaseAgent, FinalistValidationReport]] = []
    for agent in candidates:
        report = pipeline.validate_agent(
            agent=agent,
            step_views_by_symbol=windows,
            n_trials=n_trials,
            seed=eff_seed,
            offline=offline,
        )
        results.append((agent, report))

    exported_paths = select_and_export_finalists(
        candidates_and_reports=results,
        config=cfg,
        output_dir=output_dir,
        min_k=min_k,
        top_k=top_k,
        schema_hash=FEATURE_SCHEMA_HASH,
    )

    return {
        "schema_hash": FEATURE_SCHEMA_HASH,
        "steps_executed": int(steps),
        "candidates_evaluated": len(results),
        "candidates_passed": sum(1 for _, rep in results if rep.passed),
        "exported_count": len(exported_paths),
        "exported_bundles": [str(p) for p in exported_paths],
        "reports": [
            {
                "bot_id": agent.bot_id,
                "breed": agent.breed.value,
                "passed": rep.passed,
                "dsr": rep.dsr,
                "failed_checks": rep.failed_checks,
            }
            for agent, rep in results
        ],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run EvoTrade Arena 3-stage validation and export finalist bundles."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to Arena YAML config (default: configs/default.yaml if present).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exports/finalists"),
        help="Target directory for exported finalist bundles (default: exports/finalists).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline fixture + synthetic continuation without network calls.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=240,
        help="Arena warm-up steps before candidate extraction (default: 240).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic seed override.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default=None,
        help="PyTorch execution device override.",
    )
    parser.add_argument(
        "--min-k",
        type=int,
        default=None,
        help="Minimum target number of finalists to export.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum number of top validated finalists to export.",
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=12,
        help="Maximum number of top Arena/Cryobank candidates to validate.",
    )
    parser.add_argument(
        "--validation-bars",
        type=int,
        default=2400,
        help="Number of contiguous 1m bars per validation window (default: 2400).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON summary to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_validate_and_export(
            config_path=args.config,
            output_dir=args.output_dir,
            offline=args.offline,
            steps=args.steps,
            seed=args.seed,
            device=args.device,
            min_k=args.min_k,
            top_k=args.top_k,
            candidate_limit=args.candidate_limit,
            validation_bars=args.validation_bars,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Evaluated {summary['candidates_evaluated']} candidates | "
            f"Passed: {summary['candidates_passed']} | "
            f"Exported: {summary['exported_count']} -> {args.output_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
