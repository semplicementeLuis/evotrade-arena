#!/usr/bin/env python3
"""Run EvoTrade Arena in Headless Turbo or Single-Port LAN Live Stream mode."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from evotrade.core.config import ArenaConfig, load_config  # noqa: E402
from evotrade.data.feed_manager import MarketDataFeed  # noqa: E402
from evotrade.ecology.rounds import EpisodicRoundEngine  # noqa: E402
from evotrade.ecology.runner import ArenaRunner  # noqa: E402
from evotrade.ecology.tracker import ExperimentTracker  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for scripts/run_arena.py."""
    parser = argparse.ArgumentParser(
        description="Run EvoTrade Arena (headless_turbo or live_stream LAN dashboard)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to Arena YAML configuration (default: configs/default.yaml if present).",
    )
    parser.add_argument(
        "--mode",
        choices=["headless_turbo", "live_stream"],
        default=None,
        help="Execution mode override (defaults to server.compute_mode in config).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of 1m steps to execute in headless_turbo mode (default: 200).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Number of episodic rounds to run in headless_turbo mode (enables rounds mode).",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default=None,
        help="Candle timeframe override for rounds mode (e.g. 1m, 5m, 10m, 15m, 1h, 4h, 1d).",
    )
    parser.add_argument(
        "--period-days",
        type=float,
        default=None,
        help="Round period in days override for rounds mode (e.g. 7, 30, 90).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="LAN server bind host override in live_stream mode (default from config).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="LAN server bind port override in live_stream mode (default from config).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default=None,
        help="PyTorch compute device override.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic random seed override.",
    )
    parser.add_argument(
        "--ws-hz",
        type=float,
        default=None,
        help="WebSocket telemetry broadcast frequency in Hz (clamped to 10-15 Hz).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Enable offline fixture fallback without remote network calls.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a saved checkpoint (.json.gz/.json) to resume evolution from.",
    )
    parser.add_argument(
        "--save-checkpoint",
        type=Path,
        default=None,
        help="Save a checkpoint at the end of a headless_turbo run (file or directory).",
    )
    parser.add_argument(
        "--auto-checkpoint-steps",
        type=int,
        default=None,
        help="Automatically save a rolling checkpoint every N steps (0 disables).",
    )
    parser.add_argument(
        "--curriculum-symbols",
        type=str,
        default=None,
        help=(
            "Comma-separated symbols for multi-asset curriculum "
            "(e.g. BTC/USDT,ETH/USDT,SOL/USDT)."
        ),
    )
    parser.add_argument(
        "--track-experiment",
        action="store_true",
        help="Record headless_turbo run summary and config in SQLite Experiment Tracker.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional label for the tracked experiment run.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print headless_turbo run summary as JSON.",
    )
    return parser


def run_arena(
    *,
    config_path: Path | str | None = None,
    mode: str | None = None,
    steps: int | None = None,
    rounds_count: int | None = None,
    timeframe: str | None = None,
    period_days: float | None = None,
    host: str | None = None,
    port: int | None = None,
    device: str | None = None,
    seed: int | None = None,
    ws_hz: float | None = None,
    offline: bool = False,
    resume_path: Path | str | None = None,
    save_checkpoint_path: Path | str | None = None,
    auto_checkpoint_steps: int | None = None,
    curriculum_symbols: str | None = None,
    track_experiment: bool = False,
    experiment_name: str | None = None,
    json_output: bool = False,
) -> int:
    """Execute EvoTrade Arena in headless_turbo or live_stream mode."""
    overrides: dict[str, Any] = {}
    if offline:
        overrides["data.offline_fallback"] = True
    if seed is not None:
        overrides["seed"] = int(seed)
    if device is not None:
        overrides["server.device"] = str(device)
    if mode is not None:
        overrides["server.compute_mode"] = str(mode)
    if host is not None:
        overrides["server.host"] = str(host)
    if port is not None:
        overrides["server.port"] = int(port)
    if ws_hz is not None:
        overrides["server.ws_hz"] = float(ws_hz)
    if auto_checkpoint_steps is not None:
        overrides["server.auto_checkpoint_steps"] = int(auto_checkpoint_steps)
    if rounds_count is not None and rounds_count > 0:
        overrides["rounds.enabled"] = True
    if timeframe is not None:
        overrides["rounds.timeframe"] = str(timeframe)
    if period_days is not None:
        overrides["rounds.period_days"] = float(period_days)
    if curriculum_symbols:
        syms = [s.strip() for s in curriculum_symbols.split(",") if s.strip()]
        if syms:
            overrides["data.curriculum_symbols"] = syms
            overrides["data.symbol"] = syms[0]
            overrides["sim.symbol"] = syms[0]
            overrides["rounds.symbols"] = syms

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
    eff_mode = mode if mode is not None else cfg.server.compute_mode

    if eff_mode == "headless_turbo":
        eff_steps = 200 if steps is None else int(steps)
        if eff_steps < 0:
            raise ValueError(f"--steps must be >= 0, got {eff_steps}")

        feed = MarketDataFeed.from_config(cfg, seed=cfg.seed)
        runner = ArenaRunner(
            config=cfg,
            seed=cfg.seed,
            device=cfg.server.device,
            feed=feed,
        )
        if resume_path is not None:
            runner.load_checkpoint(resume_path)
        t0 = time.perf_counter()
        exhausted = False
        rounds_summary: dict[str, Any] | None = None
        if cfg.rounds.enabled and (rounds_count is not None or steps is None):
            n_rounds = int(rounds_count) if rounds_count is not None else 3
            engine = EpisodicRoundEngine(runner, cfg.rounds)
            for _ in range(max(1, n_rounds)):
                engine.complete_current_round_turbo()
            rounds_summary = engine.get_status()
        else:
            for i in range(eff_steps):
                try:
                    runner.step(publish_telemetry=(i == eff_steps - 1))
                except StopIteration:
                    exhausted = True
                    break
        elapsed_sec = max(1e-9, time.perf_counter() - t0)
        saved_ckpt: dict[str, Any] | None = None
        if save_checkpoint_path is not None:
            saved_ckpt = runner.save_checkpoint(save_checkpoint_path)
        tel = runner.get_telemetry()
        vitals = tel.get("vital_stats", {})
        summary: dict[str, Any] = {
            "mode": "headless_turbo",
            "symbol": str(tel.get("symbol", cfg.sim.symbol)),
            "curriculum_symbols": list(tel.get("curriculum_symbols", [cfg.sim.symbol])),
            "device": str(runner.device),
            "steps_executed": int(tel.get("steps_executed", 0)),
            "exhausted": exhausted,
            "elapsed_sec": round(elapsed_sec, 6),
            "steps_per_sec": round(float(tel.get("steps_executed", 0)) / elapsed_sec, 4),
            "population_size": int(tel.get("population_size", 0)),
            "mature_count": int(vitals.get("mature_count", 0)),
            "mean_equity": float(vitals.get("mean_equity", 0.0)),
            "max_equity": float(vitals.get("max_equity", 0.0)),
            "births_total": int(tel.get("births_total", 0)),
            "deaths_total": int(tel.get("deaths_total", 0)),
        }
        if saved_ckpt is not None:
            summary["checkpoint"] = saved_ckpt
        if rounds_summary is not None:
            summary["rounds_completed"] = len(rounds_summary.get("history", []))
            summary["rounds_history"] = rounds_summary.get("history", [])
        if track_experiment:
            tracker = ExperimentTracker()
            exp_rec = tracker.record_run(
                name=experiment_name,
                mode="headless_turbo",
                symbol=str(summary["symbol"]),
                curriculum_symbols=list(summary["curriculum_symbols"]),
                device=str(summary["device"]),
                seed=cfg.seed,
                steps_executed=int(summary["steps_executed"]),
                population_size=int(summary["population_size"]),
                mature_count=int(summary["mature_count"]),
                mean_equity=float(summary["mean_equity"]),
                max_equity=float(summary["max_equity"]),
                births_total=int(summary["births_total"]),
                deaths_total=int(summary["deaths_total"]),
                cryobank_archived=int(runner.cryobank.total_archived()),
                config=cfg.model_dump(mode="json"),
            )
            summary["experiment_run_id"] = exp_rec["run_id"]
        if json_output:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"EvoTrade Arena [headless_turbo] | symbol={summary['symbol']} | "
                f"device={summary['device']} | steps={summary['steps_executed']} | "
                f"rate={summary['steps_per_sec']:.2f} steps/s | "
                f"mature={summary['mature_count']} | mean_eq={summary['mean_equity']:.2f}"
            )
        return 0

    import uvicorn

    from evotrade.dashboard.app import create_app

    injected_runner: ArenaRunner | None = None
    if resume_path is not None:
        feed = MarketDataFeed.from_config(cfg, seed=cfg.seed)
        injected_runner = ArenaRunner(
            config=cfg,
            seed=cfg.seed,
            device=cfg.server.device,
            feed=feed,
        )
        injected_runner.load_checkpoint(resume_path)

    app = create_app(
        config=cfg,
        offline=offline,
        runner=injected_runner,
        ws_hz=ws_hz,
    )
    uvicorn.run(
        app,
        host=cfg.server.host,
        port=cfg.server.port,
        log_level="info",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scripts/run_arena.py."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_arena(
            config_path=args.config,
            mode=args.mode,
            steps=args.steps,
            rounds_count=args.rounds,
            timeframe=args.timeframe,
            period_days=args.period_days,
            host=args.host,
            port=args.port,
            device=args.device,
            seed=args.seed,
            ws_hz=args.ws_hz,
            offline=args.offline,
            resume_path=args.resume,
            save_checkpoint_path=args.save_checkpoint,
            auto_checkpoint_steps=args.auto_checkpoint_steps,
            curriculum_symbols=args.curriculum_symbols,
            track_experiment=args.track_experiment,
            experiment_name=args.experiment_name,
            json_output=args.json,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
