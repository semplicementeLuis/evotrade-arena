#!/usr/bin/env python3
"""Headless Turbo throughput and memory/VRAM benchmark for EvoTrade Arena."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Literal, cast

import torch

from evotrade.core.config import ArenaConfig, resolve_torch_device
from evotrade.data.feed_manager import MarketDataFeed
from evotrade.ecology.runner import ArenaRunner

_EIGHT_GIB_BYTES = 8 * (1024**3)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw
    return raw * 1024


def run_benchmark(
    config_path: str | Path,
    steps: int = 120,
    warmup: int = 20,
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto",
    seed: int | None = None,
) -> dict[str, Any]:
    """Run unthrottled Headless Turbo benchmark and collect throughput + memory metrics."""
    overrides: dict[str, Any] = {"server": {"device": device, "compute_mode": "headless_turbo"}}
    cfg = ArenaConfig.from_yaml(config_path, overrides=overrides)
    eff_seed = cfg.seed if seed is None else int(seed)
    resolved_dev = resolve_torch_device(device)

    if resolved_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_dev)

    feed = MarketDataFeed.from_config(cfg, seed=eff_seed)
    runner = ArenaRunner(config=cfg, seed=eff_seed, device=resolved_dev, feed=feed)

    if warmup > 0:
        runner.run_steps(warmup)
    _sync_device(resolved_dev)

    t0 = time.perf_counter()
    if steps > 0:
        runner.run_steps(steps)
    _sync_device(resolved_dev)
    elapsed_sec = max(1e-9, time.perf_counter() - t0)

    pop_size = len(runner.population.bots)
    steps_per_sec = float(steps) / elapsed_sec
    bot_steps_per_sec = steps_per_sec * float(pop_size)

    peak_rss = _peak_rss_bytes()
    peak_vram = (
        int(torch.cuda.max_memory_allocated(resolved_dev))
        if resolved_dev.type == "cuda"
        else 0
    )

    within_budget = (peak_rss < _EIGHT_GIB_BYTES) and (peak_vram < _EIGHT_GIB_BYTES)
    return {
        "device": str(resolved_dev),
        "requested_device": device,
        "symbol": cfg.sim.symbol,
        "population_size": pop_size,
        "warmup_steps": int(warmup),
        "measured_steps": int(steps),
        "elapsed_sec": round(elapsed_sec, 6),
        "steps_per_sec": round(steps_per_sec, 4),
        "bot_steps_per_sec": round(bot_steps_per_sec, 4),
        "peak_rss_bytes": peak_rss,
        "peak_vram_bytes": peak_vram,
        "vram_budget_bytes": _EIGHT_GIB_BYTES,
        "within_8gb_budget": within_budget,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark EvoTrade Arena Headless Turbo throughput and memory/VRAM usage."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/turbo_gpu.yaml",
        help="Path to ArenaConfig YAML preset.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=120,
        help="Number of measured simulation steps.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Number of warmup steps before timing.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Target PyTorch device.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override seed.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.steps <= 0:
        raise SystemExit("--steps must be > 0")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")

    report = run_benchmark(
        config_path=args.config,
        steps=args.steps,
        warmup=args.warmup,
        device=cast(Literal["auto", "cpu", "mps", "cuda"], args.device),
        seed=args.seed,
    )
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    return 0 if report["within_8gb_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
