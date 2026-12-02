"""Atomic save, load, and listing of full EvoTrade Arena ecosystem checkpoints."""

from __future__ import annotations

import gzip
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evotrade.core.config import ArenaConfig
from evotrade.core.types import RegimeTag
from evotrade.data.feed_manager import MarketDataFeed
from evotrade.features.schema import FEATURE_SCHEMA_HASH
from evotrade.sim.constraints import resolve_pair_constraints

if TYPE_CHECKING:
    from evotrade.ecology.runner import ArenaRunner

CHECKPOINT_FORMAT_VERSION: int = 1
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_checkpoint_name(name: str) -> str:
    """Sanitize a user-provided checkpoint label into a safe single filename stem."""
    cleaned = _SAFE_NAME_RE.sub("_", str(name).strip()).strip("._-")
    return cleaned[:64] if cleaned else "checkpoint"


def _read_checkpoint_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid checkpoint payload in {path}: expected JSON object")
    return data


def _write_checkpoint_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        serialized = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        if path.suffix == ".gz":
            with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as fh:
                fh.write(serialized)
        else:
            tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_arena_checkpoint(
    runner: ArenaRunner,
    path: Path | str,
    *,
    name: str | None = None,
) -> dict[str, Any]:
    """Atomically save complete ArenaRunner state (population, Cryobank, sim, feed, controls)."""
    target = Path(path)
    if target.is_dir():
        ts_slug = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        stem = sanitize_checkpoint_name(name or f"arena_step{runner._steps_executed}_{ts_slug}")
        target = target / f"{stem}.json.gz"
    elif target.suffix not in (".gz", ".json"):
        target = target.with_suffix(".json.gz")

    label = name or target.name.removesuffix(".json.gz").removesuffix(".json")
    created_at = datetime.now(UTC).isoformat()

    runner.population.sync_accounts_to_sim(runner.sim)
    vitals = runner.population.vital_stats(runner._steps_executed)
    feed_state: dict[str, Any] | None = None
    if isinstance(runner._feed, MarketDataFeed):
        feed_state = runner._feed.get_state()

    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "name": label,
        "created_at": created_at,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "seed": int(runner.seed),
        "summary": {
            "steps_executed": int(runner._steps_executed),
            "symbol": runner.active_symbol,
            "curriculum_symbols": list(runner.curriculum_symbols),
            "population_size": len(runner.population.bots),
            "mature_count": int(vitals.get("mature_count", 0)),
            "mean_equity": float(vitals.get("mean_equity", 0.0)),
            "max_equity": float(vitals.get("max_equity", 0.0)),
            "births_total": int(runner.population.births_total),
            "deaths_total": int(runner.population.deaths_total),
            "cryobank_archived": int(runner.cryobank.total_archived()),
        },
        "config": runner.config.model_dump(mode="json"),
        "runner": {
            "steps_executed": int(runner._steps_executed),
            "active_symbol": runner.active_symbol,
            "asset_switches_total": int(runner._asset_switches_total),
            "prev_regime": None if runner._prev_regime is None else runner._prev_regime.value,
            "controls": runner.control_state.to_dict(),
            "recent_trades": list(runner._recent_trades),
        },
        "feed": feed_state,
        "sim": runner.sim.get_state(),
        "population": runner.population.get_state(),
        "cryobank": runner.cryobank.get_state(),
    }

    _write_checkpoint_json_atomic(target, payload)
    size_bytes = target.stat().st_size if target.is_file() else 0
    return {
        "name": label,
        "filename": target.name,
        "path": str(target),
        "created_at": created_at,
        "size_bytes": int(size_bytes),
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        **payload["summary"],
    }


def load_arena_checkpoint(
    runner: ArenaRunner,
    path: Path | str,
) -> dict[str, Any]:
    """Restore an existing ArenaRunner in-place from a verified checkpoint file."""
    target = Path(path)
    data = _read_checkpoint_json(target)

    fmt_ver = int(data.get("format_version", 0))
    if fmt_ver != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version={fmt_ver}, expected {CHECKPOINT_FORMAT_VERSION}"
        )

    ckpt_hash = str(data.get("feature_schema_hash", ""))
    if ckpt_hash != FEATURE_SCHEMA_HASH:
        raise ValueError(
            f"Feature schema hash mismatch: checkpoint={ckpt_hash!r}, "
            f"runtime={FEATURE_SCHEMA_HASH!r}"
        )

    # Verify config compatibility (population size must match runner)
    raw_cfg = data.get("config")
    if isinstance(raw_cfg, dict):
        ckpt_cfg = ArenaConfig.model_validate(raw_cfg)
        if ckpt_cfg.ecology.total_population != runner.config.ecology.total_population:
            raise ValueError(
                f"Population size mismatch: checkpoint={ckpt_cfg.ecology.total_population}, "
                f"runner={runner.config.ecology.total_population}"
            )

    runner_state = data.get("runner", {})
    if not isinstance(runner_state, dict):
        raise ValueError("Invalid checkpoint: missing runner state")

    # Restore population & Cryobank
    runner.population.set_state(data["population"])
    runner.cryobank.set_state(data["cryobank"])

    # Restore active symbol constraints & batched simulator state
    active_symbol = str(runner_state.get("active_symbol", runner.config.sim.symbol))
    new_constraints = resolve_pair_constraints(active_symbol, runner.config.sim)
    runner.constraints = new_constraints
    runner.sim.constraints = new_constraints
    runner.sim.set_state(data["sim"])
    runner.population.sync_accounts_from_sim(runner.sim)

    # Restore feed state if available and compatible
    feed_state = data.get("feed")
    if isinstance(feed_state, dict) and isinstance(runner.feed, MarketDataFeed):
        runner.feed.set_state(feed_state)

    # Restore runner metadata & controls
    runner._active_symbol = active_symbol
    runner._steps_executed = int(runner_state.get("steps_executed", 0))
    runner._asset_switches_total = int(runner_state.get("asset_switches_total", 0))
    prev_reg = runner_state.get("prev_regime")
    runner._prev_regime = None if prev_reg is None else RegimeTag(str(prev_reg))

    # Reset transient per-bar caches cleanly so next step evaluates causally
    runner._prev_step = None
    runner._pending_decisions = None
    runner._pending_timings = []
    runner.feature_pipeline.reset()

    runner._recent_trades.clear()
    for tr in runner_state.get("recent_trades", []):
        if isinstance(tr, dict):
            runner._recent_trades.append(dict(tr))

    ctrls = runner_state.get("controls")
    if isinstance(ctrls, dict):
        if "paused" in ctrls:
            runner.control_state.set_paused(bool(ctrls["paused"]))
        if "speed_multiplier" in ctrls:
            runner.control_state.set_speed(float(ctrls["speed_multiplier"]))
        runner.control_state.set_mutation_rates(
            small_mutation_rate=ctrls.get("small_mutation_rate"),
            large_mutation_rate=ctrls.get("large_mutation_rate"),
            crossover_rate=ctrls.get("crossover_rate"),
        )

    # Immediately publish refreshed telemetry snapshot for any attached clients
    runner._publish_restored_telemetry()

    summary = data.get("summary", {})
    return {
        "name": str(data.get("name", target.name)),
        "filename": target.name,
        "path": str(target),
        "created_at": str(data.get("created_at", "")),
        "feature_schema_hash": ckpt_hash,
        **(summary if isinstance(summary, dict) else {}),
    }


def list_checkpoints(checkpoint_dir: Path | str) -> list[dict[str, Any]]:
    """Return metadata summaries for all saved EvoTrade Arena checkpoints, newest first."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return []

    items: list[dict[str, Any]] = []
    candidates = sorted(
        [*root.glob("*.json.gz"), *root.glob("*.json")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        if path.name.startswith("."):
            continue
        try:
            data = _read_checkpoint_json(path)
            if int(data.get("format_version", 0)) != CHECKPOINT_FORMAT_VERSION:
                continue
            summary = data.get("summary", {})
            if not isinstance(summary, dict):
                summary = {}
            items.append(
                {
                    "name": str(data.get("name", path.name)),
                    "filename": path.name,
                    "path": str(path),
                    "created_at": str(data.get("created_at", "")),
                    "size_bytes": int(path.stat().st_size),
                    "feature_schema_hash": str(data.get("feature_schema_hash", "")),
                    "schema_compatible": str(data.get("feature_schema_hash", ""))
                    == FEATURE_SCHEMA_HASH,
                    "steps_executed": int(summary.get("steps_executed", 0)),
                    "symbol": str(summary.get("symbol", "")),
                    "curriculum_symbols": list(summary.get("curriculum_symbols", [])),
                    "population_size": int(summary.get("population_size", 0)),
                    "mature_count": int(summary.get("mature_count", 0)),
                    "mean_equity": float(summary.get("mean_equity", 0.0)),
                    "max_equity": float(summary.get("max_equity", 0.0)),
                    "births_total": int(summary.get("births_total", 0)),
                    "deaths_total": int(summary.get("deaths_total", 0)),
                    "cryobank_archived": int(summary.get("cryobank_archived", 0)),
                }
            )
        except Exception:
            continue
    return items


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "list_checkpoints",
    "load_arena_checkpoint",
    "sanitize_checkpoint_name",
    "save_arena_checkpoint",
]
