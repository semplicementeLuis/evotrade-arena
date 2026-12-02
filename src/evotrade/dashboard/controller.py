"""Thread-safe DashboardController bridging ArenaRunner, live controls, WS, and validation."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from evotrade.breeds.genome_ops import genome_hash
from evotrade.breeds.registry import create_agent
from evotrade.core.config import ArenaConfig, RoundsConfig, SyntheticParamsConfig
from evotrade.core.interfaces import BaseAgent
from evotrade.data.timeframe_utils import estimate_round_duration, normalize_timeframe
from evotrade.ecology.checkpoint import (
    list_checkpoints as list_saved_checkpoints,
)
from evotrade.ecology.checkpoint import (
    sanitize_checkpoint_name,
)
from evotrade.ecology.rounds import EpisodicRoundEngine
from evotrade.ecology.runner import ArenaRunner
from evotrade.ecology.tracker import ExperimentTracker
from evotrade.export.exporter import list_exported_finalists, select_and_export_finalists
from evotrade.export.live_paper import LivePaperTradingManager
from evotrade.export.meta_portfolio import build_and_export_meta_portfolio
from evotrade.export.notifier import WebhookNotifier
from evotrade.features.schema import FEATURE_SCHEMA_HASH
from evotrade.validation.pipeline import FinalistValidationReport, ValidationPipeline

from .schemas import (
    AlertConfigRequest,
    ExperimentSnapshotRequest,
    MetaPortfolioBuildRequest,
    PaperStartRequest,
    RoundsConfigureRequest,
    ValidationRunRequest,
)


class UnsupportedModeError(ValueError):
    """Raised when an operation is invalid for the active data feed mode."""


def sanitize_telemetry_json(value: Any, *, nonfinite_fallback: Any = 0.0) -> Any:
    """Recursively sanitize non-finite floats and NumPy scalars for RFC-8259 JSON."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return nonfinite_fallback
        return fval
    if isinstance(value, np.ndarray):
        return [
            sanitize_telemetry_json(item, nonfinite_fallback=nonfinite_fallback)
            for item in value.tolist()
        ]
    if isinstance(value, dict):
        return {
            str(k): sanitize_telemetry_json(v, nonfinite_fallback=nonfinite_fallback)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            sanitize_telemetry_json(item, nonfinite_fallback=nonfinite_fallback)
            for item in value
        ]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, BaseException):
        return str(value)
    return value


class DashboardController:
    """Thread-safe runtime controller for FastAPI REST, WebSocket, and background stepping."""

    def __init__(
        self,
        config: ArenaConfig | None = None,
        *,
        offline: bool = False,
        runner: ArenaRunner | None = None,
        export_dir: Path | str = "exports/finalists",
        checkpoint_dir: Path | str | None = None,
        experiments_db: Path | str = "data/experiments.db",
        auto_step: bool = True,
        max_candle_history: int = 500,
    ) -> None:
        base_cfg = config if config is not None else ArenaConfig()
        if offline:
            cfg_dict = base_cfg.model_dump()
            cfg_dict["data"]["offline_fallback"] = True
            self.config = ArenaConfig.model_validate(cfg_dict)
        else:
            self.config = base_cfg.model_copy(deep=True)

        self.offline = bool(offline)
        self.export_dir = Path(export_dir)
        self.checkpoint_dir = Path(
            checkpoint_dir if checkpoint_dir is not None else self.config.server.checkpoint_dir
        )
        self.tracker = ExperimentTracker(db_path=experiments_db)
        self.notifier = WebhookNotifier()
        self.paper_manager = LivePaperTradingManager(
            export_dir=self.export_dir,
            notifier=self.notifier,
        )
        self.auto_step = bool(auto_step)
        self.runner = runner if runner is not None else ArenaRunner(config=self.config)

        self._step_lock = threading.RLock()
        self._candles_lock = threading.RLock()
        self._ws_lock = threading.RLock()
        self._validation_lock = threading.RLock()

        self._candles: deque[dict[str, Any]] = deque(maxlen=max(32, int(max_candle_history)))
        self._last_candle_symbol: str = self.runner.active_symbol
        self._last_round_number: int = 0
        self._measured_sps: float = 20.0
        self._last_notified_regime: str = "sideways"
        self._synthetic_params: SyntheticParamsConfig = self.config.data.synthetic.model_copy(
            deep=True
        )
        self._ws_clients: int = 0
        self._exhausted: bool = False
        self.round_engine: EpisodicRoundEngine | None = None
        if self.config.rounds.enabled:
            self.round_engine = EpisodicRoundEngine(self.runner, self.config.rounds)
            self._last_candle_symbol = self.runner.active_symbol
            self._last_round_number = self.round_engine.round_number

        self._stop_event = threading.Event()
        self._step_thread: threading.Thread | None = None
        self._validation_thread: threading.Thread | None = None
        self._validation_state: dict[str, Any] = {
            "status": "idle",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "summary": None,
        }

        # Seed candle history if the injected runner already produced a candle
        initial_snap = self.runner.telemetry_buffer.get_snapshot()
        initial_candle = initial_snap.get("payload", {}).get("candle")
        if isinstance(initial_candle, dict):
            self._candles.append(copy.deepcopy(initial_candle))

    def start(self) -> None:
        """Start background live simulation loop when auto_step is enabled."""
        if not self.auto_step:
            return
        with self._step_lock:
            if self._step_thread is not None and self._step_thread.is_alive():
                return
            self._stop_event.clear()
            self._step_thread = threading.Thread(
                target=self._step_loop,
                name="evotrade-dashboard-stepper",
                daemon=True,
            )
            self._step_thread.start()

    def stop(self) -> None:
        """Signal background simulation and paper-trading loops to stop."""
        self._stop_event.set()
        thread = self._step_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._step_thread = None
        self.paper_manager.stop()

    def _update_measured_sps(self, steps: int, elapsed_sec: float) -> None:
        if steps <= 0 or elapsed_sec <= 1e-6:
            return
        instant = min(2000.0, max(0.5, float(steps) / float(elapsed_sec)))
        self._measured_sps = 0.75 * self._measured_sps + 0.25 * instant

    def _step_round_batch(self, batch_size: int) -> dict[str, Any] | None:
        """Advance EpisodicRoundEngine by up to `batch_size` bars in Turbo mode."""
        t0 = time.perf_counter()
        executed = 0
        tel: dict[str, Any] | None = None
        new_candles: list[dict[str, Any]] = []
        round_switched = False
        with self._step_lock:
            engine = self.round_engine
            if engine is None:
                return None
            prev_round_num = engine.round_number
            win = engine.current_window
            if win is not None:
                remaining = max(1, len(win.round_bars) - engine._bar_cursor)
                eff_batch = min(max(1, int(batch_size)), remaining)
            else:
                eff_batch = max(1, int(batch_size))

            for idx in range(eff_batch):
                is_last = idx == (eff_batch - 1)
                tel_out, round_done = engine.step(
                    publish_telemetry=is_last,
                    measured_steps_per_sec=self._measured_sps,
                )
                executed += 1
                if engine.last_bar is not None:
                    new_candles.append(EpisodicRoundEngine.bar_to_candle_dict(engine.last_bar))
                if round_done:
                    round_switched = True
                    if tel_out is None:
                        tel_out = self.runner.get_telemetry()
                    tel = tel_out
                    break
                if is_last:
                    tel = tel_out

            curr_round_num = engine.round_number
            curr_sym = self.runner.active_symbol
            if curr_round_num != prev_round_num:
                round_switched = True

        self._update_measured_sps(executed, time.perf_counter() - t0)

        with self._candles_lock:
            if round_switched or curr_round_num != self._last_round_number:
                self._candles.clear()
                self._last_round_number = curr_round_num
                self._last_candle_symbol = curr_sym
            else:
                if curr_sym != self._last_candle_symbol:
                    self._candles.clear()
                    self._last_candle_symbol = curr_sym
                for c in new_candles:
                    self._candles.append(c)

        if round_switched or len(new_candles) > 1:
            self.runner.telemetry_buffer.publish_patch(
                {"recent_candles": self.get_recent_candles()}
            )
        return tel

    def step_once(self) -> dict[str, Any] | None:
        """Execute a single ArenaRunner or EpisodicRoundEngine step safely under _step_lock."""
        t0 = time.perf_counter()
        round_switched = False
        curr_round_num = self._last_round_number
        with self._step_lock:
            if self.round_engine is not None:
                prev_round_num = self.round_engine.round_number
                tel_opt, round_done = self.round_engine.step(
                    publish_telemetry=True,
                    measured_steps_per_sec=self._measured_sps,
                )
                curr_round_num = self.round_engine.round_number
                round_switched = round_done or (curr_round_num != prev_round_num)
                tel = tel_opt if tel_opt is not None else self.runner.get_telemetry()
            else:
                try:
                    tel = self.runner.step()
                except StopIteration:
                    self._exhausted = True
                    self.runner.control_state.set_paused(True)
                    self._publish_control_patch(include_synthetic=False)
                    return None
        self._update_measured_sps(1, time.perf_counter() - t0)

        candle = tel.get("candle")
        step_sym = str(tel.get("symbol", self._last_candle_symbol))
        if isinstance(candle, dict):
            switched = False
            with self._candles_lock:
                if round_switched or curr_round_num != self._last_round_number:
                    self._candles.clear()
                    self._last_round_number = curr_round_num
                    self._last_candle_symbol = step_sym
                    switched = True
                elif step_sym != self._last_candle_symbol:
                    self._candles.clear()
                    self._last_candle_symbol = step_sym
                    switched = True
                if not round_switched:
                    self._candles.append(copy.deepcopy(candle))
            if switched:
                self.runner.telemetry_buffer.publish_patch(
                    {"recent_candles": self.get_recent_candles()}
                )
        regime_val = str(tel.get("regime", "sideways"))
        if regime_val == "high_vol_crash" and self._last_notified_regime != "high_vol_crash":
            self.notifier.send(
                event="crash_regime",
                title=f"Regime HIGH_VOL_CRASH rilevato su {step_sym}",
                message=f"Step #{tel.get('step_idx', 0)} · Cryobank re-iniezioni attive",
                details={"symbol": step_sym, "step_idx": tel.get("step_idx", 0)},
            )
        self._last_notified_regime = regime_val
        return tel

    def _step_loop(self) -> None:
        while not self._stop_event.is_set():
            ctrl = self.runner.control_state
            if ctrl.paused or self._exhausted:
                self._stop_event.wait(0.05)
                continue

            engine = self.round_engine
            if engine is not None and engine.rounds_cfg.turbo_round:
                # Batch 15 bars without telemetry overhead for 4-8x throughput while updating UI
                self._step_round_batch(batch_size=15)
                self._stop_event.wait(0.005)
                continue

            self.step_once()
            if self._exhausted:
                continue

            speed = max(0.01, float(ctrl.speed_multiplier))
            delay = 0.001 if speed >= 50.0 else min(0.5, max(0.002, 0.05 / speed))
            self._stop_event.wait(delay)

    def increment_ws_clients(self) -> int:
        with self._ws_lock:
            self._ws_clients += 1
            return self._ws_clients

    def decrement_ws_clients(self) -> int:
        with self._ws_lock:
            self._ws_clients = max(0, self._ws_clients - 1)
            return self._ws_clients

    @property
    def ws_clients(self) -> int:
        with self._ws_lock:
            return self._ws_clients

    def get_recent_candles(self) -> list[dict[str, Any]]:
        with self._candles_lock:
            return copy.deepcopy(list(self._candles))

    def _enrich_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload["recent_candles"] = self.get_recent_candles()
        payload["data_mode"] = self.config.data.mode
        payload["schema_hash"] = FEATURE_SCHEMA_HASH
        with self._step_lock:
            payload["exhausted"] = self._exhausted
            payload["controls"] = self.runner.control_state.to_dict()
            payload["synthetic_params"] = self._synthetic_params.model_dump(mode="json")
            payload["round_status"] = self.get_round_status()
        return payload

    def _publish_control_patch(self, *, include_synthetic: bool = False) -> None:
        with self._step_lock:
            patch: dict[str, Any] = {
                "controls": self.runner.control_state.to_dict(),
                "exhausted": self._exhausted,
            }
            if include_synthetic:
                patch["synthetic_params"] = self._synthetic_params.model_dump(mode="json")
            self.runner.telemetry_buffer.publish_patch(patch)

    def get_snapshot(self) -> dict[str, Any]:
        """Return enriched telemetry snapshot frame."""
        frame = self.runner.telemetry_buffer.get_snapshot()
        payload = frame.get("payload")
        if isinstance(payload, dict):
            self._enrich_payload(payload)
        sanitized: dict[str, Any] = sanitize_telemetry_json(frame)
        return sanitized

    def get_delta(self, since_seq: int) -> dict[str, Any]:
        """Return coalesced delta frame or enriched snapshot on resync."""
        frame = self.runner.telemetry_buffer.get_delta(since_seq)
        if frame.get("type") == "snapshot":
            payload = frame.get("payload")
            if isinstance(payload, dict):
                self._enrich_payload(payload)
        sanitized: dict[str, Any] = sanitize_telemetry_json(frame)
        return sanitized

    def get_state(self) -> dict[str, Any]:
        """Return full REST state payload."""
        payload = self.get_snapshot().get("payload", {})
        return payload if isinstance(payload, dict) else {}

    def get_health(self) -> dict[str, Any]:
        """Return server health and live control/config summary."""
        with self._step_lock:
            snap_payload = self.runner.telemetry_buffer.get_snapshot().get("payload", {})
            ctrl = self.runner.control_state.to_dict()
            syn_dump = self._synthetic_params.model_dump(mode="json")
            exhausted = self._exhausted
        out: dict[str, Any] = sanitize_telemetry_json(
            {
                "status": "ok",
                "paused": bool(ctrl["paused"]),
                "speed_multiplier": float(ctrl["speed_multiplier"]),
                "compute_mode": self.config.server.compute_mode,
                "device": str(self.runner.device),
                "symbol": self.runner.active_symbol,
                "curriculum_symbols": list(self.runner.curriculum_symbols),
                "asset_switches_total": int(self.runner._asset_switches_total),
                "data_mode": self.config.data.mode,
                "ws_hz": float(self.config.server.ws_hz),
                "ws_clients": self.ws_clients,
                "steps_executed": int(snap_payload.get("steps_executed", 0)),
                "step_idx": int(snap_payload.get("step_idx", 0)),
                "schema_hash": FEATURE_SCHEMA_HASH,
                "exhausted": exhausted,
                "measured_steps_per_sec": round(float(self._measured_sps), 2),
                "rounds_enabled": self.round_engine is not None,
                "controls": ctrl,
                "synthetic_params": syn_dump,
            }
        )
        return out

    def get_round_status(self) -> dict[str, Any]:
        """Return active Infinite Episodic Rounds state, history, careers, and ETA."""
        with self._step_lock:
            if self.round_engine is not None:
                raw = self.round_engine.get_status(measured_steps_per_sec=self._measured_sps)
            else:
                rcfg = self.config.rounds
                est = estimate_round_duration(
                    period_days=rcfg.period_days,
                    timeframe=rcfg.timeframe,
                    steps_per_sec=max(1.0, self._measured_sps),
                    turbo_steps_per_sec=max(80.0, self._measured_sps),
                    turbo=rcfg.turbo_round,
                )
                raw = {
                    "enabled": False,
                    "round_number": 0,
                    "symbol": self.runner.active_symbol,
                    "timeframe": rcfg.timeframe,
                    "bar_interval_ms": int(est["bar_interval_ms"]),
                    "period_days": float(rcfg.period_days),
                    "effective_days": float(rcfg.period_days),
                    "window_start": "",
                    "window_end": "",
                    "data_source": "",
                    "bars_done": 0,
                    "bars_total": int(est["bars_per_round"]),
                    "progress_pct": 0.0,
                    "alive_count": len(self.runner.population.bots),
                    "eliminated_count": 0,
                    "population_size": len(self.runner.population.bots),
                    "eta_seconds": float(est["estimated_seconds"]),
                    "turbo_round": bool(rcfg.turbo_round),
                    "infinite_rounds": bool(rcfg.infinite_rounds),
                    "symbols": list(rcfg.symbols),
                    "holdout_oos_days": float(rcfg.holdout_oos_days),
                    "elite_pct": float(rcfg.elite_pct),
                    "explorer_pct": float(rcfg.explorer_pct),
                    "estimate": est,
                    "availability": {},
                    "history": [],
                    "top_careers": [],
                }
        out: dict[str, Any] = sanitize_telemetry_json(raw)
        return out

    def estimate_round(
        self,
        *,
        period_days: float,
        timeframe: str,
        turbo: bool = True,
    ) -> dict[str, Any]:
        """Estimate bar count, ETA, and UX warnings for a candidate round configuration."""
        norm_tf = normalize_timeframe(timeframe)
        raw = estimate_round_duration(
            period_days=float(period_days),
            timeframe=norm_tf,
            steps_per_sec=max(1.0, float(self._measured_sps)),
            turbo_steps_per_sec=max(80.0, float(self._measured_sps)),
            turbo=bool(turbo),
        )
        raw["measured_steps_per_sec"] = round(float(self._measured_sps), 2)
        out: dict[str, Any] = sanitize_telemetry_json(raw)
        return out

    def configure_rounds(self, req: RoundsConfigureRequest) -> dict[str, Any]:
        """Enable, disable, or reconfigure Infinite Episodic Rounds mode live."""
        with self._step_lock:
            merged = self.config.rounds.model_dump()
            updates = req.model_dump(exclude_none=True, exclude={"restart_now"})
            if "timeframe" in updates:
                updates["timeframe"] = normalize_timeframe(str(updates["timeframe"]))
            merged.update(updates)
            new_cfg = RoundsConfig.model_validate(merged)
            self.config = self.config.model_copy(update={"rounds": new_cfg})
            self.runner.config = self.runner.config.model_copy(update={"rounds": new_cfg})

            if not new_cfg.enabled:
                self.round_engine = None
                self._last_round_number = 0
                status = self.get_round_status()
                self.runner.telemetry_buffer.publish_patch({"round_status": status})
                return status

            if self.round_engine is None:
                self.round_engine = EpisodicRoundEngine(self.runner, new_cfg)
                self._exhausted = False
                self._last_round_number = self.round_engine.round_number
                self._last_candle_symbol = self.runner.active_symbol
                with self._candles_lock:
                    self._candles.clear()
            else:
                prev_num = self.round_engine.round_number
                self.round_engine.reconfigure(new_cfg, restart_now=req.restart_now)
                self._exhausted = False
                if self.round_engine.round_number != prev_num:
                    self._last_round_number = self.round_engine.round_number
                    self._last_candle_symbol = self.runner.active_symbol
                    with self._candles_lock:
                        self._candles.clear()

            status = self.get_round_status()
            self.runner.telemetry_buffer.publish_patch(
                {
                    "round_status": status,
                    "recent_candles": self.get_recent_candles(),
                    "symbol": self.runner.active_symbol,
                    "exhausted": False,
                }
            )
            return status

    def complete_round_turbo(self) -> dict[str, Any]:
        """Immediately complete the remainder of the current round at unthrottled Turbo speed."""
        with self._step_lock:
            if self.round_engine is None:
                raise UnsupportedModeError("Modalità Round Infiniti non attiva")
            t0 = time.perf_counter()
            win = self.round_engine.current_window
            remaining = (
                max(0, len(win.round_bars) - self.round_engine._bar_cursor)
                if win is not None
                else 0
            )
            raw = self.round_engine.complete_current_round_turbo(
                measured_steps_per_sec=max(80.0, self._measured_sps)
            )
            self._update_measured_sps(remaining, time.perf_counter() - t0)
            self._last_round_number = self.round_engine.round_number
            self._last_candle_symbol = self.runner.active_symbol
            with self._candles_lock:
                self._candles.clear()
            status: dict[str, Any] = sanitize_telemetry_json(raw)
            self.runner.telemetry_buffer.publish_patch(
                {
                    "round_status": status,
                    "recent_candles": [],
                    "symbol": self.runner.active_symbol,
                }
            )
            return status

    def get_genealogy(self) -> dict[str, Any]:
        """Return vital rates, genealogy events, and living bot lineage records."""
        payload = self.runner.telemetry_buffer.get_snapshot().get("payload", {})
        bots = payload.get("bots", [])
        lineage = [
            {
                "bot_id": b.get("bot_id"),
                "breed": b.get("breed"),
                "generation": b.get("generation", 0),
                "parent_ids": b.get("parent_ids", []),
                "mature": bool(b.get("mature", False)),
                "fitness": b.get("fitness", 0.0),
                "genome_hash": b.get("genome_hash"),
            }
            for b in bots
            if isinstance(b, dict)
        ]
        out: dict[str, Any] = sanitize_telemetry_json(
            {
                "step_idx": int(payload.get("step_idx", 0)),
                "births_total": int(payload.get("births_total", 0)),
                "deaths_total": int(payload.get("deaths_total", 0)),
                "birth_rate": float(payload.get("birth_rate", 0.0)),
                "mortality_rate": float(payload.get("mortality_rate", 0.0)),
                "vital_stats": payload.get("vital_stats", {}),
                "events": payload.get("genealogy", []),
                "bots_lineage": lineage,
            }
        )
        return out

    def get_cryobank(self) -> dict[str, Any]:
        """Return Multi-Regime Cryobank Hall-of-Fame summary."""
        payload = self.runner.telemetry_buffer.get_snapshot().get("payload", {})
        cryo = payload.get("cryobank", {})
        out: dict[str, Any] = sanitize_telemetry_json(
            copy.deepcopy(cryo) if isinstance(cryo, dict) else {}
        )
        return out

    def get_finalists(self) -> list[dict[str, Any]]:
        """List exported finalist bundles from export_dir."""
        out: list[dict[str, Any]] = sanitize_telemetry_json(
            list_exported_finalists(self.export_dir)
        )
        return out

    def get_bot_detail(self, bot_id: str) -> dict[str, Any] | None:
        """Return detailed analytics, fitness breakdown, trades, and genome explanation."""
        with self._step_lock:
            detail = self.runner.inspect_bot(bot_id)
        if detail is None:
            return None
        out: dict[str, Any] = sanitize_telemetry_json(detail)
        return out

    def list_checkpoints(self) -> list[dict[str, Any]]:
        """List saved EvoTrade Arena ecosystem checkpoints in checkpoint_dir."""
        out: list[dict[str, Any]] = sanitize_telemetry_json(
            list_saved_checkpoints(self.checkpoint_dir)
        )
        return out

    def save_checkpoint(self, name: str | None = None) -> dict[str, Any]:
        """Atomically save a full arena checkpoint under checkpoint_dir."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with self._step_lock:
            if name:
                safe_stem = sanitize_checkpoint_name(name)
                target = self.checkpoint_dir / f"{safe_stem}.json.gz"
                meta = self.runner.save_checkpoint(target, name=safe_stem)
            else:
                meta = self.runner.save_checkpoint(self.checkpoint_dir)
        out: dict[str, Any] = sanitize_telemetry_json(meta)
        return out

    def load_checkpoint(self, filename: str) -> dict[str, Any]:
        """Restore the running arena from a checkpoint file inside checkpoint_dir."""
        clean_name = Path(filename).name
        if not clean_name or clean_name != filename or clean_name.startswith("."):
            raise ValueError(f"Invalid checkpoint filename: {filename!r}")
        ckpt_root = self.checkpoint_dir.resolve()
        candidate = (ckpt_root / clean_name).resolve()
        if not candidate.is_relative_to(ckpt_root) or not candidate.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {clean_name}")

        with self._step_lock:
            meta = self.runner.load_checkpoint(candidate)
            self._exhausted = False
            with self._candles_lock:
                self._candles.clear()
                self._last_candle_symbol = self.runner.active_symbol
            self.runner.telemetry_buffer.publish_patch(
                {
                    "recent_candles": [],
                    "exhausted": False,
                    "controls": self.runner.control_state.to_dict(),
                }
            )
        out: dict[str, Any] = sanitize_telemetry_json(meta)
        return out

    def get_meta_portfolio(self) -> dict[str, Any] | None:
        """Return the exported Meta-Portfolio manifest if present."""
        manifest_path = self.export_dir / "_meta_portfolio" / "meta_manifest.json"
        if not manifest_path.is_file():
            return None
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        out: dict[str, Any] = sanitize_telemetry_json(raw)
        return out

    def build_meta_portfolio(self, req: MetaPortfolioBuildRequest) -> dict[str, Any]:
        """Build and export a Meta-Portfolio ensemble from validated finalists."""
        manifest = build_and_export_meta_portfolio(
            export_dir=self.export_dir,
            weighting=req.weighting,
            min_consensus=req.min_consensus,
            max_members=req.max_members,
        )
        out: dict[str, Any] = sanitize_telemetry_json(manifest)
        return out

    def list_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored runs from the SQLite Experiment Tracker."""
        out: list[dict[str, Any]] = sanitize_telemetry_json(self.tracker.list_runs(limit=limit))
        return out

    def record_current_experiment(self, req: ExperimentSnapshotRequest) -> dict[str, Any]:
        """Snapshot the live arena metrics & config into the SQLite Experiment Tracker."""
        with self._step_lock:
            tel = self.runner.get_telemetry()
            vitals = tel.get("vital_stats", {})
            val_state = self.get_validation_status()
            val_sum = val_state.get("summary") or {}
            reports = val_sum.get("reports") or []
            best_dsr = max((float(r.get("dsr", 0.0)) for r in reports), default=0.0)
            val_passed = int(val_sum.get("candidates_passed", 0))
            rec = self.tracker.record_run(
                name=req.name,
                mode=self.config.server.compute_mode,
                symbol=str(tel.get("symbol", self.config.sim.symbol)),
                curriculum_symbols=list(tel.get("curriculum_symbols", [self.config.sim.symbol])),
                device=str(self.runner.device),
                seed=self.runner.seed,
                steps_executed=int(tel.get("steps_executed", 0)),
                population_size=int(tel.get("population_size", 0)),
                mature_count=int(vitals.get("mature_count", 0)),
                mean_equity=float(vitals.get("mean_equity", 0.0)),
                max_equity=float(vitals.get("max_equity", 0.0)),
                births_total=int(tel.get("births_total", 0)),
                deaths_total=int(tel.get("deaths_total", 0)),
                cryobank_archived=int(self.runner.cryobank.total_archived()),
                validation_passed=val_passed,
                best_dsr=best_dsr,
                tags=req.tags,
                notes=req.notes,
                config=self.config.model_dump(mode="json"),
            )
        out: dict[str, Any] = sanitize_telemetry_json(rec)
        return out

    def compare_experiments(self, run_ids: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = sanitize_telemetry_json(self.tracker.compare_runs(run_ids))
        return out

    def delete_experiment(self, run_id: str) -> bool:
        return self.tracker.delete_run(run_id)

    def get_paper_status(self) -> dict[str, Any]:
        out: dict[str, Any] = sanitize_telemetry_json(self.paper_manager.get_status())
        return out

    def start_paper_trading(self, req: PaperStartRequest) -> dict[str, Any]:
        status = self.paper_manager.start(
            bundle_name=req.bundle_name,
            mode=req.mode,
            symbol=req.symbol,
            initial_capital=req.initial_capital,
            offline=req.offline,
            poll_interval_sec=req.poll_interval_sec,
            max_drawdown_pct=req.max_drawdown_pct,
            max_daily_loss_pct=req.max_daily_loss_pct,
            max_consecutive_errors=req.max_consecutive_errors,
        )
        out: dict[str, Any] = sanitize_telemetry_json(status)
        return out

    def stop_paper_trading(self) -> dict[str, Any]:
        out: dict[str, Any] = sanitize_telemetry_json(self.paper_manager.stop())
        return out

    def get_alert_status(self) -> dict[str, Any]:
        out: dict[str, Any] = sanitize_telemetry_json(
            {
                "config": self.notifier.get_config(),
                "history": self.notifier.get_history(),
            }
        )
        return out

    def update_alert_config(self, req: AlertConfigRequest) -> dict[str, Any]:
        cfg = self.notifier.update_config(
            webhook_url=req.webhook_url,
            telegram_chat_id=req.telegram_chat_id,
            enabled=req.enabled,
            notify_on_validation=req.notify_on_validation,
            notify_on_kill_switch=req.notify_on_kill_switch,
            notify_on_crash_regime=req.notify_on_crash_regime,
        )
        out: dict[str, Any] = sanitize_telemetry_json({"status": "ok", "config": cfg})
        return out

    def send_test_alert(self) -> dict[str, Any]:
        res = self.notifier.send(
            event="test",
            title="Test notifica EvoTrade Arena",
            message=f"Connessione webhook attiva su {self.runner.active_symbol}",
            blocking=True,
            force=True,
        )
        out: dict[str, Any] = sanitize_telemetry_json(res)
        return out

    def set_paused(self, paused: bool) -> dict[str, Any]:
        """Pause or resume live simulation stepping."""
        with self._step_lock:
            self.runner.control_state.set_paused(paused)
            self._publish_control_patch(include_synthetic=False)
            controls = self.runner.control_state.to_dict()
        return {"status": "ok", "controls": controls}

    def set_speed(self, speed_multiplier: float) -> dict[str, Any]:
        """Set live simulation speed multiplier (> 0)."""
        with self._step_lock:
            self.runner.control_state.set_speed(speed_multiplier)
            self._publish_control_patch(include_synthetic=False)
            controls = self.runner.control_state.to_dict()
        return {"status": "ok", "controls": controls}

    def set_mutation_rates(
        self,
        small_mutation_rate: float | None = None,
        large_mutation_rate: float | None = None,
        crossover_rate: float | None = None,
    ) -> dict[str, Any]:
        """Update mutation and crossover rates for future offspring."""
        with self._step_lock:
            self.runner.control_state.set_mutation_rates(
                small_mutation_rate=small_mutation_rate,
                large_mutation_rate=large_mutation_rate,
                crossover_rate=crossover_rate,
            )
            self._publish_control_patch(include_synthetic=False)
            controls = self.runner.control_state.to_dict()
        return {"status": "ok", "controls": controls}

    def update_synthetic_params(self, **kwargs: Any) -> dict[str, Any]:
        """Validate and queue live synthetic market parameter overrides."""
        if self.config.data.mode == "historical_only":
            raise UnsupportedModeError(
                "Synthetic market parameters cannot be updated in historical_only mode"
            )
        clean_updates = {k: v for k, v in kwargs.items() if v is not None}
        if not clean_updates:
            raise ValueError("At least one synthetic parameter update must be provided")

        with self._step_lock:
            merged = self._synthetic_params.model_dump()
            for key, value in clean_updates.items():
                if key not in merged:
                    raise ValueError(f"Unknown synthetic parameter: {key!r}")
                merged[key] = value
            validated = SyntheticParamsConfig.model_validate(merged)
            self._synthetic_params = validated
            self.runner.control_state.queue_synthetic_params(**clean_updates)
            syn_dump = validated.model_dump(mode="json")
            self._publish_control_patch(include_synthetic=True)

        return {"status": "ok", "synthetic_params": syn_dump}

    def _collect_candidates_locked(
        self,
        limit: int,
        bot_id: str | None = None,
    ) -> tuple[list[BaseAgent], int, int]:
        if bot_id:
            target = self.runner.population.get_bot_by_id(bot_id)
            if target is not None:
                n_trials = max(1, int(self.runner.population.births_total), 1)
                return [target.agent], n_trials, self.runner.seed
            raise ValueError(f"Bot {bot_id!r} not found in living population")

        seen_hashes: set[str] = set()
        candidates: list[BaseAgent] = []

        sorted_bots = sorted(
            self.runner.population.bots,
            key=lambda b: (1 if b.mature else 0, b.fitness, b.account.equity),
            reverse=True,
        )
        for bot in sorted_bots:
            if bot.genome_hash in seen_hashes:
                continue
            seen_hashes.add(bot.genome_hash)
            candidates.append(bot.agent)
            if len(candidates) >= limit:
                break

        if len(candidates) < limit:
            for entry in self.runner.cryobank.get_entries():
                g_hash = entry.genome_hash or genome_hash(entry.genome)
                if g_hash in seen_hashes:
                    continue
                seen_hashes.add(g_hash)
                agent = create_agent(
                    breed=entry.breed,
                    bot_id=entry.bot_id,
                    seed=self.runner.seed,
                    genome=entry.genome,
                    config=self.runner.config.breeds,
                )
                candidates.append(agent)
                if len(candidates) >= limit:
                    break

        n_trials = max(len(candidates), int(self.runner.population.births_total), 1)
        return candidates, n_trials, self.runner.seed

    def get_validation_status(self) -> dict[str, Any]:
        """Return current background 3-stage validation job status."""
        with self._validation_lock:
            return copy.deepcopy(self._validation_state)

    def trigger_validation(self, req: ValidationRunRequest) -> dict[str, Any]:
        """Launch asynchronous 3-stage validation & finalist export if not already running."""
        with self._validation_lock:
            if self._validation_state["status"] == "running":
                return copy.deepcopy(self._validation_state)
            self._validation_state = {
                "status": "running",
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
                "summary": None,
            }

        thread = threading.Thread(
            target=self._run_validation_job,
            args=(req,),
            name="evotrade-dashboard-validation",
            daemon=True,
        )
        self._validation_thread = thread
        thread.start()
        return self.get_validation_status()

    def _run_validation_job(self, req: ValidationRunRequest) -> None:
        try:
            with self._step_lock:
                candidates, n_trials, eff_seed = self._collect_candidates_locked(
                    limit=req.candidate_limit,
                    bot_id=req.bot_id,
                )

            eff_offline = self.offline if req.offline is None else bool(req.offline)
            pipeline = ValidationPipeline(config=self.config)
            windows = pipeline.build_windows(
                total_bars=int(req.validation_bars),
                seed=eff_seed,
                offline=eff_offline,
            )

            results: list[tuple[BaseAgent, FinalistValidationReport]] = []
            for agent in candidates:
                report = pipeline.validate_agent(
                    agent=agent,
                    step_views_by_symbol=windows,
                    n_trials=n_trials,
                    seed=eff_seed,
                    offline=eff_offline,
                )
                results.append((agent, report))

            exported_paths = select_and_export_finalists(
                candidates_and_reports=results,
                config=self.config,
                output_dir=self.export_dir,
                min_k=req.min_k,
                top_k=req.top_k,
                schema_hash=FEATURE_SCHEMA_HASH,
            )

            summary = {
                "schema_hash": FEATURE_SCHEMA_HASH,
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
            with self._validation_lock:
                self._validation_state = {
                    "status": "completed",
                    "started_at": self._validation_state["started_at"],
                    "finished_at": time.time(),
                    "error": None,
                    "summary": summary,
                }
            self.notifier.send(
                event="validation",
                title="Validazione a 3 Stadi completata",
                message=(
                    f"Valutati: {summary['candidates_evaluated']} · "
                    f"Promossi: {summary['candidates_passed']} · "
                    f"Esportati: {summary['exported_count']}"
                ),
                details={
                    "evaluated": summary["candidates_evaluated"],
                    "passed": summary["candidates_passed"],
                    "exported": summary["exported_count"],
                },
            )
        except Exception as exc:
            with self._validation_lock:
                self._validation_state = {
                    "status": "failed",
                    "started_at": self._validation_state["started_at"],
                    "finished_at": time.time(),
                    "error": str(exc),
                    "summary": None,
                }
