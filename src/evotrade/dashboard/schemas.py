"""Strict Pydantic v2 request and response schemas for the EvoTrade Arena dashboard API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evotrade.core.types import RegimeTag


def _require_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return float(value)


class PauseControlRequest(BaseModel):
    """Request payload for pausing or resuming live simulation stepping."""

    model_config = ConfigDict(extra="forbid")

    paused: bool


class SpeedControlRequest(BaseModel):
    """Request payload for adjusting live simulation speed multiplier."""

    model_config = ConfigDict(extra="forbid")

    speed_multiplier: float = Field(..., gt=0.0, le=1000.0)

    @field_validator("speed_multiplier")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        return _require_finite(v, "speed_multiplier")


class MutationControlRequest(BaseModel):
    """Request payload for updating live evolution mutation and crossover rates."""

    model_config = ConfigDict(extra="forbid")

    small_mutation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    large_mutation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    crossover_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_fields(self) -> MutationControlRequest:
        vals = (
            ("small_mutation_rate", self.small_mutation_rate),
            ("large_mutation_rate", self.large_mutation_rate),
            ("crossover_rate", self.crossover_rate),
        )
        provided = False
        for name, val in vals:
            if val is not None:
                provided = True
                _require_finite(val, name)
        if not provided:
            raise ValueError("At least one mutation or crossover rate must be provided")
        return self


class SyntheticControlRequest(BaseModel):
    """Request payload for adjusting live synthetic market parameters."""

    model_config = ConfigDict(extra="forbid")

    regime_bias: dict[RegimeTag, float] | None = None
    volatility_scale: float | None = Field(default=None, gt=0.0)
    jump_intensity: float | None = Field(default=None, ge=0.0)
    jump_scale: float | None = Field(default=None, gt=0.0)
    spread_scale: float | None = Field(default=None, gt=0.0)
    persistence_alpha: float | None = Field(default=None, gt=1.0)
    offdiag_alpha: float | None = Field(default=None, gt=0.0)
    garch_alpha_scale: float | None = Field(default=None, gt=0.0)
    garch_beta_scale: float | None = Field(default=None, gt=0.0)
    diurnal_amplitude: float | None = Field(default=None, ge=0.0, le=1.0)
    base_volume: float | None = Field(default=None, gt=0.0)
    base_spread_bps: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_synthetic_fields(self) -> SyntheticControlRequest:
        scalar_fields = (
            ("volatility_scale", self.volatility_scale),
            ("jump_intensity", self.jump_intensity),
            ("jump_scale", self.jump_scale),
            ("spread_scale", self.spread_scale),
            ("persistence_alpha", self.persistence_alpha),
            ("offdiag_alpha", self.offdiag_alpha),
            ("garch_alpha_scale", self.garch_alpha_scale),
            ("garch_beta_scale", self.garch_beta_scale),
            ("diurnal_amplitude", self.diurnal_amplitude),
            ("base_volume", self.base_volume),
            ("base_spread_bps", self.base_spread_bps),
        )
        provided = False
        for name, val in scalar_fields:
            if val is not None:
                provided = True
                _require_finite(val, name)

        if self.regime_bias is not None:
            provided = True
            if not self.regime_bias:
                raise ValueError("regime_bias must contain at least one RegimeTag")
            for tag, weight in self.regime_bias.items():
                if not math.isfinite(weight) or weight < 0.0:
                    raise ValueError(f"regime_bias[{tag}] must be finite and >= 0.0")
            if sum(self.regime_bias.values()) <= 0.0:
                raise ValueError("sum(regime_bias.values()) must be strictly > 0.0")

        if not provided:
            raise ValueError("At least one synthetic market parameter must be provided")
        return self


class ValidationRunRequest(BaseModel):
    """Request payload for triggering background 3-stage validation and finalist export."""

    model_config = ConfigDict(extra="forbid")

    candidate_limit: int = Field(default=8, ge=1, le=64)
    validation_bars: int = Field(default=2400, ge=1200, le=20000)
    min_k: int | None = Field(default=None, ge=1, le=10)
    top_k: int | None = Field(default=None, ge=1, le=10)
    offline: bool | None = None
    bot_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _validate_k_bounds(self) -> ValidationRunRequest:
        if self.min_k is not None and self.top_k is not None and self.min_k > self.top_k:
            raise ValueError(
                f"min_k ({self.min_k}) must be <= top_k ({self.top_k})"
            )
        return self


class CheckpointSaveRequest(BaseModel):
    """Request payload for saving a full EvoTrade Arena ecosystem checkpoint."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=64)


class CheckpointLoadRequest(BaseModel):
    """Request payload for restoring an EvoTrade Arena ecosystem checkpoint."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., min_length=1, max_length=128)


class MetaPortfolioBuildRequest(BaseModel):
    """Request payload for building a Meta-Portfolio ensemble from exported finalists."""

    model_config = ConfigDict(extra="forbid")

    weighting: Literal["risk_parity", "dsr", "equal"] = "risk_parity"
    min_consensus: float = Field(default=0.15, gt=0.0, lt=1.0)
    max_members: int = Field(default=5, ge=1, le=10)


class ExperimentSnapshotRequest(BaseModel):
    """Request payload for saving the current arena run into the SQLite Experiment Tracker."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=96)
    tags: list[str] = Field(default_factory=list)
    notes: str = Field(default="", max_length=500)


class ExperimentCompareRequest(BaseModel):
    """Request payload for comparing 2..10 stored experiment runs."""

    model_config = ConfigDict(extra="forbid")

    run_ids: list[str] = Field(..., min_length=2, max_length=10)


class PaperStartRequest(BaseModel):
    """Request payload for launching a live background paper-trading session."""

    model_config = ConfigDict(extra="forbid")

    bundle_name: str = Field(..., min_length=1, max_length=128)
    mode: Literal[
        "dry_run",
        "binance_testnet",
        "binance_demo",
        "bybit_demo",
        "bybit_testnet",
    ] = "dry_run"
    symbol: str | None = Field(default=None, min_length=3, max_length=32)
    initial_capital: float = Field(default=100.0, gt=0.0, le=1_000_000.0)
    offline: bool = True
    poll_interval_sec: float = Field(default=1.0, ge=0.1, le=60.0)
    max_drawdown_pct: float = Field(default=0.15, gt=0.0, lt=1.0)
    max_daily_loss_pct: float = Field(default=0.08, gt=0.0, lt=1.0)
    max_consecutive_errors: int = Field(default=5, ge=1, le=50)


class AlertConfigRequest(BaseModel):
    """Request payload for configuring Discord/Telegram/Webhook notifications."""

    model_config = ConfigDict(extra="forbid")

    webhook_url: str | None = Field(default=None, max_length=512)
    telegram_chat_id: str | None = Field(default=None, max_length=64)
    enabled: bool | None = None
    notify_on_validation: bool | None = None
    notify_on_kill_switch: bool | None = None
    notify_on_crash_regime: bool | None = None


class RoundsConfigureRequest(BaseModel):
    """Request payload for enabling or reconfiguring Infinite Episodic Rounds mode."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    timeframe: str | None = Field(default=None, min_length=2, max_length=16)
    period_days: float | None = Field(default=None, ge=0.25, le=1825.0)
    symbols: list[str] | None = Field(default=None, min_length=1, max_length=16)
    holdout_oos_days: float | None = Field(default=None, ge=0.0, le=365.0)
    warmup_bars: int | None = Field(default=None, ge=0, le=500)
    elite_pct: float | None = Field(default=None, ge=0.05, le=0.50)
    explorer_pct: float | None = Field(default=None, ge=0.0, le=0.40)
    turbo_round: bool | None = None
    infinite_rounds: bool | None = None
    restart_now: bool = True

    @model_validator(mode="after")
    def _validate_finite(self) -> RoundsConfigureRequest:
        for name in ("period_days", "holdout_oos_days", "elite_pct", "explorer_pct"):
            val = getattr(self, name)
            if val is not None:
                _require_finite(val, name)
        return self


class ValidationStatusResponse(BaseModel):
    """Status payload for background 3-stage validation and finalist export."""

    status: Literal["idle", "running", "completed", "failed"]
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    summary: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Health and runtime configuration summary returned by GET /api/health."""

    status: Literal["ok"]
    paused: bool
    speed_multiplier: float
    compute_mode: Literal["headless_turbo", "live_stream"]
    device: str
    symbol: str
    curriculum_symbols: list[str] = Field(default_factory=list)
    asset_switches_total: int = 0
    data_mode: Literal["hybrid", "historical_only", "synthetic_only"]
    ws_hz: float
    ws_clients: int
    steps_executed: int
    step_idx: int
    schema_hash: str
    exhausted: bool
    measured_steps_per_sec: float = 0.0
    rounds_enabled: bool = False
    controls: dict[str, Any]
    synthetic_params: dict[str, Any]
