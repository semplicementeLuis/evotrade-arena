"""Pydantic v2 YAML/JSON configuration schemas for EvoTrade Arena."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evotrade.core.types import BreedType, RegimeTag

_TF_RE = re.compile(r"^\s*(\d+)\s*(m|min|h|hr|d|g|gg)\s*$", re.IGNORECASE)


def _normalize_timeframe_local(tf: str) -> str:
    m = _TF_RE.match(str(tf or ""))
    if not m:
        raise ValueError(f"Unsupported timeframe format: {tf!r}")
    count = int(m.group(1))
    unit_raw = m.group(2).lower()
    if count <= 0:
        raise ValueError(f"Timeframe count must be > 0, got {tf!r}")
    if unit_raw in ("m", "min"):
        return f"{count}m"
    if unit_raw in ("h", "hr"):
        return f"{count}h"
    return f"{count}d"


class PairConstraintOverride(BaseModel):
    """Optional per-symbol override for exchange step/tick/minNotional constraints."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    step_size: float | None = Field(default=None, gt=0.0)
    tick_size: float | None = Field(default=None, gt=0.0)
    min_notional: float | None = Field(default=None, gt=0.0)


class SimConfig(BaseModel):
    """USDT-M perpetual futures simulator and microstructure parameters."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    initial_capital: float = Field(default=100.0, gt=0.0)
    symbol: str = Field(default="BTC/USDT", min_length=3)
    max_leverage: float = Field(default=3.0, ge=1.0, le=3.0)
    maker_fee: float = Field(default=0.0002, ge=0.0)
    taker_fee: float = Field(default=0.00055, ge=0.0)
    maint_margin_rate: float = Field(default=0.005, ge=0.0, lt=0.5)
    base_slippage: float = Field(default=0.0001, ge=0.0)
    vol_slippage_k: float = Field(default=0.05, ge=0.0)
    max_slippage: float = Field(default=0.005, gt=0.0)
    default_spread_bps: float = Field(default=2.0, ge=0.0)
    latency_candles: int = Field(default=0, ge=0)
    funding_interval_ms: int = Field(default=28_800_000, gt=0)
    tp_uses_maker_fee: bool = True
    sl_uses_taker_fee: bool = True
    pair_overrides: dict[str, PairConstraintOverride] = Field(default_factory=dict)


def _default_regime_bias() -> dict[RegimeTag, float]:
    return {
        RegimeTag.BULL_TREND: 0.25,
        RegimeTag.BEAR_TREND: 0.25,
        RegimeTag.SIDEWAYS: 0.35,
        RegimeTag.HIGH_VOL_CRASH: 0.15,
    }


class SyntheticParamsConfig(BaseModel):
    """Parameters governing Markov-GARCH-Jump-Diurnal synthetic market generation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    regime_bias: dict[RegimeTag, float] = Field(default_factory=_default_regime_bias)
    volatility_scale: float = Field(default=1.0, gt=0.0)
    jump_intensity: float = Field(default=1.0, ge=0.0)
    jump_scale: float = Field(default=1.0, gt=0.0)
    spread_scale: float = Field(default=1.0, gt=0.0)
    persistence_alpha: float = Field(default=18.0, gt=1.0)
    offdiag_alpha: float = Field(default=0.6, gt=0.0)
    garch_alpha_scale: float = Field(default=1.0, gt=0.0)
    garch_beta_scale: float = Field(default=1.0, gt=0.0)
    diurnal_amplitude: float = Field(default=0.35, ge=0.0, le=1.0)
    base_price: float | None = Field(default=None, gt=0.0)
    base_volume: float = Field(default=25.0, gt=0.0)
    base_spread_bps: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_synthetic(self) -> SyntheticParamsConfig:
        if not self.regime_bias:
            raise ValueError("regime_bias must contain at least one RegimeTag")
        for tag, weight in self.regime_bias.items():
            if weight < 0.0 or not math.isfinite(weight):
                raise ValueError(f"regime_bias[{tag}] must be finite and >= 0.0, got {weight}")
        if sum(self.regime_bias.values()) <= 0.0:
            raise ValueError("sum(regime_bias.values()) must be strictly > 0.0")
        return self


def _default_hybrid_stages() -> list[Literal["historical", "synthetic"]]:
    return ["historical", "synthetic"]


class DataFeedConfig(BaseModel):
    """Non-repeating dual data feed (historical / synthetic / hybrid) settings."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: Literal["hybrid", "historical_only", "synthetic_only"] = "hybrid"
    symbol: str = Field(default="BTC/USDT", min_length=3)
    exchange_id: Literal["binanceusdm", "binance"] = "binanceusdm"
    cache_dir: str = "data/cache"
    fixture_path: str = "data/fixtures/btc_usdt_1m_sample.parquet"
    cache_format: Literal["parquet", "feather"] = "parquet"
    offline_fallback: bool = True
    exhaustion_policy: Literal["stop", "synthetic_continuation"] = "synthetic_continuation"
    historical_chunk_candles: int = Field(default=10_080, ge=60)
    synthetic_chunk_candles: int = Field(default=4_320, ge=60)
    hybrid_curriculum_historical_ratio: float = Field(default=0.50, ge=0.0, le=1.0)
    hybrid_curriculum_stages: list[Literal["historical", "synthetic"]] = Field(
        default_factory=_default_hybrid_stages
    )
    curriculum_symbols: list[str] = Field(default_factory=list)
    symbol_rotation_candles: int = Field(default=1440, ge=60)
    detect_historical_regime: bool = True
    synthetic: SyntheticParamsConfig = Field(default_factory=SyntheticParamsConfig)

    @model_validator(mode="after")
    def _validate_curriculum_symbols(self) -> DataFeedConfig:
        if self.curriculum_symbols:
            cleaned: list[str] = []
            for sym in self.curriculum_symbols:
                s = str(sym).strip()
                if len(s) < 3:
                    raise ValueError(f"Invalid curriculum symbol {sym!r}; must be >= 3 chars")
                if s not in cleaned:
                    cleaned.append(s)
            self.curriculum_symbols = cleaned
        return self


class FeaturesConfig(BaseModel):
    """Causal scale-free feature pipeline & ring-buffer configuration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ring_buffer_capacity: int = Field(default=2048, ge=128)
    atr_period: int = Field(default=14, ge=2)
    rsi_period: int = Field(default=14, ge=2)
    adx_period: int = Field(default=14, ge=2)
    vwap_window: int = Field(default=60, ge=5)
    vol_z_window: int = Field(default=30, ge=5)
    pivot_lookback: int = Field(default=10, ge=2)
    eps: float = Field(default=1e-8, gt=0.0)


class BreedsConfig(BaseModel):
    """Architectural bounds and hyperparameters for the 6 bot breeds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled_breeds: list[BreedType] = Field(default_factory=lambda: list(BreedType))
    default_window: int = Field(default=32, ge=16)
    gp_max_depth: int = Field(default=6, ge=2, le=10)
    gp_max_nodes: int = Field(default=63, ge=7)
    gp_anti_bloat_lambda: float = Field(default=0.002, ge=0.0)
    neural_max_hidden: int = Field(default=64, ge=4, le=256)
    moe_num_experts: int = Field(default=4, ge=2, le=8)
    rule_num_clauses: int = Field(default=4, ge=1, le=16)
    min_sl_atr_mult: float = Field(default=0.5, gt=0.0)
    max_sl_atr_mult: float = Field(default=6.0, gt=0.5)
    min_tp_atr_mult: float = Field(default=0.5, gt=0.0)
    max_tp_atr_mult: float = Field(default=10.0, gt=0.5)
    max_limit_offset_atr: float = Field(default=2.0, ge=0.0)


class EcologyConfig(BaseModel):
    """Steady-state natural selection, speciation, metabolism, and Cryobank settings."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    total_population: int = Field(default=144, ge=6)
    initial_per_breed: int = Field(default=24, ge=1)
    breed_floor_pct: float = Field(default=0.10, ge=0.0, le=0.16)
    critical_drawdown_pct: float = Field(default=0.50, gt=0.0, lt=1.0)
    min_tradable_equity: float = Field(default=5.0, ge=0.0)
    min_age_candles: int = Field(default=720, ge=1)
    min_closed_trades: int = Field(default=25, ge=1)
    newborn_grace_candles: int = Field(default=240, ge=0)
    inactivity_grace_hours: float = Field(default=6.0, ge=0.0)
    metabolic_decay_per_hour: float = Field(default=0.25, ge=0.0)
    rolling_window_candles: int = Field(default=2880, ge=60)
    w_sortino: float = Field(default=0.35, ge=0.0)
    w_calmar: float = Field(default=0.25, ge=0.0)
    w_profit_factor: float = Field(default=0.20, ge=0.0)
    lambda_dd_quad: float = Field(default=2.50, ge=0.0)
    lcb_z: float = Field(default=1.645, ge=0.0)
    trade_count_shrinkage_k: float = Field(default=30.0, ge=0.0)
    crossover_rate: float = Field(default=0.65, ge=0.0, le=1.0)
    small_mutation_rate: float = Field(default=0.80, ge=0.0, le=1.0)
    small_mutation_sigma: float = Field(default=0.05, gt=0.0)
    large_mutation_rate: float = Field(default=0.12, ge=0.0, le=1.0)
    large_mutation_sigma: float = Field(default=0.30, gt=0.0)
    tournament_k: int = Field(default=4, ge=2)
    cryobank_capacity_per_regime: int = Field(default=24, ge=1)
    cryobank_reinjection_pct: float = Field(default=0.12, ge=0.0, le=0.50)
    mortality_spike_window_candles: int = Field(default=60, ge=1)
    mortality_spike_threshold: float = Field(default=0.10, gt=0.0, le=1.0)
    regime_shift_cooldown_candles: int = Field(default=120, ge=0)


class ValidationConfig(BaseModel):
    """3-stage validation pipeline and Deflated Sharpe Ratio thresholds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    embargo_candles: int = Field(default=120, ge=1)
    walk_forward_folds: int = Field(default=4, ge=2)
    s1_min_oos_sharpe: float = 0.80
    s1_min_oos_sortino: float = 1.10
    s1_min_oos_pf: float = 1.15
    s1_max_oos_dd: float = 0.25
    s1_min_oos_trades: int = 30
    s1_min_wf_positive_folds: int = 3
    s1_min_cross_asset_pf: float = 1.05
    s1_min_cross_asset_positive_ratio: float = 0.50
    bootstrap_iterations: int = Field(default=1000, ge=10)
    bootstrap_mean_block_len: int = Field(default=30, ge=2)
    s2_min_p05_return: float = -0.02
    s2_min_p50_return: float = 0.05
    s2_min_prob_positive: float = 0.80
    s2_max_p95_dd: float = 0.35
    perturbation_iterations: int = Field(default=200, ge=10)
    perturbation_slippage_jitter: float = 0.30
    perturbation_skip_prob: float = 0.05
    s2_min_perturbation_pass_rate: float = 0.80
    stress_slippage_mult: float = 2.0
    stress_maker_fee: float = 0.0004
    stress_taker_fee: float = 0.0011
    stress_latency_candles: int = 1
    s3_min_stress_pf: float = 1.00
    s3_max_stress_dd: float = 0.35
    s3_min_dsr: float = 0.95
    export_min_k: int = 3
    export_top_k: int = 5
    cross_asset_symbols: list[str] = Field(default_factory=lambda: ["ETH/USDT", "SOL/USDT"])


class RoundsConfig(BaseModel):
    """Episodic infinite-rounds (seasons/levels) evolution on real historical windows."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: bool = False
    timeframe: str = "15m"
    period_days: float = Field(default=30.0, gt=0.25, le=1825.0)
    symbols: list[str] = Field(default_factory=lambda: ["BTC/USDT", "ETH/USDT", "SOL/USDT"])
    holdout_oos_days: float = Field(default=0.0, ge=0.0, le=365.0)
    warmup_bars: int = Field(default=64, ge=16, le=256)
    elite_pct: float = Field(default=0.15, ge=0.05, le=0.50)
    explorer_pct: float = Field(default=0.10, ge=0.0, le=0.40)
    turbo_round: bool = True
    infinite_rounds: bool = True
    auto_checkpoint_every_rounds: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _validate_rounds(self) -> RoundsConfig:
        self.timeframe = _normalize_timeframe_local(self.timeframe)
        if self.elite_pct + self.explorer_pct > 0.90:
            raise ValueError("rounds.elite_pct + rounds.explorer_pct must be <= 0.90")
        if self.symbols:
            cleaned: list[str] = []
            for sym in self.symbols:
                s = str(sym).strip()
                if len(s) >= 3 and s not in cleaned:
                    cleaned.append(s)
            if cleaned:
                self.symbols = cleaned
        return self


class ServerConfig(BaseModel):
    """Compute mode, device selection, and FastAPI/WebSocket LAN server settings."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    ws_hz: float = Field(default=12.0, ge=1.0, le=30.0)
    compute_mode: Literal["headless_turbo", "live_stream"] = "headless_turbo"
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    frontend_dist_dir: str = "frontend/dist"
    checkpoint_dir: str = "data/checkpoints"
    auto_checkpoint_steps: int = Field(default=0, ge=0)


def deep_merge_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge nested dicts or dotted-path overrides onto a config dictionary."""
    merged: dict[str, Any] = dict(base)
    for raw_key, value in overrides.items():
        if "." in raw_key:
            parts = raw_key.split(".")
            cursor: dict[str, Any] = merged
            for part in parts[:-1]:
                existing = cursor.get(part)
                if not isinstance(existing, dict):
                    cursor[part] = {}
                else:
                    cursor[part] = dict(existing)
                cursor = cursor[part]
            leaf = parts[-1]
            if isinstance(value, dict) and isinstance(cursor.get(leaf), dict):
                cursor[leaf] = deep_merge_overrides(cursor[leaf], value)
            else:
                cursor[leaf] = value
        elif isinstance(value, dict) and isinstance(merged.get(raw_key), dict):
            merged[raw_key] = deep_merge_overrides(merged[raw_key], value)
        else:
            merged[raw_key] = value
    return merged


def resolve_torch_device(device: Literal["auto", "cpu", "mps", "cuda"] = "auto") -> torch.device:
    """Resolve explicit or auto-detected PyTorch compute device."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device(device)


class ArenaConfig(BaseModel):
    """Top-level EvoTrade Arena configuration validated from YAML or JSON."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    seed: int = Field(default=42, ge=0)
    sim: SimConfig = Field(default_factory=SimConfig)
    data: DataFeedConfig = Field(default_factory=DataFeedConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    breeds: BreedsConfig = Field(default_factory=BreedsConfig)
    ecology: EcologyConfig = Field(default_factory=EcologyConfig)
    rounds: RoundsConfig = Field(default_factory=RoundsConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    @model_validator(mode="after")
    def _validate_cross_section(self) -> ArenaConfig:
        if not self.breeds.enabled_breeds:
            raise ValueError("breeds.enabled_breeds must not be empty")
        reserved_per_breed = math.floor(
            self.ecology.total_population * self.ecology.breed_floor_pct
        )
        total_reserved = len(self.breeds.enabled_breeds) * reserved_per_breed
        if total_reserved > self.ecology.total_population:
            raise ValueError(
                f"Total breed floor ({total_reserved}) exceeds "
                f"total_population ({self.ecology.total_population})"
            )
        if self.sim.symbol != self.data.symbol:
            raise ValueError(
                f"sim.symbol ({self.sim.symbol!r}) must match data.symbol ({self.data.symbol!r})"
            )
        return self

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        overrides: dict[str, Any] | None = None,
    ) -> ArenaConfig:
        """Load and validate configuration from a YAML file with optional overrides."""
        raw_text = Path(path).read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text) or {}
        if not isinstance(raw_data, dict):
            raise ValueError(f"Expected mapping at root of {path}, got {type(raw_data).__name__}")
        if overrides:
            raw_data = deep_merge_overrides(raw_data, overrides)
        return cls.model_validate(raw_data)

    @classmethod
    def from_json(
        cls,
        raw_json: str,
        overrides: dict[str, Any] | None = None,
    ) -> ArenaConfig:
        """Load and validate configuration from a JSON string with optional overrides."""
        raw_data = json.loads(raw_json)
        if not isinstance(raw_data, dict):
            raise ValueError("Expected JSON object at root of ArenaConfig")
        if overrides:
            raw_data = deep_merge_overrides(raw_data, overrides)
        return cls.model_validate(raw_data)


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ArenaConfig:
    """Load ArenaConfig from YAML path (or defaults if None) with optional overrides."""
    if path is None:
        base: dict[str, Any] = {}
        if overrides:
            base = deep_merge_overrides(base, overrides)
        return ArenaConfig.model_validate(base)
    return ArenaConfig.from_yaml(path, overrides=overrides)
