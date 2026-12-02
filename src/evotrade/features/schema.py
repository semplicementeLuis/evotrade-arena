"""Scale-free market and agent-state feature schema and deterministic hashing."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

SCHEMA_VERSION: str = "1.0.0"

F_STATE: int = 6
F_state: int = F_STATE

STATE_FEATURE_NAMES: tuple[str, ...] = (
    "position_side",
    "unrealized_pnl_pct",
    "hold_norm",
    "cooldown_norm",
    "dist_to_sl_atr",
    "dist_to_tp_atr",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "trend_momentum": (
        "ret_1m_1",
        "ret_1m_3",
        "ret_1m_5",
        "ret_1m_15",
        "ret_1m_60",
        "ema_fast_dist_atr",
        "ema_slow_dist_atr",
        "ema_trend_dist_atr",
        "ema_cross_9_21_atr",
        "ema_slope_21_atr",
        "macd_hist_atr",
        "roc_atr_10",
    ),
    "volatility_oscillators": (
        "atr_pct",
        "atr_ratio_short_long",
        "bb_pos_20",
        "bb_width_20",
        "rsi_14",
        "rsi_6",
        "adx_14",
        "di_diff_14",
        "stoch_k_14",
    ),
    "volume_vwap": (
        "vol_rel_30",
        "vol_z_30",
        "vwap_dist_atr",
        "vwap_z",
        "obv_delta_rel",
        "spread_bps_norm",
        "funding_rate_bps",
    ),
    "structure_patterns": (
        "swing_high_dist_atr",
        "swing_low_dist_atr",
        "candle_body_atr",
        "candle_upper_wick_atr",
        "candle_lower_wick_atr",
        "candle_clv",
    ),
    # Strict naming rule: every closed-5m feature contains "5m" and NOT "partial",
    # and is updated strictly when MarketStepView.last_closed_5m advances.
    "closed_5m": (
        "closed_5m_ret_1",
        "closed_5m_ret_3",
        "closed_5m_ema_dist_atr",
        "closed_5m_rsi_14",
        "closed_5m_atr_pct",
        "closed_5m_vol_rel",
    ),
    # Strict naming rule: every intra-5m feature contains "partial_5m".
    "partial_5m": (
        "partial_5m_ret",
        "partial_5m_range_atr",
        "partial_5m_progress",
        "partial_5m_vol_ratio",
    ),
    "time_cyclical": (
        "tod_sin",
        "tod_cos",
    ),
    # Causal higher-timeframe (15m quarter-hour & 1h closed bars) + orderflow/funding trend.
    # Deliberately avoids the substring "5m" to preserve closed-5m/partial-5m schema grouping.
    "macro_tf_microstructure": (
        "htf_qtr_ret_1",
        "htf_qtr_ema_dist_atr",
        "htf_qtr_rsi_14",
        "htf_1h_ret_1",
        "htf_1h_ema_dist_atr",
        "htf_1h_trend_slope",
        "orderflow_imbalance",
        "funding_rate_trend",
    ),
}

FEATURE_NAMES: tuple[str, ...] = tuple(
    name for group_names in FEATURE_GROUPS.values() for name in group_names
)

if len(FEATURE_NAMES) != len(set(FEATURE_NAMES)):
    raise AssertionError("Duplicate feature names detected in FEATURE_NAMES")

F_MKT: int = len(FEATURE_NAMES)
F_mkt: int = F_MKT

FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}


def compute_schema_hash(
    feature_names: Sequence[str] = FEATURE_NAMES,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Compute a deterministic SHA-256 hex digest identifying the feature schema."""
    payload = f"{schema_version}:" + ",".join(feature_names)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


FEATURE_SCHEMA_HASH: str = compute_schema_hash()


def get_feature_index(name: str) -> int:
    """Return column index of a named feature, raising KeyError if unknown."""
    return FEATURE_INDEX[name]


def get_feature_indices(names: Sequence[str]) -> tuple[int, ...]:
    """Return column indices for an ordered sequence of feature names."""
    return tuple(FEATURE_INDEX[name] for name in names)


def get_group_indices(group: str) -> tuple[int, ...]:
    """Return column indices belonging to a feature group."""
    return tuple(FEATURE_INDEX[name] for name in FEATURE_GROUPS[group])
