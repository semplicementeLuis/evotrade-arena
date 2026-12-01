"""Comprehensive tests for evotrade.features (R2-01, R2-02)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from evotrade.core.config import FeaturesConfig
from evotrade.core.interfaces import FeatureRingBuffer as FeatureRingBufferProtocol
from evotrade.core.types import Candle1m
from evotrade.features import (
    F_MKT,
    F_STATE,
    FEATURE_GROUPS,
    FEATURE_INDEX,
    FEATURE_NAMES,
    FEATURE_SCHEMA_HASH,
    SCHEMA_VERSION,
    STATE_FEATURE_NAMES,
    CausalIndicatorEngine,
    F_mkt,
    F_state,
    FeaturePipeline,
    FeatureRingBuffer,
    compute_schema_hash,
    get_feature_index,
    get_feature_indices,
    get_group_indices,
)
from evotrade.sim.microstructure import CausalVolatilityEstimator
from evotrade.sim.timeframe import TimeframeAligner

_START_TS_MS = 1_704_067_200_000  # 2024-01-01T00:00:00Z


def _make_candle(
    idx: int,
    o: float,
    h: float,
    lo: float,
    c: float,
    v: float = 10.0,
    spread_bps: float = 2.0,
    funding_rate: float = 0.0,
) -> Candle1m:
    return Candle1m(
        ts_ms=_START_TS_MS + idx * 60_000,
        open=o,
        high=h,
        low=lo,
        close=c,
        volume=v,
        spread_bps=spread_bps,
        funding_rate=funding_rate,
    )


def _make_rich_series(n: int = 180, seed: int = 7) -> list[Candle1m]:
    rng = np.random.default_rng(seed)
    candles: list[Candle1m] = []
    px = 42_000.0
    for i in range(n):
        ret = float(rng.normal(0.0002, 0.003))
        o = px
        c = max(1.0, o * (1.0 + ret))
        wick_up = abs(float(rng.normal(0.0, 0.0015))) * max(o, c)
        wick_dn = abs(float(rng.normal(0.0, 0.0015))) * min(o, c)
        h = max(o, c) + wick_up
        lo = max(0.5, min(o, c) - wick_dn)
        vol = max(0.1, float(rng.lognormal(2.5, 0.6)))
        candles.append(
            _make_candle(
                i,
                o,
                h,
                lo,
                c,
                v=vol,
                spread_bps=2.0 + float(rng.uniform(0.0, 2.0)),
                funding_rate=0.0001 if (i * 60_000) % 28_800_000 == 0 else 0.0,
            )
        )
        px = c
    return candles


def _align(candles: list[Candle1m]) -> list:
    from evotrade.core.types import MarketStepView

    aligner = TimeframeAligner()
    views = []
    for idx, c in enumerate(candles):
        last_5m, p5m = aligner.push(c)
        views.append(
            MarketStepView(
                step_idx=idx,
                symbol="BTC/USDT",
                candle_1m=c,
                last_closed_5m=last_5m,
                partial_5m=p5m,
                is_funding_step=(c.ts_ms % 28_800_000 == 0),
                source_mode="synthetic",
            )
        )
    return views


def test_schema_integrity_and_naming_rules() -> None:
    assert SCHEMA_VERSION == "1.0.0"
    assert F_MKT == len(FEATURE_NAMES) == F_mkt >= 20
    assert F_STATE == F_state == 6
    assert len(STATE_FEATURE_NAMES) == F_STATE
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert len(FEATURE_INDEX) == F_MKT
    assert compute_schema_hash() == FEATURE_SCHEMA_HASH
    assert len(FEATURE_SCHEMA_HASH) >= 16

    for name in FEATURE_GROUPS["closed_5m"]:
        assert "5m" in name.lower()
        assert "partial" not in name.lower()
    for name in FEATURE_GROUPS["partial_5m"]:
        assert "partial_5m" in name.lower()

    assert get_feature_index("rsi_14") == FEATURE_INDEX["rsi_14"]
    assert get_feature_indices(["atr_pct", "vwap_z"]) == (
        FEATURE_INDEX["atr_pct"],
        FEATURE_INDEX["vwap_z"],
    )
    assert len(get_group_indices("closed_5m")) == len(FEATURE_GROUPS["closed_5m"])


@pytest.mark.parametrize(
    ("price_scale", "vol_scale"),
    [
        (1e-5, 1e3),
        (1e-3, 0.05),
        (1e3, 1e-2),
        (1e7, 1e6),
    ],
)
def test_extreme_scale_invariance_price_and_volume(price_scale: float, vol_scale: float) -> None:
    base = _make_rich_series(160, seed=19)
    scaled = [
        _make_candle(
            i,
            c.open * price_scale,
            c.high * price_scale,
            c.low * price_scale,
            c.close * price_scale,
            v=c.volume * vol_scale,
            spread_bps=c.spread_bps,
            funding_rate=c.funding_rate,
        )
        for i, c in enumerate(base)
    ]

    rb_base = FeatureRingBuffer(capacity=256)
    rb_scaled = FeatureRingBuffer(capacity=256)
    for vb, vs in zip(_align(base), _align(scaled), strict=True):
        rb_base.push_step(vb)
        rb_scaled.push_step(vs)

    arr_base = rb_base.get_causal_numpy(159, 120)
    arr_scaled = rb_scaled.get_causal_numpy(159, 120)
    assert np.all(np.isfinite(arr_base))
    assert np.all(np.isfinite(arr_scaled))
    np.testing.assert_allclose(arr_base, arr_scaled, rtol=1e-4, atol=1e-5)


def test_zero_range_zero_volume_and_flat_then_spike_finite() -> None:
    candles = [
        _make_candle(i, 100.0, 100.0, 100.0, 100.0, v=0.0, spread_bps=0.0) for i in range(40)
    ]
    # Flat followed by sudden spike & zero-volume bar again
    candles.append(_make_candle(40, 100.0, 105.0, 99.0, 104.0, v=25.0, spread_bps=2.0))
    candles.append(_make_candle(41, 104.0, 104.0, 104.0, 104.0, v=0.0, spread_bps=0.0))

    rb = FeatureRingBuffer(capacity=128)
    for v in _align(candles):
        rb.push_step(v)

    flat_slice = rb.get_causal_numpy(39, 32)
    assert np.all(np.isfinite(flat_slice))
    # Neutral oscillators during completely flat zero-vol market
    assert float(flat_slice[-1, get_feature_index("rsi_14")]) == 0.0
    assert float(flat_slice[-1, get_feature_index("adx_14")]) == 0.0
    assert float(flat_slice[-1, get_feature_index("vol_z_30")]) == 0.0

    post_spike = rb.get_causal_numpy(41, 42)
    assert np.all(np.isfinite(post_spike))


def test_closed_5m_strict_cadence_and_cyclical_time() -> None:
    candles = _make_rich_series(120, seed=23)
    views = _align(candles)
    rb = FeatureRingBuffer(capacity=256)
    for v in views:
        rb.push_step(v)

    closed_5m_cols = [
        i for i, n in enumerate(FEATURE_NAMES) if "5m" in n.lower() and "partial" not in n.lower()
    ]
    partial_5m_cols = [i for i, n in enumerate(FEATURE_NAMES) if "partial_5m" in n.lower()]
    assert len(closed_5m_cols) == 6
    assert len(partial_5m_cols) == 4

    # Before first 5m close (indices 0..3), closed_5m features remain identical zeros
    for idx in range(1, 4):
        np.testing.assert_array_equal(
            rb.get_causal_numpy(0, 1)[0, closed_5m_cols],
            rb.get_causal_numpy(idx, 1)[0, closed_5m_cols],
        )

    # Across intra-5m minutes 1..4 after warmup, closed_5m is bit-identical while partial_5m changes
    base_idx = next(i for i in range(40, 100) if views[i].partial_5m.elapsed_minutes == 1)
    row_m1 = rb.get_causal_numpy(base_idx, 1)[0]
    row_m2 = rb.get_causal_numpy(base_idx + 1, 1)[0]
    row_m3 = rb.get_causal_numpy(base_idx + 2, 1)[0]
    row_m4 = rb.get_causal_numpy(base_idx + 3, 1)[0]
    np.testing.assert_array_equal(row_m1[closed_5m_cols], row_m2[closed_5m_cols])
    np.testing.assert_array_equal(row_m1[closed_5m_cols], row_m3[closed_5m_cols])
    np.testing.assert_array_equal(row_m1[closed_5m_cols], row_m4[closed_5m_cols])
    assert not np.array_equal(row_m1[partial_5m_cols], row_m4[partial_5m_cols])

    # Cyclical time sin^2 + cos^2 == 1.0
    sin_i = get_feature_index("tod_sin")
    cos_i = get_feature_index("tod_cos")
    win = rb.get_causal_numpy(99, 60)
    norms = win[:, sin_i] ** 2 + win[:, cos_i] ** 2
    np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-6)


def test_causal_atr_matches_simulator_volatility_estimator() -> None:
    candles = _make_rich_series(80, seed=31)
    views = _align(candles)
    engine = CausalIndicatorEngine()
    vol_est = CausalVolatilityEstimator(period=14)
    for c, v in zip(candles, views, strict=True):
        engine.update(v)
        vol_est.update(c)
        assert math.isclose(engine.atr, vol_est.atr, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(engine.atr_pct, vol_est.atr_pct, rel_tol=1e-12, abs_tol=1e-12)


def test_ring_buffer_protocol_immutability_wraparound_and_pipeline() -> None:
    candles = _make_rich_series(150, seed=41)
    views = _align(candles)

    rb_small = FeatureRingBuffer(capacity=32, device="cpu")
    rb_large = FeatureRingBuffer(capacity=256, device="cpu")
    assert isinstance(rb_small, FeatureRingBufferProtocol)

    pipe = FeaturePipeline.from_config(FeaturesConfig(ring_buffer_capacity=256), device="cpu")
    assert isinstance(pipe, FeatureRingBufferProtocol)
    pipe.verify_schema_hash(FEATURE_SCHEMA_HASH)
    with pytest.raises(ValueError):
        pipe.verify_schema_hash("wrong_hash")

    with pytest.raises(IndexError):
        rb_small.get_causal_numpy(0, 4)

    for i, (c, v) in enumerate(zip(candles, views, strict=True)):
        idx_s = rb_small.push_step(v)
        idx_l = rb_large.push_step(v)
        idx_p, pv = pipe.push_candle(c, symbol="BTC/USDT")
        assert idx_s == idx_l == idx_p == i
        assert pv.step_idx == i

    # Step 0 left padding when starting fresh
    rb_zero = FeatureRingBuffer(capacity=32)
    rb_zero.push_step(views[5])  # non-zero initial step_view.step_idx works cleanly
    w0 = rb_zero.get_causal_numpy(0, 8)
    assert w0.shape == (8, F_MKT)
    assert w0.flags.writeable is False
    np.testing.assert_array_equal(w0[:-1], np.zeros((7, F_MKT), dtype=np.float32))

    # Wraparound parity & bounds checking
    w_small = rb_small.get_causal_numpy(149, 16)
    w_large = rb_large.get_causal_numpy(149, 16)
    w_pipe = pipe.get_causal_numpy(149, 16)
    np.testing.assert_allclose(w_small, w_large, atol=1e-6)
    np.testing.assert_array_equal(w_large, w_pipe)

    with pytest.raises(ValueError):
        rb_small.get_causal_numpy(149, 64)
    with pytest.raises(IndexError):
        rb_small.get_causal_numpy(10, 8)  # evicted
    with pytest.raises(IndexError):
        rb_small.get_causal_numpy(120, 16)  # window crosses eviction boundary

    # Cloned Torch tensor isolation
    t_orig = rb_large.get_causal_tensor(149, 16)
    t_mut = rb_large.get_causal_tensor(149, 16)
    t_mut.fill_(999.0)
    t_after = rb_large.get_causal_tensor(149, 16)
    torch.testing.assert_close(t_orig, t_after)

    if torch.backends.mps.is_available():
        rb_mps = FeatureRingBuffer(capacity=256, device="mps")
        for v in views:
            rb_mps.push_step(v)
        t_mps = rb_mps.get_causal_tensor(149, 16)
        assert t_mps.device.type == "mps"
        np.testing.assert_allclose(t_mps.cpu().numpy(), w_large, atol=1e-6)
