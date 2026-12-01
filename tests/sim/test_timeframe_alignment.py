"""Strictly causal 1m -> 5m timeframe alignment tests (R1-07)."""

from __future__ import annotations

import pytest
from tests.conftest import make_candle

from evotrade.sim.timeframe import TimeframeAligner


def test_causal_5m_boundary_and_partial_5m() -> None:
    """5m bar becomes visible ONLY on the 5th 1m bar close (close_ts_5m <= close_ts_1m)."""
    aligner = TimeframeAligner()
    # 2025-01-15T12:00:00Z = 1_736_942_400_000
    t_1200 = 1_736_942_400_000
    assert t_1200 % 300_000 == 0

    bars = [
        make_candle(
            t_1200 + i * 60_000,
            open_=100.0 + i,
            high=102.0 + i,
            low=99.0 + i,
            close=101.0 + i,
            volume=10.0 + i,
        )
        for i in range(10)
    ]

    # Minutes 0..3 (12:00..12:03): no closed 5m yet; partial progresses 0.2 -> 0.8
    for i in range(4):
        closed_5m, partial_5m = aligner.push(bars[i])
        assert closed_5m is None
        assert partial_5m.bucket_ts_ms == t_1200
        assert partial_5m.elapsed_minutes == i + 1
        assert abs(partial_5m.progress - (i + 1) / 5.0) < 1e-12
        assert partial_5m.is_5m_close is False
        assert partial_5m.open == bars[0].open
        assert partial_5m.close == bars[i].close

    # Minute 4 (12:04, closes at 12:05): first closed 5m emitted!
    closed_5m, partial_5m = aligner.push(bars[4])
    assert closed_5m is not None
    assert closed_5m.ts_ms == t_1200
    assert closed_5m.close_ts_ms == t_1200 + 300_000 == bars[4].close_ts_ms
    assert closed_5m.open == bars[0].open
    assert closed_5m.high == max(b.high for b in bars[:5])
    assert closed_5m.low == min(b.low for b in bars[:5])
    assert closed_5m.close == bars[4].close
    assert abs(closed_5m.volume - sum(b.volume for b in bars[:5])) < 1e-12
    assert partial_5m.is_5m_close is True
    assert partial_5m.progress == 1.0

    # Minutes 5..8 (12:05..12:08): last_closed_5m remains 12:00..12:05 (never leaks 12:05..12:10)
    for i in range(5, 9):
        closed_5m, partial_5m = aligner.push(bars[i])
        assert closed_5m is not None
        assert closed_5m.ts_ms == t_1200
        assert closed_5m.close_ts_ms <= bars[i].close_ts_ms
        assert partial_5m.bucket_ts_ms == t_1200 + 300_000
        assert partial_5m.elapsed_minutes == (i - 5) + 1
        assert partial_5m.is_5m_close is False

    # Minute 9 (12:09): second closed 5m emitted
    closed_5m, partial_5m = aligner.push(bars[9])
    assert closed_5m is not None
    assert closed_5m.ts_ms == t_1200 + 300_000
    assert closed_5m.close_ts_ms == bars[9].close_ts_ms


def test_aligner_rejects_non_aligned_or_non_monotonic() -> None:
    aligner = TimeframeAligner()
    t_1200 = 1_736_942_400_000
    with pytest.raises(ValueError, match="60_000"):
        aligner.push(make_candle(t_1200 + 1000, 100.0, 101.0, 99.0, 100.0))

    aligner.push(make_candle(t_1200, 100.0, 101.0, 99.0, 100.0))
    with pytest.raises(ValueError, match="Non-monotonic"):
        aligner.push(make_candle(t_1200, 100.0, 101.0, 99.0, 100.0))


def test_aligner_closes_bucket_when_minute_04_is_missing() -> None:
    """Bug 5 regression: skipping :04 bar still closes previous 5m bucket on next bucket entry."""
    aligner = TimeframeAligner()
    t0 = 1_736_942_400_000  # 12:00:00Z (multiple of 300_000)

    c0 = make_candle(t0, 100.0, 103.0, 99.0, 101.0, volume=10.0)
    c1 = make_candle(t0 + 60_000, 101.0, 105.0, 98.0, 102.0, volume=15.0)
    # Skip :02, :03, :04 and jump straight into next 5m bucket (:05 = t0 + 300_000)
    c5 = make_candle(t0 + 300_000, 102.0, 104.0, 101.0, 103.0, volume=20.0)

    closed0, _ = aligner.push(c0)
    assert closed0 is None
    closed1, _ = aligner.push(c1)
    assert closed1 is None

    closed5, partial5 = aligner.push(c5)
    assert closed5 is not None
    assert closed5.ts_ms == t0
    assert closed5.close_ts_ms == t0 + 300_000
    assert closed5.open == 100.0
    assert closed5.high == 105.0
    assert closed5.low == 98.0
    assert closed5.close == 102.0
    assert abs(closed5.volume - 25.0) < 1e-12
    assert partial5.bucket_ts_ms == t0 + 300_000
    assert partial5.elapsed_minutes == 1
    assert partial5.is_5m_close is False
