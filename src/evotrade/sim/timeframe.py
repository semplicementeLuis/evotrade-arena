"""Strictly causal 1m -> 5m timeframe alignment with partial intra-5m tracking."""

from __future__ import annotations

from evotrade.core.types import Candle1m, Candle5m, PartialCandle5m


class TimeframeAligner:
    """Aggregates sequential 1m bars into closed 5m bars and causal partial 5m views."""

    def __init__(self) -> None:
        self._last_1m_ts_ms: int | None = None
        self._last_closed_5m: Candle5m | None = None
        self._bucket_ts_ms: int | None = None
        self._open: float = 0.0
        self._high: float = 0.0
        self._low: float = 0.0
        self._close: float = 0.0
        self._volume: float = 0.0
        self._count_in_bucket: int = 0
        self._bucket_closed: bool = False

    def reset(self) -> None:
        """Clear all accumulated 1m and 5m state."""
        self._last_1m_ts_ms = None
        self._last_closed_5m = None
        self._bucket_ts_ms = None
        self._open = 0.0
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self._volume = 0.0
        self._count_in_bucket = 0
        self._bucket_closed = False

    @property
    def last_closed_5m(self) -> Candle5m | None:
        return self._last_closed_5m

    def push(self, candle: Candle1m) -> tuple[Candle5m | None, PartialCandle5m]:
        """Ingest one 1m bar and return (last_closed_5m, partial_5m) causally."""
        if candle.ts_ms % 60_000 != 0:
            raise ValueError(f"Candle1m.ts_ms ({candle.ts_ms}) must align to 60_000 ms boundary")
        if self._last_1m_ts_ms is not None and candle.ts_ms <= self._last_1m_ts_ms:
            raise ValueError(f"Non-monotonic 1m timestamp: {candle.ts_ms} <= {self._last_1m_ts_ms}")
        self._last_1m_ts_ms = candle.ts_ms

        bucket_ts = (candle.ts_ms // 300_000) * 300_000
        elapsed_minutes = ((candle.ts_ms - bucket_ts) // 60_000) + 1

        if self._bucket_ts_ms != bucket_ts:
            if self._bucket_ts_ms is not None and not self._bucket_closed:
                self._last_closed_5m = Candle5m(
                    ts_ms=self._bucket_ts_ms,
                    close_ts_ms=self._bucket_ts_ms + 300_000,
                    open=self._open,
                    high=self._high,
                    low=self._low,
                    close=self._close,
                    volume=self._volume,
                )
            self._bucket_ts_ms = bucket_ts
            self._open = candle.open
            self._high = candle.high
            self._low = candle.low
            self._close = candle.close
            self._volume = candle.volume
            self._count_in_bucket = 1
            self._bucket_closed = False
        else:
            self._high = max(self._high, candle.high)
            self._low = min(self._low, candle.low)
            self._close = candle.close
            self._volume += candle.volume
            self._count_in_bucket += 1

        is_5m_close = (candle.ts_ms - bucket_ts) == 240_000
        partial_5m = PartialCandle5m(
            bucket_ts_ms=bucket_ts,
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
            elapsed_minutes=elapsed_minutes,
            progress=elapsed_minutes / 5.0,
            is_5m_close=is_5m_close,
        )

        if is_5m_close:
            self._last_closed_5m = Candle5m(
                ts_ms=bucket_ts,
                close_ts_ms=bucket_ts + 300_000,
                open=self._open,
                high=self._high,
                low=self._low,
                close=self._close,
                volume=self._volume,
            )
            self._bucket_closed = True

        if (
            self._last_closed_5m is not None
            and self._last_closed_5m.close_ts_ms > candle.close_ts_ms
        ):
            raise AssertionError("Causal 5m alignment invariant violated")

        return self._last_closed_5m, partial_5m
