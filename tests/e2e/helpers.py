"""Shared opaque-box E2E test helpers, deterministic stimuli, and offline mocks.

All heavy third-party and ``evotrade.*`` imports are strictly lazy inside functions
so ``pytest --collect-only`` remains clean before later milestones land while missing
implementations still fail loudly at test runtime.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import math
import os
import random
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
DATA_FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"
SCRIPTS_DIR = REPO_ROOT / "scripts"
EXPORTS_FINALISTS_DIR = REPO_ROOT / "exports" / "finalists"
FRONTEND_DIR = REPO_ROOT / "frontend"

# 2024-01-01T00:00:00Z in epoch milliseconds (exact 8h funding boundary)
DEFAULT_START_TS_MS = 1_704_067_200_000
ONE_MIN_MS = 60_000
FIVE_MIN_MS = 300_000
EIGHT_HOUR_MS = 28_800_000


def forbidden_sibling_name() -> str:
    """Return the legacy sibling directory name without embedding a raw path literal."""
    return "Are" + "na"


def require_module(mod_path: str) -> Any:
    """Import ``mod_path`` lazily, letting ImportError propagate genuinely."""
    return importlib.import_module(mod_path)


def resolve_attr(obj_or_mod: Any, *candidates: str) -> Any:
    """Return the first existing attribute among ``candidates`` or fail loudly."""
    for name in candidates:
        if hasattr(obj_or_mod, name):
            return getattr(obj_or_mod, name)
    raise AssertionError(f"Expected one of {candidates!r} on {obj_or_mod!r}, none found.")


def call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` filtering ``kwargs`` only if ``fn`` does not accept ``**kwargs``."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def deep_merge_dict(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-merged copy of ``base`` updated with nested ``overrides``."""
    result = copy.deepcopy(base)
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge_dict(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def load_yaml_dict(preset_or_path: str | Path) -> dict[str, Any]:
    """Load a YAML file from ``CONFIGS_DIR/<preset>`` or an explicit Path."""
    import yaml

    path = Path(preset_or_path)
    if not path.is_absolute():
        path = CONFIGS_DIR / path
    assert path.exists(), f"Missing YAML config file: {path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Expected dict YAML root in {path}, got {type(data)}"
    return data


def load_arena_config(
    preset: str | Path = "default.yaml",
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Load a YAML config preset and validate it through ``evotrade.core.config.ArenaConfig``."""
    cfg_mod = require_module("evotrade.core.config")
    arena_cfg_cls = resolve_attr(cfg_mod, "ArenaConfig")
    raw = load_yaml_dict(preset)
    if overrides:
        raw = deep_merge_dict(raw, overrides)
    validator = resolve_attr(arena_cfg_cls, "model_validate")
    return validator(raw)


def write_temp_config(
    tmp_path: Path,
    base_yaml: str | Path = "default.yaml",
    overrides: dict[str, Any] | None = None,
    filename: str = "arena_test.yaml",
) -> Path:
    """Deep-merge ``overrides`` onto ``base_yaml`` and write to ``tmp_path / filename``."""
    import yaml

    raw = load_yaml_dict(base_yaml)
    if overrides:
        raw = deep_merge_dict(raw, overrides)
    out_path = Path(tmp_path) / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return out_path


def get_pair_constraints(symbol: str = "BTC/USDT", **overrides: Any) -> Any:
    """Build ``PairConstraints`` from ``DEFAULT_PAIR_CONSTRAINTS`` with optional overrides."""
    types_mod = require_module("evotrade.core.types")
    defaults = resolve_attr(types_mod, "DEFAULT_PAIR_CONSTRAINTS")
    assert symbol in defaults, f"Symbol {symbol!r} missing from DEFAULT_PAIR_CONSTRAINTS"
    base = defaults[symbol]
    if not overrides:
        return base
    from dataclasses import asdict, is_dataclass, replace

    if is_dataclass(base):
        return replace(base, **overrides)
    if hasattr(base, "model_copy"):
        return base.model_copy(update=overrides)
    constraints_cls = resolve_attr(types_mod, "PairConstraints")
    payload = dict(asdict(base)) if is_dataclass(base) else dict(base.__dict__)
    payload.update(overrides)
    return constraints_cls(**payload)


def make_candle_1m(
    ts_ms: int,
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    volume: float = 100.0,
    funding_rate: float = 0.0,
    spread_bps: float = 2.0,
) -> Any:
    """Construct a frozen ``evotrade.core.types.Candle1m``."""
    types_mod = require_module("evotrade.core.types")
    candle_cls = resolve_attr(types_mod, "Candle1m")
    return candle_cls(
        ts_ms=int(ts_ms),
        open=float(open_p),
        high=float(high_p),
        low=float(low_p),
        close=float(close_p),
        volume=float(volume),
        funding_rate=float(funding_rate),
        spread_bps=float(spread_bps),
    )


def make_flat_series(
    n_bars: int,
    start_ts_ms: int = DEFAULT_START_TS_MS,
    price: float = 50_000.0,
    volume: float = 100.0,
    spread_bps: float = 2.0,
    funding_rate: float = 0.0,
) -> list[Any]:
    """Generate a deterministic flat ``list[Candle1m]`` aligned to 60_000 ms boundaries."""
    return [
        make_candle_1m(
            ts_ms=start_ts_ms + i * ONE_MIN_MS,
            open_p=price,
            high_p=price,
            low_p=price,
            close_p=price,
            volume=volume,
            funding_rate=funding_rate,
            spread_bps=spread_bps,
        )
        for i in range(n_bars)
    ]


def make_trending_series(
    n_bars: int,
    start_ts_ms: int = DEFAULT_START_TS_MS,
    start_price: float = 50_000.0,
    step_ret: float = 0.001,
    wick_bps: float = 5.0,
    volume: float = 120.0,
    spread_bps: float = 2.0,
) -> list[Any]:
    """Generate a monotonic up or down ``list[Candle1m]`` with valid OHLC invariants."""
    candles: list[Any] = []
    cur = float(start_price)
    wick_frac = wick_bps / 10_000.0
    for i in range(n_bars):
        op = cur
        cl = op * (1.0 + step_ret)
        hi = max(op, cl) * (1.0 + wick_frac)
        lo = min(op, cl) * (1.0 - wick_frac)
        candles.append(
            make_candle_1m(
                ts_ms=start_ts_ms + i * ONE_MIN_MS,
                open_p=op,
                high_p=hi,
                low_p=lo,
                close_p=cl,
                volume=volume * (1.0 + 0.05 * math.sin(i * 0.3)),
                spread_bps=spread_bps,
            )
        )
        cur = cl
    return candles


def make_volatile_series(
    n_bars: int,
    seed: int = 42,
    start_ts_ms: int = DEFAULT_START_TS_MS,
    start_price: float = 50_000.0,
    sigma: float = 0.004,
) -> list[Any]:
    """Generate a deterministic multi-oscillation ``list[Candle1m]`` rich enough for indicators."""
    import numpy as np

    rng = np.random.default_rng(seed)
    candles: list[Any] = []
    cur = float(start_price)
    for i in range(n_bars):
        drift = 0.0005 * math.sin(i / 18.0)
        shock = float(rng.normal(0.0, sigma))
        op = cur
        cl = max(1e-3, op * math.exp(drift + shock))
        wick_up = abs(float(rng.normal(0.0, sigma * 0.5)))
        wick_dn = abs(float(rng.normal(0.0, sigma * 0.5)))
        hi = max(op, cl) * (1.0 + wick_up)
        lo = max(1e-4, min(op, cl) * (1.0 - wick_dn))
        vol = max(1.0, 100.0 * (1.0 + 0.6 * abs(shock / max(sigma, 1e-6))))
        candles.append(
            make_candle_1m(
                ts_ms=start_ts_ms + i * ONE_MIN_MS,
                open_p=op,
                high_p=hi,
                low_p=lo,
                close_p=cl,
                volume=vol,
                spread_bps=2.0 + 1.5 * abs(shock / max(sigma, 1e-6)),
            )
        )
        cur = cl
    return candles


def make_funding_crossing_series(
    n_pre: int = 5,
    n_post: int = 5,
    base_price: float = 50_000.0,
    funding_rate: float = 0.001,
) -> list[Any]:
    """Create candles crossing ``08:00:00 UTC`` so bar index ``n_pre`` has open at 08:00 UTC.

    Bar ``i = n_pre - 1`` closes at ``08:00:00 UTC``; bar ``i = n_pre`` opens at ``08:00:00 UTC``
    (where 8h funding settles at ``Open[t+1]`` per PROJECT.md § Interface Contracts).
    """
    eight_am_ms = DEFAULT_START_TS_MS + EIGHT_HOUR_MS
    start_ts_ms = eight_am_ms - n_pre * ONE_MIN_MS
    total = n_pre + n_post
    return [
        make_candle_1m(
            ts_ms=start_ts_ms + i * ONE_MIN_MS,
            open_p=base_price,
            high_p=base_price * 1.0005,
            low_p=base_price * 0.9995,
            close_p=base_price,
            volume=150.0,
            funding_rate=funding_rate,
            spread_bps=0.0,
        )
        for i in range(total)
    ]


def make_synthetic_ohlcv(
    n_1m: int,
    *,
    seed: int = 42,
    start_ts_ms: int = DEFAULT_START_TS_MS,
    regime_sequence: list[str] | None = None,
    base_price: float = 50_000.0,
    vol_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Generate deterministic aligned 1m OHLCV dicts across specified market regimes.

    When ``regime_sequence`` contains ``"bull_trend"``, embeds a clean causal upward
    momentum signal suitable for positive validation benchmarks.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    regimes = regime_sequence or ["bull_trend", "sideways", "bear_trend", "high_vol_crash"]
    seg_len = max(1, math.ceil(n_1m / len(regimes)))
    rows: list[dict[str, Any]] = []
    cur = float(base_price)

    for i in range(n_1m):
        regime = regimes[min(len(regimes) - 1, i // seg_len)]
        if regime == "bull_trend":
            drift = 0.0007 + 0.0002 * math.sin(i / 10.0)
            sigma = 0.0012 * vol_scale
        elif regime == "bear_trend":
            drift = -0.0006
            sigma = 0.0018 * vol_scale
        elif regime == "high_vol_crash":
            drift = -0.0018 if (i % 17 == 0) else -0.0003
            sigma = 0.0075 * vol_scale
        else:  # sideways
            drift = 0.0004 * math.sin(i / 6.0)
            sigma = 0.0015 * vol_scale

        op = cur
        ret = drift + float(rng.normal(0.0, sigma))
        cl = max(1e-3, op * math.exp(ret))
        wick_up = abs(float(rng.normal(0.0, max(sigma * 0.4, 1e-4))))
        wick_dn = abs(float(rng.normal(0.0, max(sigma * 0.4, 1e-4))))
        hi = max(op, cl) * (1.0 + wick_up)
        lo = max(1e-4, min(op, cl) * (1.0 - wick_dn))
        diurnal = 1.0 + 0.5 * math.sin(2.0 * math.pi * ((i % 1440) / 1440.0))
        vol = max(1.0, 100.0 * diurnal * (1.0 + 2.0 * abs(ret / max(sigma, 1e-5))))
        rows.append(
            {
                "ts_ms": start_ts_ms + i * ONE_MIN_MS,
                "open": float(op),
                "high": float(hi),
                "low": float(lo),
                "close": float(cl),
                "volume": float(vol),
                "funding_rate": 0.0001,
                "spread_bps": 2.0,
                "regime_tag": regime,
            }
        )
        cur = cl
    return rows


def candles_from_ohlcv_dicts(rows: list[dict[str, Any]]) -> list[Any]:
    """Convert OHLCV dict rows into ``list[Candle1m]``."""
    return [
        make_candle_1m(
            ts_ms=int(r["ts_ms"]),
            open_p=float(r["open"]),
            high_p=float(r["high"]),
            low_p=float(r["low"]),
            close_p=float(r["close"]),
            volume=float(r.get("volume", 100.0)),
            funding_rate=float(r.get("funding_rate", 0.0)),
            spread_bps=float(r.get("spread_bps", 2.0)),
        )
        for r in rows
    ]


def scale_candles_1m(
    candles: list[Any],
    price_factor: float,
    volume_factor: float = 1.0,
) -> list[Any]:
    """Return price- and volume-scaled copies of ``candles`` preserving timestamps & rates."""
    return [
        make_candle_1m(
            ts_ms=c.ts_ms,
            open_p=c.open * price_factor,
            high_p=c.high * price_factor,
            low_p=c.low * price_factor,
            close_p=c.close * price_factor,
            volume=c.volume * volume_factor,
            funding_rate=getattr(c, "funding_rate", 0.0),
            spread_bps=getattr(c, "spread_bps", 2.0),
        )
        for c in candles
    ]


def mutate_future_candles_1m(
    candles: list[Any],
    cutoff_idx: int,
    seed: int = 999,
) -> list[Any]:
    """Keep ``candles[:cutoff_idx + 1]`` bit-identical and wildly mutate bars ``> cutoff_idx``."""
    rng = random.Random(seed)
    out = list(candles[: cutoff_idx + 1])
    for c in candles[cutoff_idx + 1 :]:
        mult = rng.choice([0.35, 0.65, 1.85, 3.2])
        op = max(1e-4, c.open * mult)
        cl = max(1e-4, c.close * mult * rng.uniform(0.85, 1.25))
        hi = max(op, cl) * rng.uniform(1.01, 1.18)
        lo = max(1e-5, min(op, cl) * rng.uniform(0.82, 0.99))
        out.append(
            make_candle_1m(
                ts_ms=c.ts_ms,
                open_p=op,
                high_p=hi,
                low_p=lo,
                close_p=cl,
                volume=max(1.0, c.volume * rng.uniform(0.1, 25.0)),
                funding_rate=getattr(c, "funding_rate", 0.0),
                spread_bps=getattr(c, "spread_bps", 2.0),
            )
        )
    return out


def write_parquet_fixture(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write ``rows`` as a Parquet table in ``tmp_path`` for offline historical feeds."""
    import pandas as pd

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    return out_path


def align_1m_series(
    candles_1m: list[Any],
    symbol: str = "BTC/USDT",
    source_mode: str = "synthetic",
) -> list[Any]:
    """Invoke ``evotrade.sim.timeframe`` causal aligner to produce ``list[MarketStepView]``."""
    types_mod = require_module("evotrade.core.types")
    view_cls = resolve_attr(types_mod, "MarketStepView")
    tf_mod = require_module("evotrade.sim.timeframe")

    for fn_name in ("align_1m_to_step_views", "build_market_step_views", "align_candles"):
        if hasattr(tf_mod, fn_name):
            return list(
                call_with_supported_kwargs(
                    getattr(tf_mod, fn_name),
                    candles_1m,
                    symbol=symbol,
                    source_mode=source_mode,
                )
            )

    aligner_cls = resolve_attr(tf_mod, "TimeframeAligner", "CausalTimeframeAligner")
    aligner = aligner_cls()
    if hasattr(aligner, "align_series"):
        return list(aligner.align_series(candles_1m))
    if hasattr(aligner, "push"):
        views: list[Any] = []
        for idx, c in enumerate(candles_1m):
            last_5m, partial_5m = aligner.push(c)
            views.append(
                view_cls(
                    step_idx=idx,
                    symbol=symbol,
                    candle_1m=c,
                    last_closed_5m=last_5m,
                    partial_5m=partial_5m,
                    is_funding_step=(c.ts_ms % EIGHT_HOUR_MS == 0),
                    source_mode=source_mode,
                )
            )
        return views
    raise AssertionError("No supported align method found on evotrade.sim.timeframe")


def build_feature_buffer(capacity: int = 2048, device: str = "cpu") -> Any:
    """Instantiate ``FeaturePipeline`` / ``FeatureRingBuffer`` from ``evotrade.features``."""
    import torch

    feat_mod = require_module("evotrade.features")
    rb_mod = require_module("evotrade.features.ring_buffer")
    dev = torch.device(device)
    for mod in (feat_mod, rb_mod):
        for cls_name in ("FeaturePipeline", "FeatureRingBuffer"):
            if hasattr(mod, cls_name):
                cls = getattr(mod, cls_name)
                return call_with_supported_kwargs(cls, capacity=capacity, device=dev)
    raise AssertionError("FeaturePipeline / FeatureRingBuffer not found in evotrade.features")


def get_all_breeds() -> list[Any]:
    """Return all 6 canonical ``BreedType`` values from ``evotrade.core.types``."""
    types_mod = require_module("evotrade.core.types")
    breed_enum = resolve_attr(types_mod, "BreedType")
    breeds = list(breed_enum)
    assert len(breeds) == 6, f"Expected 6 BreedType values, got {breeds}"
    return breeds


def build_agent_and_evaluator(
    breed: Any,
    seed: int = 42,
    device: str = "cpu",
    genome: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Use ``evotrade.breeds.registry`` to build ``(BaseAgent, BatchedBreedEvaluator)``."""
    import torch

    reg_mod = require_module("evotrade.breeds.registry")
    dev = torch.device(device)

    agent = None
    if hasattr(reg_mod, "create_agent"):
        agent = call_with_supported_kwargs(
            reg_mod.create_agent,
            breed=breed,
            bot_id=f"test_{getattr(breed, 'value', breed)}_{seed}",
            seed=seed,
            genome=genome,
        )
    elif hasattr(reg_mod, "BreedRegistry"):
        reg = reg_mod.BreedRegistry()
        agent = call_with_supported_kwargs(
            resolve_attr(reg, "create_agent", "build_agent"),
            breed=breed,
            bot_id=f"test_{getattr(breed, 'value', breed)}_{seed}",
            seed=seed,
            genome=genome,
        )
    else:
        raise AssertionError("Expected create_agent or BreedRegistry in evotrade.breeds.registry")

    evaluator = None
    if hasattr(reg_mod, "create_evaluator"):
        evaluator = call_with_supported_kwargs(reg_mod.create_evaluator, breed=breed, device=dev)
    elif hasattr(reg_mod, "get_evaluator"):
        evaluator = call_with_supported_kwargs(reg_mod.get_evaluator, breed=breed, device=dev)
    elif hasattr(reg_mod, "BreedRegistry"):
        reg = reg_mod.BreedRegistry()
        evaluator = call_with_supported_kwargs(
            resolve_attr(reg, "create_evaluator", "get_evaluator"),
            breed=breed,
            device=dev,
        )
    else:
        raise AssertionError(
            "Expected create_evaluator or get_evaluator in evotrade.breeds.registry"
        )

    return agent, evaluator


def run_causal_sim_episode(
    candles_1m: list[Any],
    decision_fn: Callable[[int, Any, Any], Any],
    constraints: Any,
    initial_capital: float = 100.0,
    timing_genes: Any | None = None,
    symbol: str = "BTC/USDT",
    micro_config: Any | None = None,
    latency_candles: int = 0,
) -> tuple[Any, list[Any], list[Any]]:
    """Drive ``evotrade.sim.engine.SimulatorEngine`` step-by-step causally (``t -> t+1``).

    Returns ``(final_account_state, step_accounts, events)``.
    """
    from collections import deque

    types_mod = require_module("evotrade.core.types")
    timing_cls = resolve_attr(types_mod, "TimingGenes")
    side_cls = resolve_attr(types_mod, "PositionSide")
    order_cls = resolve_attr(types_mod, "OrderType")
    dec_cls = resolve_attr(types_mod, "AgentDecision")
    engine_mod = require_module("evotrade.sim.engine")
    engine_cls = resolve_attr(engine_mod, "SimulatorEngine", "FuturesSimulator", "SimEngine")

    tg = timing_genes if timing_genes is not None else timing_cls()
    engine = call_with_supported_kwargs(
        engine_cls,
        constraints=constraints,
        initial_capital=initial_capital,
        max_leverage=constraints.max_leverage,
        micro_config=micro_config,
    )
    step_views = align_1m_series(candles_1m, symbol=symbol, source_mode="synthetic")
    if not step_views:
        return engine.initial_account(), [], []

    if hasattr(engine, "seed_volatility"):
        engine.seed_volatility(step_views[0].candle_1m)

    history: list[Any] = [copy.deepcopy(engine.state)]
    events: list[Any] = []
    flat_dec = dec_cls(
        direction=side_cls.FLAT,
        size_pct=0.0,
        order_type=order_cls.MARKET,
        limit_offset_atr=0.0,
        post_only=False,
        sl_atr_mult=2.0,
        tp_atr_mult=3.0,
    )
    pending: deque[Any] = deque([flat_dec] * max(0, int(latency_candles)))

    for idx in range(len(step_views) - 1):
        cur_view = step_views[idx]
        next_view = step_views[idx + 1]
        raw_decision = decision_fn(idx, cur_view, engine.state)
        if latency_candles > 0:
            pending.append(raw_decision)
            decision = pending.popleft()
        else:
            decision = raw_decision
        report = engine.step(
            decision=decision,
            timing_genes=tg,
            prev_close=cur_view.candle_1m.close,
            candle_next=next_view.candle_1m,
            step_idx=next_view.step_idx,
            is_funding_step=next_view.is_funding_step,
        )
        events.extend(report.events)
        history.append(copy.deepcopy(engine.state))

    return engine.state, history, events


class MockCCXTExchange:
    """Offline mock matching CCXT binanceusdm / bybit sandboxes and demo trading."""

    def __init__(
        self,
        exchange_id: str = "binanceusdm",
        ohlcv_bars: list[list[float]] | None = None,
        balance_usdt: float = 100.0,
    ) -> None:
        self.id = exchange_id
        self.sandbox_mode_enabled = False
        self.demo_trading_enabled = False
        self.orders_placed: list[dict[str, Any]] = []
        self.load_markets_calls = 0
        self.balance_usdt = float(balance_usdt)
        self.options: dict[str, Any] = {}
        self.markets: dict[str, Any] = {
            "BTC/USDT": {
                "symbol": "BTC/USDT",
                "precision": {"amount": 0.001, "price": 0.1},
                "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.001}},
            },
            "ETH/USDT": {
                "symbol": "ETH/USDT",
                "precision": {"amount": 0.001, "price": 0.01},
                "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.001}},
            },
            "SOL/USDT": {
                "symbol": "SOL/USDT",
                "precision": {"amount": 0.01, "price": 0.001},
                "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.01}},
            },
        }
        if ohlcv_bars is None:
            rows = make_synthetic_ohlcv(120, seed=77, regime_sequence=["bull_trend"])
            self._ohlcv = [
                [r["ts_ms"], r["open"], r["high"], r["low"], r["close"], r["volume"]] for r in rows
            ]
        else:
            self._ohlcv = list(ohlcv_bars)

    def set_sandbox_mode(self, enabled: bool) -> None:
        if enabled and self.demo_trading_enabled and "bybit" in self.id:
            raise RuntimeError("NotSupported: Bybit cannot enable sandbox and demo simultaneously")
        self.sandbox_mode_enabled = bool(enabled)

    def enable_demo_trading(self, enabled: bool) -> None:
        if enabled and self.sandbox_mode_enabled and "bybit" in self.id:
            raise RuntimeError("NotSupported: Bybit cannot enable demo and sandbox simultaneously")
        self.demo_trading_enabled = bool(enabled)

    def load_markets(self, reload: bool = False) -> dict[str, Any]:
        self.load_markets_calls += 1
        return self.markets

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: int | None = None,
        limit: int = 100,
    ) -> list[list[float]]:
        bars = self._ohlcv
        if timeframe == "5m":
            bars_5m: list[list[float]] = []
            for idx in range(0, len(bars) - (len(bars) % 5), 5):
                chunk = bars[idx : idx + 5]
                bars_5m.append(
                    [
                        chunk[0][0],
                        chunk[0][1],
                        max(c[2] for c in chunk),
                        min(c[3] for c in chunk),
                        chunk[-1][4],
                        sum(c[5] for c in chunk),
                    ]
                )
            bars = bars_5m
        if since is not None:
            bars = [b for b in bars if b[0] >= since]
        return bars[-limit:]

    def fetch_balance(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "USDT": {"free": self.balance_usdt, "used": 0.0, "total": self.balance_usdt},
            "free": {"USDT": self.balance_usdt},
            "total": {"USDT": self.balance_usdt},
        }

    def create_order(
        self,
        symbol: str,
        type: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if amount <= 0:
            raise ValueError(f"Order amount must be > 0, got {amount}")
        order = {
            "id": f"mock-order-{len(self.orders_placed) + 1}",
            "symbol": symbol,
            "type": type,
            "side": side,
            "amount": float(amount),
            "price": price if price is not None else self._ohlcv[-1][4],
            "params": dict(params or {}),
            "status": "closed" if type.lower() == "market" else "open",
            "filled": float(amount) if type.lower() == "market" else 0.0,
        }
        self.orders_placed.append(order)
        return order


def install_offline_ccxt_mocks(
    monkeypatch: Any,
    ohlcv_bars: list[list[float]] | None = None,
    balance_usdt: float = 100.0,
) -> dict[str, MockCCXTExchange]:
    """Patch ``ccxt`` exchange constructors and block non-localhost HTTP calls."""
    import urllib.request

    ccxt = require_module("ccxt")
    created: dict[str, MockCCXTExchange] = {}

    def _factory(ex_id: str):
        def _ctor(config: dict[str, Any] | None = None) -> MockCCXTExchange:
            inst = MockCCXTExchange(
                exchange_id=ex_id,
                ohlcv_bars=ohlcv_bars,
                balance_usdt=balance_usdt,
            )
            created[ex_id] = inst
            return inst

        return _ctor

    for ex_id in ("binanceusdm", "binance", "bybit"):
        if hasattr(ccxt, ex_id):
            monkeypatch.setattr(ccxt, ex_id, _factory(ex_id))

    orig_urlopen = urllib.request.urlopen

    def _guarded_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
        target = getattr(url, "full_url", str(url))
        if not ("127.0.0.1" in target or "localhost" in target):
            raise RuntimeError(f"Live network calls forbidden in E2E tests: {target}")
        return orig_urlopen(url, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
    return created


def assert_valid_finalist_bundle(
    bundle_dir: Path,
    expected_schema_hash: str,
) -> dict[str, Any]:
    """Verify exported finalist bundle files, JSON/YAML validity, and schema hash parity."""
    import yaml

    bdir = Path(bundle_dir)
    assert bdir.is_dir(), f"Finalist bundle directory missing: {bdir}"
    required_files = [
        "manifest.json",
        "genome.json",
        "config.yaml",
        "validation_report.json",
        "agent_runner.py",
        "README.md",
    ]
    for fname in required_files:
        fpath = bdir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, (
            f"Missing or empty bundle file: {fpath}"
        )

    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("feature_schema_hash") == expected_schema_hash, (
        f"Schema hash mismatch: {manifest.get('feature_schema_hash')} != {expected_schema_hash}"
    )
    genome = json.loads((bdir / "genome.json").read_text(encoding="utf-8"))
    assert isinstance(genome, dict) and len(genome) > 0
    val_report = json.loads((bdir / "validation_report.json").read_text(encoding="utf-8"))
    assert val_report.get("passed") is True
    cfg_data = yaml.safe_load((bdir / "config.yaml").read_text(encoding="utf-8"))
    assert isinstance(cfg_data, dict)

    breed_str = str(manifest.get("breed", "")).lower()
    if any(k in breed_str for k in ("neural", "mixture", "moe", "hybrid")):
        weights_path = bdir / "weights.pt"
        if not weights_path.exists():
            # Allow inline weights in genome if architecture serialized weights there,
            # otherwise require weights.pt as specified in PROJECT.md.
            assert "weights" in genome or "state_dict" in genome, (
                f"Expected weights.pt for neural/MoE/hybrid finalist in {bdir}"
            )
    return manifest


def find_free_port() -> int:
    """Bind an ephemeral localhost TCP port and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def available_torch_devices() -> list[str]:
    """Return ``['cpu']`` plus any available PyTorch accelerator (``mps`` / ``cuda``)."""
    import torch

    devices = ["cpu"]
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def preferred_torch_device() -> str:
    """Return best available PyTorch device (``cuda`` > ``mps`` > ``cpu``)."""
    devs = available_torch_devices()
    for candidate in ("cuda", "mps", "cpu"):
        if candidate in devs:
            return candidate
    return "cpu"


def run_cli_subprocess(
    args: list[str],
    cwd: Path | None = None,
    timeout: int = 30,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute ``[sys.executable, *args]`` cleanly inside ``cwd`` (defaults to ``REPO_ROOT``)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
