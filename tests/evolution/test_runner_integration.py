"""Integration tests for ArenaRunner, TelemetryStateBuffer, ArenaControlState, and devices."""

from __future__ import annotations

import copy
import warnings

import torch

from evotrade.core.config import SyntheticParamsConfig, load_config
from evotrade.core.types import BreedType, MarketStepView, RegimeTag
from evotrade.data.synthetic import SyntheticMarketGenerator
from evotrade.ecology.runner import (
    ArenaControlState,
    ArenaRunner,
    EcologyRunner,
    HeadlessRunner,
    TelemetryStateBuffer,
)
from evotrade.sim.timeframe import TimeframeAligner


def _make_views(n: int, seed: int, regime_seq: list[RegimeTag]) -> list[MarketStepView]:
    gen = SyntheticMarketGenerator(
        params=SyntheticParamsConfig(base_price=2000.0),
        seed=seed,
        symbol="ETH/USDT",
        start_ts_ms=1_736_917_200_000,
    )
    aligner = TimeframeAligner()
    views: list[MarketStepView] = []
    block = max(1, n // len(regime_seq))
    for i in range(n):
        reg = regime_seq[min(len(regime_seq) - 1, i // block)]
        candle, _ = gen.next_bar()
        last_5m, partial_5m = aligner.push(candle)
        views.append(
            MarketStepView(
                step_idx=i,
                symbol="ETH/USDT",
                candle_1m=candle,
                last_closed_5m=last_5m,
                partial_5m=partial_5m,
                is_funding_step=(candle.ts_ms % 28_800_000 == 0),
                source_mode="synthetic",
                regime_tag=reg,
            )
        )
    return views


def test_runner_full_ecology_lifecycle_and_external_sync() -> None:
    assert ArenaRunner is EcologyRunner and ArenaRunner is HeadlessRunner
    cfg = load_config(
        overrides={
            "sim": {"symbol": "ETH/USDT"},
            "data": {"symbol": "ETH/USDT", "mode": "synthetic_only"},
            "ecology": {
                "min_age_candles": 40,
                "min_closed_trades": 1,
                "newborn_grace_candles": 20,
                "inactivity_grace_hours": 0.5,
                "regime_shift_cooldown_candles": 20,
            },
        }
    )
    runner = ArenaRunner(config=cfg, seed=101, device="cpu")
    views = _make_views(
        180,
        seed=101,
        regime_seq=[
            RegimeTag.BULL_TREND,
            RegimeTag.HIGH_VOL_CRASH,
            RegimeTag.SIDEWAYS,
            RegimeTag.BEAR_TREND,
        ],
    )
    seen_hashes: dict[str, str] = {b.bot_id: b.genome_hash for b in runner.population.bots}

    for i, v in enumerate(views):
        if i == 80:
            # Externally liquidate 20 bots -> runner must sync into sim & respawn cleanly
            for b in runner.population.bots[:20]:
                b.account.equity = 0.0
                b.account.wallet_balance = 0.0
                b.account.liquidated = True
        tel = runner.step(v)
        assert len(runner.population.bots) == 144
        for br in BreedType:
            assert sum(1 for b in runner.population.bots if b.breed == br) >= 14
        for b in runner.population.bots:
            if b.bot_id in seen_hashes:
                assert b.genome_hash == seen_hashes[b.bot_id]
            else:
                seen_hashes[b.bot_id] = b.genome_hash
                assert b.bot_id not in b.parent_ids

    assert tel["deaths_total"] >= 20
    assert tel["births_total"] >= 20
    assert isinstance(tel["indicator_usage"], dict)
    assert len(tel["indicator_usage"]) > 0
    assert tel["cryobank"]["capacity_per_regime"] == 24


def test_runner_bit_identical_determinism() -> None:
    cfg = load_config(
        overrides={
            "sim": {"symbol": "ETH/USDT"},
            "data": {"symbol": "ETH/USDT", "mode": "synthetic_only"},
            "ecology": {
                "min_age_candles": 30,
                "min_closed_trades": 1,
                "newborn_grace_candles": 15,
                "inactivity_grace_hours": 0.25,
            },
        }
    )
    views = _make_views(
        120,
        seed=2026,
        regime_seq=[RegimeTag.BULL_TREND, RegimeTag.HIGH_VOL_CRASH, RegimeTag.BEAR_TREND],
    )

    def _run() -> list[tuple[str, str, float, int]]:
        r = ArenaRunner(config=cfg, seed=2026, device="cpu")
        for v in views:
            r.step(v)
        return [
            (b.bot_id, b.genome_hash, float(b.account.equity), int(b.account.total_trades))
            for b in r.population.bots
        ]

    assert _run() == _run()


def test_control_state_and_telemetry_buffer_coalescing() -> None:
    ctrl = ArenaControlState()
    assert ctrl.paused is False
    ctrl.set_paused(True)
    assert ctrl.paused is True
    ctrl.set_speed(2.5)
    assert ctrl.speed_multiplier == 2.5
    ctrl.set_mutation_rates(small_mutation_rate=0.4, large_mutation_rate=0.05)
    assert ctrl.small_mutation_rate == 0.4
    assert ctrl.large_mutation_rate == 0.05
    ctrl.queue_synthetic_params(volatility_scale=1.5)
    assert ctrl.pop_synthetic_params() == {"volatility_scale": 1.5}
    assert ctrl.pop_synthetic_params() is None

    buf = TelemetryStateBuffer()
    s1 = buf.publish({"step_idx": 1, "regime": "bull_trend", "a": 1})
    s2 = buf.publish({"step_idx": 2, "regime": "bull_trend", "a": 1})
    s3 = buf.publish({"step_idx": 3, "regime": "bear_trend", "a": 1})
    assert (s1, s2, s3) == (1, 2, 3)

    snap = buf.get_snapshot()
    assert snap["type"] == "snapshot"
    assert snap["seq"] == 3
    assert snap["payload"]["regime"] == "bear_trend"

    delta = buf.get_delta(since_seq=1)
    assert delta["type"] == "delta"
    assert delta["seq"] == 3
    assert delta["payload"] == {"step_idx": 3, "regime": "bear_trend"}


def test_runner_headless_turbo_cpu_and_available_accelerator() -> None:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")

    for dev in devices:
        cfg = load_config(
            overrides={
                "data": {"mode": "synthetic_only"},
                "server": {"compute_mode": "headless_turbo", "device": dev},
            }
        )
        runner = ArenaRunner(config=cfg, seed=55, device=dev)
        tel = runner.run_headless_turbo(30)
        assert tel["steps_executed"] == 30
        assert tel["population_size"] == 144


def test_runner_step_return_dict_no_aliasing() -> None:
    cfg = load_config(overrides={"data": {"mode": "synthetic_only"}})
    runner = ArenaRunner(config=cfg, seed=88, device="cpu")
    views = _make_views(2, seed=88, regime_seq=[RegimeTag.SIDEWAYS])

    tel = runner.step(views[0])
    snap_before = copy.deepcopy(runner.get_telemetry())
    tel["step_idx"] = -999
    tel["breed_counts"]["linear_logistic"] = 999
    tel["vital_stats"]["births_total"] = -1
    tel["bots"].clear()

    snap_after = runner.get_telemetry()
    buf_payload = runner.telemetry_buffer.get_snapshot()["payload"]
    assert snap_after == snap_before
    assert buf_payload == snap_before


def test_runner_long_horizon_ring_buffer_wraparound_determinism() -> None:
    cfg = load_config(
        overrides={
            "sim": {"symbol": "ETH/USDT"},
            "data": {"symbol": "ETH/USDT", "mode": "synthetic_only"},
            "features": {"ring_buffer_capacity": 2048},
            "ecology": {
                "total_population": 12,
                "initial_per_breed": 2,
                "min_age_candles": 60,
                "min_closed_trades": 2,
            },
        }
    )
    views = _make_views(
        2150,
        seed=31415,
        regime_seq=[RegimeTag.BULL_TREND, RegimeTag.SIDEWAYS, RegimeTag.BEAR_TREND],
    )

    def _run() -> tuple[int, int, int, list[tuple[str, str, float, int]]]:
        r = ArenaRunner(config=cfg, seed=31415, device="cpu")
        step_deaths_sum = 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            for v in views:
                tel = r.step(v)
                step_deaths_sum += int(tel["step_deaths"])
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        return (
            r.feature_pipeline.total_pushed,
            step_deaths_sum,
            r.population.deaths_total,
            [
                (b.bot_id, b.genome_hash, float(b.account.equity), int(b.account.total_trades))
                for b in r.population.bots
            ],
        )

    res_a = _run()
    res_b = _run()
    assert res_a[0] == 2150
    assert res_a[1] == res_a[2]
    assert res_a == res_b
