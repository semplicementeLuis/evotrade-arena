"""Unit and integration tests for M4A finalist export, connectors, PaperTrader & CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scripts.validate_and_export import run_validate_and_export

from evotrade.breeds.registry import create_agent
from evotrade.core.config import ArenaConfig
from evotrade.core.types import BreedType
from evotrade.export.connectors import CCXTConnector, create_connector
from evotrade.export.exporter import (
    export_finalist,
    list_exported_finalists,
    load_finalist_bundle,
    select_and_export_finalists,
)
from evotrade.export.paper_trader import PaperTrader
from evotrade.features.ring_buffer import FeaturePipeline
from evotrade.features.schema import F_MKT, F_STATE, FEATURE_SCHEMA_HASH
from evotrade.sim.constraints import resolve_pair_constraints


class _FakeExchange:
    def __init__(self, ex_id: str) -> None:
        self.id = ex_id
        self.sandbox = False
        self.demo = False
        self.orders: list[dict[str, Any]] = []
        self.markets = {
            "BTC/USDT": {"symbol": "BTC/USDT"},
            "ETH/USDT": {"symbol": "ETH/USDT"},
            "SOL/USDT": {"symbol": "SOL/USDT"},
        }

    def set_sandbox_mode(self, enabled: bool) -> None:
        if enabled and self.demo and self.id == "bybit":
            raise RuntimeError("Bybit forbids simultaneous sandbox and demo")
        self.sandbox = bool(enabled)

    def enable_demo_trading(self, enabled: bool) -> None:
        if enabled and self.sandbox and self.id == "bybit":
            raise RuntimeError("Bybit forbids simultaneous sandbox and demo")
        self.demo = bool(enabled)

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: int | None = None,
        limit: int = 100,
    ) -> list[list[float]]:
        _ = (symbol, timeframe, since)
        bars: list[list[float]] = []
        base_ts = 1_736_917_200_000
        px = 2000.0
        for i in range(max(40, limit)):
            o = px
            c = px * 1.001
            h = max(o, c) * 1.0005
            low_px = min(o, c) * 0.9995
            bars.append([base_ts + i * 60_000, o, h, low_px, c, 12.0])
            px = c
        return bars[-limit:]

    def fetch_balance(self) -> dict[str, Any]:
        return {
            "USDT": {"free": 100.0, "used": 0.0, "total": 100.0},
            "free": {"USDT": 100.0},
            "total": {"USDT": 100.0},
        }

    def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if amount <= 0.0:
            raise ValueError("amount must be > 0")
        order = {
            "id": f"fake_{len(self.orders) + 1}",
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": amount,
            "price": price,
            "params": params or {},
        }
        self.orders.append(order)
        return order


@pytest.mark.parametrize("breed", list(BreedType))
def test_export_and_reload_parity_across_all_breeds(
    breed: BreedType, tmp_path: Path
) -> None:
    cfg = ArenaConfig()
    agent = create_agent(breed, bot_id=f"fin_{breed.value}", seed=11, config=cfg.breeds)
    report = {"passed": True, "dsr": 0.97, "stage1": {"oos_sharpe": 1.4}}

    bundle_dir = export_finalist(
        agent=agent,
        config=cfg,
        validation_report=report,
        output_dir=tmp_path,
        schema_hash=FEATURE_SCHEMA_HASH,
    )
    for fname in (
        "manifest.json",
        "genome.json",
        "config.yaml",
        "validation_report.json",
        "agent_runner.py",
        "README.md",
    ):
        assert (bundle_dir / fname).is_file()

    if breed in (
        BreedType.NEURAL_NEAT,
        BreedType.MIXTURE_OF_EXPERTS,
        BreedType.HYBRID_ENSEMBLE,
    ):
        weights_file = bundle_dir / "weights.pt"
        assert weights_file.is_file()
        loaded_weights = torch.load(weights_file, map_location="cpu", weights_only=True)
        assert isinstance(loaded_weights, dict) and len(loaded_weights) > 0

    reloaded_agent, manifest, _ = load_finalist_bundle(bundle_dir)
    assert manifest["feature_schema_hash"] == FEATURE_SCHEMA_HASH
    assert reloaded_agent.bot_id == agent.bot_id

    rng = np.random.default_rng(123)
    mkt_win = rng.normal(0.0, 0.5, size=(agent.required_window, F_MKT)).astype(np.float32)
    mkt_win.setflags(write=False)
    st = np.zeros(F_STATE, dtype=np.float32)
    constraints = resolve_pair_constraints(cfg.sim.symbol, cfg.sim)
    assert agent.decide(mkt_win, st, constraints) == reloaded_agent.decide(mkt_win, st, constraints)


def test_schema_hash_mismatch_fails_fast_loader_and_runner(tmp_path: Path) -> None:
    cfg = ArenaConfig()
    agent = create_agent(
        BreedType.RULE_SPECIALIST, bot_id="fin_schema_test", seed=5, config=cfg.breeds
    )
    bundle_dir = export_finalist(
        agent=agent,
        config=cfg,
        validation_report={"passed": True, "dsr": 0.96},
        output_dir=tmp_path,
    )

    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["feature_schema_hash"] = "INVALID_HASH_0000"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Feature schema hash mismatch"):
        load_finalist_bundle(bundle_dir)

    proc = subprocess.run(
        [sys.executable, str(bundle_dir / "agent_runner.py"), "--mode", "dry_run", "--steps", "1"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode != 0
    assert "mismatch" in proc.stderr.lower()


def test_select_and_export_finalists_ranking_and_listing(tmp_path: Path) -> None:
    cfg = ArenaConfig()
    a1 = create_agent(BreedType.LINEAR_LOGISTIC, bot_id="bot_a", seed=1, config=cfg.breeds)
    a2 = create_agent(BreedType.GP_TREE, bot_id="bot_b", seed=2, config=cfg.breeds)
    a3 = create_agent(BreedType.NEURAL_NEAT, bot_id="bot_c", seed=3, config=cfg.breeds)
    a4 = create_agent(BreedType.HYBRID_ENSEMBLE, bot_id="bot_d", seed=4, config=cfg.breeds)

    candidates = [
        (a1, {"passed": False, "dsr": 0.99, "stage1": {"oos_sharpe": 2.0}}),
        (a2, {"passed": True, "dsr": 0.96, "stage1": {"oos_sharpe": 1.1}}),
        (a3, {"passed": True, "dsr": 0.99, "stage1": {"oos_sharpe": 1.5}}),
        (a4, {"passed": True, "dsr": 0.97, "stage1": {"oos_sharpe": 1.3}}),
    ]
    exported = select_and_export_finalists(
        candidates, config=cfg, output_dir=tmp_path, min_k=1, top_k=2
    )
    assert [p.name for p in exported] == ["bot_c", "bot_d"]

    listed = list_exported_finalists(tmp_path)
    assert len(listed) == 2
    assert {item["bot_id"] for item in listed} == {"bot_c", "bot_d"}


def test_connectors_all_modes_validation_and_mutual_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ccxt

    created: dict[str, _FakeExchange] = {}

    def _make_ctor(ex_id: str) -> Any:
        def _ctor(params: dict[str, Any] | None = None) -> _FakeExchange:
            _ = params
            ex = _FakeExchange(ex_id)
            created[ex_id] = ex
            return ex

        return _ctor

    monkeypatch.setattr(ccxt, "binanceusdm", _make_ctor("binanceusdm"))
    monkeypatch.setattr(ccxt, "bybit", _make_ctor("bybit"))

    with pytest.raises(ValueError, match="Unsupported paper trading mode"):
        create_connector(mode="kraken_fake", symbol="BTC/USDT")

    # dry_run works without API keys and keeps local simulated orders
    dry = create_connector(mode="dry_run", symbol="SOL/USDT")
    dry.connect()
    assert dry.fetch_balance_usdt() == pytest.approx(100.0)
    dry_ord = dry.place_order(
        symbol="SOL/USDT", side="buy", order_type="market", qty=0.5, price=150.0
    )
    assert dry_ord["id"].startswith("dry_")
    assert not created["binanceusdm"].sandbox and not created["binanceusdm"].demo

    for mode, ex_id, exp_sandbox, exp_demo in (
        ("binance_testnet", "binanceusdm", True, False),
        ("binance_demo", "binanceusdm", False, True),
        ("bybit_demo", "bybit", False, True),
        ("bybit_testnet", "bybit", True, False),
    ):
        conn = CCXTConnector(mode=mode, symbol="ETH/USDT", api_key="k", api_secret="s")
        conn.connect()
        ex = created[ex_id]
        assert ex.sandbox is exp_sandbox
        assert ex.demo is exp_demo
        assert conn.fetch_balance_usdt() == pytest.approx(100.0)
        res = conn.place_order(
            symbol="ETH/USDT", side="buy", order_type="market", qty=0.05, price=2000.0
        )
        assert res["id"].startswith("fake_")

        with pytest.raises(ValueError, match="quantity"):
            conn.place_order(symbol="ETH/USDT", side="buy", order_type="market", qty=0.0)
        with pytest.raises(ValueError, match="below step_size"):
            conn.place_order(symbol="ETH/USDT", side="buy", order_type="market", qty=0.0001)
        with pytest.raises(ValueError, match="min_notional"):
            conn.place_order(
                symbol="ETH/USDT", side="buy", order_type="limit", qty=0.001, price=2000.0
            )


def test_paper_trader_uses_feature_pipeline_and_offline_runner(tmp_path: Path) -> None:
    cfg = ArenaConfig()
    agent = create_agent(BreedType.LINEAR_LOGISTIC, bot_id="pt_bot", seed=9, config=cfg.breeds)
    pipeline = FeaturePipeline.from_config(cfg.features)

    with pytest.raises(ValueError, match="Feature schema hash mismatch"):
        PaperTrader(
            agent=agent,
            mode="dry_run",
            symbol="BTC/USDT",
            expected_schema_hash="WRONG_HASH",
        )

    trader = PaperTrader(
        agent=agent,
        mode="dry_run",
        symbol="BTC/USDT",
        config=cfg,
        expected_schema_hash=pipeline.schema_hash,
        offline=True,
    )
    summary = trader.run(steps=15)
    assert summary.schema_hash == FEATURE_SCHEMA_HASH
    assert summary.steps_executed == 15
    assert summary.final_equity > 0.0

    # Export and run agent_runner.py --offline in a real subprocess
    bundle_dir = export_finalist(
        agent=agent,
        config=cfg,
        validation_report={"passed": True, "dsr": 0.98},
        output_dir=tmp_path,
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(bundle_dir / "agent_runner.py"),
            "--mode",
            "dry_run",
            "--offline",
            "--steps",
            "8",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out_json = json.loads(proc.stdout)
    assert out_json["bot_id"] == "pt_bot"
    assert out_json["steps_executed"] == 8
    assert out_json["schema_hash"] == FEATURE_SCHEMA_HASH


def test_validate_and_export_script_offline(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "scripts/validate_and_export.py", "--help"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--output-dir" in help_proc.stdout
    assert "--offline" in help_proc.stdout

    out_dir = tmp_path / "finalists"
    summary = run_validate_and_export(
        config_path="configs/default.yaml",
        output_dir=out_dir,
        offline=True,
        steps=10,
        seed=42,
        device="cpu",
        candidate_limit=2,
        validation_bars=2400,
    )
    assert summary["schema_hash"] == FEATURE_SCHEMA_HASH
    assert summary["candidates_evaluated"] == 2
    assert len(summary["reports"]) == 2
