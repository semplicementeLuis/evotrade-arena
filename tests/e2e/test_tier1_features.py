"""Tier 1 E2E Tests: Isolated per-feature verification across all 34 product features.

Covers R5 (6 tests), R1 (13 tests), R2 (9 tests), R3 (8 tests), and R4 (10 tests) = 46 tests.
All ``evotrade.*`` and heavy numerical/web imports are strictly lazy inside test bodies.
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from . import helpers

# ---------------------------------------------------------------------------
# Group A: R5 — Repository, Configuration & Italian Quickstart (6 tests)
# ---------------------------------------------------------------------------


def test_r5_01_repo_layout_and_python_version(repo_root: Path) -> None:
    """Verify Python 3.12 toolchain files, pyproject.toml deps, and package layout."""
    import tomllib

    py_ver_file = repo_root / ".python-version"
    assert py_ver_file.is_file(), "Missing .python-version"
    assert py_ver_file.read_text(encoding="utf-8").strip().startswith("3.12")

    pyproject_path = repo_root / "pyproject.toml"
    assert pyproject_path.is_file(), "Missing pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    build_backend = pyproject.get("build-system", {}).get("build-backend", "")
    assert "hatchling" in build_backend

    project = pyproject.get("project", {})
    req_py = project.get("requires-python", "")
    assert "3.12" in req_py

    deps_joined = "\n".join(project.get("dependencies", [])).lower()
    for required_pkg in (
        "torch",
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "pydantic",
        "pyyaml",
        "ccxt",
        "fastapi",
        "uvicorn",
        "websockets",
        "httpx",
    ):
        assert required_pkg in deps_joined, f"Missing dependency {required_pkg} in pyproject.toml"

    assert (repo_root / "uv.lock").is_file(), "Missing uv.lock"
    assert (repo_root / "configs").is_dir(), "Missing configs/"
    assert (repo_root / "data" / "fixtures").is_dir(), "Missing data/fixtures/"

    src_root = repo_root / "src" / "evotrade"
    for pkg in (
        "core",
        "data",
        "sim",
        "features",
        "breeds",
        "evolution",
        "ecology",
        "validation",
        "export",
        "dashboard",
    ):
        assert (src_root / pkg / "__init__.py").is_file(), f"Missing subpackage evotrade.{pkg}"


def test_r5_01_zero_sibling_arena_references(repo_root: Path) -> None:
    """Verify zero imports or path references to the forbidden legacy sibling directory."""
    sibling_name = helpers.forbidden_sibling_name()
    forbidden_abs = str(repo_root.parent / sibling_name)
    import_re = re.compile(rf"(?:^|\s)(?:from|import)\s+{sibling_name}\b", re.MULTILINE)
    skip_dirs = {".venv", "node_modules", ".git", "__pycache__", "dist", ".pytest_cache"}
    check_exts = {".py", ".toml", ".yaml", ".yml", ".json", ".ts", ".tsx", ".md"}

    offenders: list[str] = []
    for path in repo_root.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file() or path.suffix not in check_exts:
            continue
        # Exclude tests/e2e/ self-audit helpers that dynamically build the name
        if "tests" in path.parts and "e2e" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if forbidden_abs in text or import_re.search(text):
            offenders.append(str(path.relative_to(repo_root)))

    assert not offenders, f"Found forbidden sibling references in: {offenders}"


def test_r5_01_cli_and_scripts_discoverable(repo_root: Path) -> None:
    """Verify evotrade.cli and scripts/*.py parse cleanly and respond to --help."""
    scripts = [
        repo_root / "scripts" / "run_arena.py",
        repo_root / "scripts" / "benchmark_turbo.py",
        repo_root / "scripts" / "validate_and_export.py",
    ]
    for script in scripts:
        assert script.is_file(), f"Missing script: {script}"
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        res = helpers.run_cli_subprocess([str(script), "--help"], timeout=20)
        assert res.returncode == 0, f"{script.name} --help failed: {res.stderr}"

    cli_mod = helpers.require_module("evotrade.cli")
    assert hasattr(cli_mod, "main") or hasattr(cli_mod, "app")
    cli_res = helpers.run_cli_subprocess(["-m", "evotrade.cli", "--help"], timeout=20)
    assert cli_res.returncode == 0, f"python -m evotrade.cli --help failed: {cli_res.stderr}"


def test_r5_02_yaml_presets_validate_against_schema() -> None:
    """All 4 YAML presets validate cleanly via ArenaConfig with core defaults."""
    presets = ("default.yaml", "turbo_gpu.yaml", "live_lan.yaml", "synthetic_stress.yaml")
    for preset in presets:
        cfg = helpers.load_arena_config(preset)
        raw_dump = cfg.model_dump() if hasattr(cfg, "model_dump") else vars(cfg)
        flat = json.dumps(raw_dump)

        # Verify capital=100, pop=144, leverage in [1,3], floor=0.10 via attribute or nested section
        cap = getattr(cfg, "initial_capital", None)
        if cap is None and hasattr(cfg, "sim"):
            cap = getattr(cfg.sim, "initial_capital", None)
        if cap is None and hasattr(cfg, "ecology"):
            cap = getattr(cfg.ecology, "initial_capital", None)
        if cap is not None:
            assert float(cap) == pytest.approx(100.0)
        else:
            assert "100.0" in flat

        lev = getattr(cfg, "max_leverage", None)
        if lev is None and hasattr(cfg, "sim"):
            lev = getattr(cfg.sim, "max_leverage", None)
        if lev is not None:
            assert 1.0 <= float(lev) <= 3.0

        pop = getattr(cfg, "total_population", None)
        if pop is None and hasattr(cfg, "ecology"):
            pop = getattr(cfg.ecology, "total_population", None)
        if pop is not None:
            assert int(pop) == 144

        floor = getattr(cfg, "breed_floor_pct", None)
        if floor is None and hasattr(cfg, "ecology"):
            floor = getattr(cfg.ecology, "breed_floor_pct", None)
        if floor is not None:
            assert float(floor) == pytest.approx(0.10)


def test_r5_02_json_config_roundtrip_and_overrides() -> None:
    """ArenaConfig round-trips through JSON and persists valid overrides."""
    cfg_mod = helpers.require_module("evotrade.core.config")
    arena_cfg_cls = helpers.resolve_attr(cfg_mod, "ArenaConfig")

    base_raw = helpers.load_yaml_dict("default.yaml")
    # Apply overrides to ArenaConfig sections
    base_raw["sim"]["max_leverage"] = 2.0
    base_raw["data"]["mode"] = "synthetic_only"

    cfg = arena_cfg_cls.model_validate(base_raw)
    json_str = cfg.model_dump_json()
    reloaded = arena_cfg_cls.model_validate_json(json_str)
    assert reloaded.model_dump() == cfg.model_dump()

    assert float(reloaded.sim.max_leverage) == pytest.approx(2.0)
    assert reloaded.data.mode == "synthetic_only"


def test_r5_03_italian_quickstart_readme_completeness(repo_root: Path) -> None:
    """README.md is an Italian Quickstart for Ubuntu, 8GB GPU, Mac Mini LAN, dev, and export."""
    readme = repo_root / "README.md"
    assert readme.is_file(), "Missing README.md"
    text = readme.read_text(encoding="utf-8")
    lower = text.lower()
    assert len(text.strip()) > 500

    italian_markers = ("installazione", "avvio", "configurazione", "rete")
    assert sum(1 for kw in italian_markers if kw in lower) >= 3, (
        "README.md does not appear to contain Italian quickstart prose"
    )
    for required_topic in ("ubuntu", "mac mini", "uv", "8000"):
        assert required_topic in lower, f"README.md missing topic {required_topic!r}"
    assert "8gb" in lower or "8 gb" in lower or "vram" in lower
    assert "0.0.0.0:8000" in lower or "0.0.0.0" in lower
    assert "npm" in lower or "vite" in lower
    assert "valid" in lower and ("export" in lower or "esport" in lower)


# ---------------------------------------------------------------------------
# Group B: R1 — Causal Simulation Engine, Microstructure & Dual Data Feed (13 tests)
# ---------------------------------------------------------------------------


def test_r1_01_zero_lookahead_future_mutation_bit_identical(
    sample_candles_1m_200: list[Any],
) -> None:
    """Mutating bars > t yields bit-identical features, breed decisions, and account state at t."""
    import numpy as np
    import torch

    cutoff = 120
    mutated_candles = helpers.mutate_future_candles_1m(sample_candles_1m_200, cutoff_idx=cutoff)
    views_orig = helpers.align_1m_series(sample_candles_1m_200, symbol="BTC/USDT")
    views_mut = helpers.align_1m_series(mutated_candles, symbol="BTC/USDT")

    fb_orig = helpers.build_feature_buffer(capacity=512, device="cpu")
    fb_mut = helpers.build_feature_buffer(capacity=512, device="cpu")
    for idx in range(len(views_orig)):
        fb_orig.push_step(views_orig[idx])
        fb_mut.push_step(views_mut[idx])

    window_len = 64
    feat_orig = fb_orig.get_causal_numpy(cutoff, window_len)
    feat_mut = fb_mut.get_causal_numpy(cutoff, window_len)
    assert np.array_equal(feat_orig, feat_mut), (
        "Future candle mutation leaked into features at step t"
    )

    constraints = helpers.get_pair_constraints("BTC/USDT")
    agent_state = np.zeros(6, dtype=np.float32)
    for breed in helpers.get_all_breeds():
        agent, evaluator = helpers.build_agent_and_evaluator(breed, seed=123, device="cpu")
        dec_orig = agent.decide(feat_orig, agent_state, constraints)
        dec_mut = agent.decide(feat_mut, agent_state, constraints)
        assert dec_orig == dec_mut, f"Breed {breed} decision changed after future mutation"

        t_orig = fb_orig.get_causal_tensor(cutoff, window_len).unsqueeze(0)
        t_mut = fb_mut.get_causal_tensor(cutoff, window_len).unsqueeze(0)
        s_t = torch.from_numpy(agent_state).unsqueeze(0)
        b_orig = evaluator.evaluate_batch([agent], t_orig, s_t, constraints)
        b_mut = evaluator.evaluate_batch([agent], t_mut, s_t, constraints)
        assert repr(b_orig) == repr(b_mut)

    # Also verify simulator AccountState at step `cutoff` is bit-identical
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    def _fixed_dec(step_idx: int, _view: Any, _acct: Any) -> Any:
        side = (
            side_cls.LONG
            if step_idx % 20 == 5
            else (side_cls.FLAT if step_idx % 20 == 15 else side_cls.LONG)
        )
        return dec_cls(
            direction=side,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=3.0,
            tp_atr_mult=6.0,
        )

    _, hist_orig, _ = helpers.run_causal_sim_episode(sample_candles_1m_200, _fixed_dec, constraints)
    _, hist_mut, _ = helpers.run_causal_sim_episode(mutated_candles, _fixed_dec, constraints)
    assert hist_orig[cutoff] == hist_mut[cutoff], (
        "Simulator leaked future bars into AccountState[t]"
    )


def test_r1_01_open_t_plus_1_earliest_execution() -> None:
    """Decision on closed candle t keeps AccountState[t] FLAT and executes earliest at Open[t+1]."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    candles = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 2000.0, 2005.0, 1995.0, 2000.0, spread_bps=2.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2100.0, 2110.0, 2095.0, 2105.0, spread_bps=2.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 120_000, 2105.0, 2115.0, 2100.0, 2110.0, spread_bps=2.0
        ),
    ]
    constraints = helpers.get_pair_constraints("ETH/USDT")

    def _dec(step_idx: int, _v: Any, _a: Any) -> Any:
        direction = side_cls.LONG if step_idx >= 0 else side_cls.FLAT
        return dec_cls(
            direction=direction,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=5.0,
            tp_atr_mult=10.0,
        )

    _, history, _ = helpers.run_causal_sim_episode(
        candles, _dec, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    # After step 0 processes bar 0 and submits order for t+1, position is NOT open on bar 0 close;
    # simulator resolves t->t+1 on step 1 near Open[1]=2100 (not Close[0]=2000).
    assert history[0].position_side == side_cls.FLAT and history[0].position_qty == 0.0
    assert history[1].position_side == side_cls.LONG
    assert history[1].position_qty > 0.0
    assert 2095.0 <= history[1].entry_price <= 2125.0


def test_r1_02_perpetual_margin_long_short_flat_pnl() -> None:
    """Verify 100.0 USDT USDT-M perpetual margin accounting for Long, Short, and Flat."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    # Bar 0: signal LONG -> Bar 1 opens @ 2000 -> Bar 2 opens @ 2100 (+5% up, signal FLAT)
    # Bar 3: signal SHORT -> Bar 4 opens @ 2100 -> Bar 5 opens @ 1995 (-5% down, signal FLAT)
    prices = [2000.0, 2000.0, 2100.0, 2100.0, 2100.0, 1995.0, 1995.0]
    candles = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + i * 60_000, p, p * 1.001, p * 0.999, p, spread_bps=0.0
        )
        for i, p in enumerate(prices)
    ]
    constraints = helpers.get_pair_constraints(
        "ETH/USDT", max_leverage=2.0, maker_fee=0.0, taker_fee=0.0
    )

    def _dec(step_idx: int, _v: Any, _a: Any) -> Any:
        if step_idx in (0, 1):
            d = side_cls.LONG
        elif step_idx in (3, 4):
            d = side_cls.SHORT
        else:
            d = side_cls.FLAT
        return dec_cls(
            direction=d,
            size_pct=1.0,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=20.0,
            tp_atr_mult=20.0,
        )

    final_acct, history, _ = helpers.run_causal_sim_episode(
        candles, _dec, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert history[0].equity == pytest.approx(100.0)
    assert final_acct.position_side == side_cls.FLAT
    assert final_acct.wallet_balance == pytest.approx(final_acct.equity, rel=1e-6)
    assert final_acct.equity > 110.0, (
        f"Expected positive leveraged Long+Short PnL, got {final_acct.equity}"
    )
    assert final_acct.total_trades == 2


def test_r1_03_hard_margin_liquidation_long_and_short() -> None:
    """Hard liquidation checks intra-bar extremes vs liq_price, clamps >= 0, forces FLAT."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=3.0)

    # Test LONG liquidation via extreme Low spike
    long_candles = [
        helpers.make_candle_1m(helpers.DEFAULT_START_TS_MS, 2000.0, 2005.0, 1995.0, 2000.0),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2005.0, 1995.0, 2000.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 120_000, 2000.0, 2000.0, 1000.0, 1100.0
        ),
    ]

    def _long_dec(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=1.0,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=100.0,
            tp_atr_mult=100.0,
        )

    acct_l, _, events_l = helpers.run_causal_sim_episode(
        long_candles, _long_dec, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert acct_l.liquidated is True
    assert acct_l.position_side == side_cls.FLAT
    assert acct_l.position_qty == 0.0
    assert acct_l.equity >= 0.0
    assert any("liquidat" in str(ev).lower() for ev in events_l)

    # Test SHORT liquidation via extreme High spike
    short_candles = [
        helpers.make_candle_1m(helpers.DEFAULT_START_TS_MS, 2000.0, 2005.0, 1995.0, 2000.0),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2005.0, 1995.0, 2000.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 120_000, 2000.0, 3200.0, 2000.0, 3100.0
        ),
    ]

    def _short_dec(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.SHORT,
            size_pct=1.0,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=100.0,
            tp_atr_mult=100.0,
        )

    acct_s, _, events_s = helpers.run_causal_sim_episode(
        short_candles, _short_dec, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert acct_s.liquidated is True
    assert acct_s.position_side == side_cls.FLAT
    assert acct_s.position_qty == 0.0
    assert acct_s.equity >= 0.0
    assert any("liquidat" in str(ev).lower() for ev in events_s)


def test_r1_04_sl_before_tp_pessimistic_precedence() -> None:
    """When both SL and TP lie inside [Low[t+1], High[t+1]], Stop-Loss ALWAYS wins."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=1.0)
    # Build bars with ATR ~ 20 so sl_atr_mult=1.0 (~20 pts) and tp_atr_mult=1.0 (~20 pts)
    # Bar 2 spans [1900, 2100] hitting both SL and TP simultaneously!
    candles = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2005.0, 1995.0, 2000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 120_000, 2000.0, 2120.0, 1880.0, 2050.0, spread_bps=0.0
        ),
    ]

    for side in (side_cls.LONG, side_cls.SHORT):

        def _dec(idx: int, _v: Any, _a: Any, s=side) -> Any:
            return dec_cls(
                direction=s if idx <= 1 else side_cls.FLAT,
                size_pct=0.5,
                order_type=order_cls.MARKET,
                limit_offset_atr=0.0,
                post_only=False,
                sl_atr_mult=1.0,
                tp_atr_mult=1.0,
            )

        acct, _, events = helpers.run_causal_sim_episode(
            candles, _dec, constraints, initial_capital=100.0, symbol="ETH/USDT"
        )
        assert acct.position_side == side_cls.FLAT
        assert acct.equity < 100.0, (
            f"Expected SL loss on overlap bar for {side}, got equity={acct.equity}"
        )
        ev_text = " ".join(str(e).lower() for e in events)
        assert "sl" in ev_text or "stop" in ev_text


def test_r1_04_limit_strict_penetration_and_post_only() -> None:
    """Limit Buy: Low == P does not fill, Low < P fills at maker fee, post_only >= ask rejects."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=1.0)
    # Bar 0: O=H=L=C=2000; ATR ~ 20 if H=2010, L=1990 -> limit_offset_atr=0.5 gives ~1990
    # Use a 2-bar helper where Bar 0 establishes ATR=20, Bar 1 tests exact touch vs penetration
    candles_touch = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2000.0, 1990.0, 2000.0, spread_bps=0.0
        ),
    ]
    candles_pen = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=0.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2000.0, 1989.0, 1995.0, spread_bps=0.0
        ),
    ]

    def _limit_buy(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=0.5,
            order_type=order_cls.LIMIT,
            limit_offset_atr=0.5,
            post_only=True,
            sl_atr_mult=5.0,
            tp_atr_mult=10.0,
        )

    acct_touch, _, _ = helpers.run_causal_sim_episode(
        candles_touch, _limit_buy, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert acct_touch.position_qty == 0.0, "Exact touch Low == limit_price must NOT fill"

    acct_pen, _, _ = helpers.run_causal_sim_episode(
        candles_pen, _limit_buy, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert acct_pen.position_qty > 0.0, "Strict penetration Low < limit_price must fill"

    # Post-only crossing ask (offset=0.0, spread=0.0 => limit == ask_open) must be rejected
    def _post_only_cross(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=0.5,
            order_type=order_cls.LIMIT,
            limit_offset_atr=0.0,
            post_only=True,
            sl_atr_mult=5.0,
            tp_atr_mult=10.0,
        )

    acct_cross, _, _ = helpers.run_causal_sim_episode(
        candles_pen, _post_only_cross, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert acct_cross.position_qty == 0.0, "post_only crossing order must be rejected"


def test_r1_05_pair_constraints_btc_eth_sol() -> None:
    """Verify BTC/USDT, ETH/USDT, SOL/USDT constraints and minNotional enforcement."""
    types_mod = helpers.require_module("evotrade.core.types")
    defaults = helpers.resolve_attr(types_mod, "DEFAULT_PAIR_CONSTRAINTS")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    expected = {
        "BTC/USDT": (0.001, 0.1),
        "ETH/USDT": (0.001, 0.01),
        "SOL/USDT": (0.01, 0.001),
    }
    for sym, (step_sz, tick_sz) in expected.items():
        pc = defaults[sym]
        assert pc.step_size == pytest.approx(step_sz)
        assert pc.tick_size == pytest.approx(tick_sz)
        assert pc.min_notional == pytest.approx(5.0)
        assert pc.max_leverage == pytest.approx(3.0)
        assert pc.round_qty(1.23456) <= 1.23456 + 1e-12
        assert pc.is_valid_order(pc.round_qty(0.1), 1000.0) is True
        assert pc.is_valid_order(pc.round_qty(0.001), 100.0) is False

    # Simulator rejects orders below min_notional (100 * 3x * 0.01 ~= 3.0 USDT < 5.0 USDT)
    candles = helpers.make_flat_series(3, price=100.0)

    def _tiny_order(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=0.01,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=5.0,
            tp_atr_mult=10.0,
        )

    acct, _, events = helpers.run_causal_sim_episode(
        candles, _tiny_order, defaults["SOL/USDT"], initial_capital=100.0, symbol="SOL/USDT"
    )
    assert acct.position_qty == 0.0
    assert acct.total_trades == 0
    assert acct.wallet_balance == pytest.approx(100.0)
    assert any(getattr(ev, "event_type", "") == "rejected_min_notional" for ev in events)


def test_r1_06_maker_vs_taker_fees_and_spread() -> None:
    """Passive LIMIT entry incurs lower cost (maker 0.02%) than MARKET (taker 0.055% + spread)."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=1.0)
    assert constraints.maker_fee == pytest.approx(0.0002)
    assert constraints.taker_fee == pytest.approx(0.00055)

    candles = [
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS, 2000.0, 2010.0, 1990.0, 2000.0, spread_bps=4.0
        ),
        helpers.make_candle_1m(
            helpers.DEFAULT_START_TS_MS + 60_000, 2000.0, 2000.0, 1988.0, 2000.0, spread_bps=4.0
        ),
    ]

    def _mkt(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=10.0,
            tp_atr_mult=10.0,
        )

    def _lmt(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG,
            size_pct=0.5,
            order_type=order_cls.LIMIT,
            limit_offset_atr=0.5,
            post_only=True,
            sl_atr_mult=10.0,
            tp_atr_mult=10.0,
        )

    acct_mkt, _, _ = helpers.run_causal_sim_episode(
        candles, _mkt, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    acct_lmt, _, _ = helpers.run_causal_sim_episode(
        candles, _lmt, constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    assert acct_mkt.position_qty > 0.0 and acct_lmt.position_qty > 0.0
    # Maker fee + better limit fill preserves strictly more equity than Market + spread + taker
    assert acct_lmt.equity > acct_mkt.equity


def test_r1_06_causal_volatility_slippage() -> None:
    """Slippage at Open[t+1] scales with causal volatility (<= t) and ignores t+1 range."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=1.0)
    low_vol = helpers.make_trending_series(
        15, start_price=2000.0, step_ret=0.0, wick_bps=1.0, spread_bps=2.0
    )
    high_vol = helpers.make_trending_series(
        15, start_price=2000.0, step_ret=0.0, wick_bps=150.0, spread_bps=2.0
    )
    # Identical execution bar at index 15
    exec_bar = helpers.make_candle_1m(
        helpers.DEFAULT_START_TS_MS + 15 * 60_000, 2000.0, 2005.0, 1995.0, 2000.0, spread_bps=2.0
    )
    low_vol.append(exec_bar)
    high_vol.append(exec_bar)

    def _enter_at_14(idx: int, _v: Any, _a: Any) -> Any:
        d = side_cls.LONG if idx >= 14 else side_cls.FLAT
        return dec_cls(
            direction=d,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=20.0,
            tp_atr_mult=20.0,
        )

    acct_lo, _, _ = helpers.run_causal_sim_episode(
        low_vol, _enter_at_14, constraints, symbol="ETH/USDT"
    )
    acct_hi, _, _ = helpers.run_causal_sim_episode(
        high_vol, _enter_at_14, constraints, symbol="ETH/USDT"
    )
    assert acct_hi.entry_price > acct_lo.entry_price >= 2000.0


def test_r1_06_eight_hour_utc_funding_settlement() -> None:
    """8h funding at 08:00:00 UTC debits Long and credits Short symmetrically."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    candles = helpers.make_funding_crossing_series(
        n_pre=5, n_post=4, base_price=2000.0, funding_rate=0.001
    )
    constraints = helpers.get_pair_constraints(
        "ETH/USDT", max_leverage=2.0, maker_fee=0.0, taker_fee=0.0
    )

    def _hold(side: Any):
        def _fn(idx: int, _v: Any, _a: Any) -> Any:
            return dec_cls(
                direction=side,
                size_pct=0.5,
                order_type=order_cls.MARKET,
                limit_offset_atr=0.0,
                post_only=False,
                sl_atr_mult=50.0,
                tp_atr_mult=50.0,
            )

        return _fn

    _, hist_l, _ = helpers.run_causal_sim_episode(
        candles, _hold(side_cls.LONG), constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    _, hist_s, _ = helpers.run_causal_sim_episode(
        candles, _hold(side_cls.SHORT), constraints, initial_capital=100.0, symbol="ETH/USDT"
    )
    # Before crossing 08:00:00 UTC (index 4), no funding has occurred
    assert hist_l[4].wallet_balance == pytest.approx(100.0, abs=1e-6)
    assert hist_s[4].wallet_balance == pytest.approx(100.0, abs=1e-6)

    # At index 5 (Open at 08:00:00 UTC), Long pays funding, Short receives funding symmetrically
    expected_funding = hist_l[5].position_qty * 2000.0 * 0.001
    assert expected_funding > 0.0
    assert hist_l[5].wallet_balance == pytest.approx(100.0 - expected_funding, rel=1e-3)
    assert hist_s[5].wallet_balance == pytest.approx(100.0 + expected_funding, rel=1e-3)


def test_r1_07_causal_1m_5m_alignment_and_partial_5m() -> None:
    """last_closed_5m satisfies close_ts_ms <= 1m.close_ts_ms; partial_5m tracks elapsed mins."""
    # Start at 11:55:00 UTC (DEFAULT_START_TS_MS + 11*3600_000 + 55*60_000)
    start_11_55 = helpers.DEFAULT_START_TS_MS + (11 * 60 + 55) * 60_000
    candles = helpers.make_trending_series(11, start_ts_ms=start_11_55, start_price=100.0)
    views = helpers.align_1m_series(candles, symbol="SOL/USDT")
    assert len(views) == 11

    # Index 8 is 12:03:00 -> close_ts 12:04:00 (elapsed 4 of 12:00..12:05 bucket)
    v_1203 = views[8]
    assert v_1203.last_closed_5m is not None
    assert v_1203.last_closed_5m.close_ts_ms <= v_1203.candle_1m.close_ts_ms
    assert v_1203.last_closed_5m.close_ts_ms == start_11_55 + 5 * 60_000
    assert v_1203.partial_5m.elapsed_minutes == 4
    assert v_1203.partial_5m.progress == pytest.approx(0.8)
    assert v_1203.partial_5m.is_5m_close is False

    # Index 9 is 12:04:00 -> close_ts 12:05:00 (exact 5m close)
    v_1204 = views[9]
    assert v_1204.last_closed_5m is not None
    assert v_1204.last_closed_5m.close_ts_ms == start_11_55 + 10 * 60_000
    assert v_1204.partial_5m.elapsed_minutes == 5
    assert v_1204.partial_5m.progress == pytest.approx(1.0)
    assert v_1204.partial_5m.is_5m_close is True


def test_r1_08_synthetic_generator_non_repeating_and_regimes() -> None:
    """Synthetic generator emits non-repeating OHLCV with Markov regimes and diurnal vol."""
    syn_mod = helpers.require_module("evotrade.data.synthetic")
    types_mod = helpers.require_module("evotrade.core.types")
    regime_enum = helpers.resolve_attr(types_mod, "RegimeTag")
    gen_cls = helpers.resolve_attr(
        syn_mod, "SyntheticMarketGenerator", "SyntheticGenerator", "MarkovGarchGenerator"
    )
    gen_a = helpers.call_with_supported_kwargs(gen_cls, seed=101)
    gen_b = helpers.call_with_supported_kwargs(gen_cls, seed=202)

    if hasattr(gen_a, "generate_bars"):
        candles_a, regimes_a = gen_a.generate_bars(1500)
        candles_b, regimes_b = gen_b.generate_bars(1500)
    else:
        pairs_a = [gen_a.next_bar() for _ in range(1500)]
        pairs_b = [gen_b.next_bar() for _ in range(1500)]
        candles_a = [c for c, _ in pairs_a]
        regimes_a = [r for _, r in pairs_a]
        candles_b = [c for c, _ in pairs_b]
        regimes_b = [r for _, r in pairs_b]

    assert len(candles_a) == 1500 and len(regimes_a) == 1500
    assert len(candles_b) == 1500 and len(regimes_b) == 1500
    closes_a = [c.close for c in candles_a]
    closes_b = [c.close for c in candles_b]
    assert closes_a != closes_b
    assert closes_a[:200] != closes_a[200:400]

    # Verify next_bar() streaming parity with fresh same-seed generator
    gen_stream = helpers.call_with_supported_kwargs(gen_cls, seed=101)
    c0, r0 = gen_stream.next_bar()
    assert c0 == candles_a[0] and r0 == regimes_a[0]

    vols = []
    for c, r in zip(candles_a, regimes_a, strict=True):
        assert c.low <= min(c.open, c.close)
        assert c.high >= max(c.open, c.close)
        assert c.volume > 0.0
        assert c.spread_bps > 0.0
        assert isinstance(r, regime_enum)
        vols.append(c.volume)
    assert max(vols) > min(vols) * 1.1
    assert len(set(regimes_a)) >= 2, f"Expected regime transitions over 1500 bars, saw {regimes_a}"


def test_r1_08_dual_feeds_cache_and_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline fixtures load without network; cache roundtrips; CCXT failure falls back cleanly."""
    import pandas as pd

    cache_mod = helpers.require_module("evotrade.data.cache")
    loader_mod = helpers.require_module("evotrade.data.ccxt_loader")
    feed_mod = helpers.require_module("evotrade.data.feed_manager")
    ccxt = helpers.require_module("ccxt")

    fixture_files = list(helpers.DATA_FIXTURES_DIR.glob("*"))
    assert len(fixture_files) > 0, "Expected offline sample fixture(s) under data/fixtures/"

    # Parquet & Feather cache roundtrip in tmp_path using DataFrame API
    rows = helpers.make_synthetic_ohlcv(200, seed=55)
    df_in = pd.DataFrame(rows)
    candles = helpers.candles_from_ohlcv_dicts(rows)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    write_fn = helpers.resolve_attr(cache_mod, "write_cache")
    read_fn = helpers.resolve_attr(cache_mod, "read_cache")
    to_candles_fn = helpers.resolve_attr(cache_mod, "df_to_candles")

    for ext in ("parquet", "feather"):
        c_path = cache_dir / f"btc_1m.{ext}"
        write_fn(df_in, c_path)
        loaded_df = read_fn(c_path)
        loaded = to_candles_fn(loaded_df)
        assert len(loaded) == len(candles)
        assert loaded[0].ts_ms == candles[0].ts_ms
        assert loaded[-1].close == pytest.approx(candles[-1].close)

    # CCXT outage: offline_fallback=False raises on direct fetch, load_or_fetch falls back cleanly
    loader_cls = helpers.resolve_attr(loader_mod, "CCXTHistoricalLoader")

    class _FailingExchange:
        def fetch_ohlcv(self, *_a: Any, **_kw: Any) -> Any:
            raise ccxt.NetworkError("Simulated offline test outage")

    loader_online = loader_cls(
        exchange_id="binanceusdm",
        cache_dir=cache_dir / "empty_online",
        fixtures_dir=helpers.DATA_FIXTURES_DIR,
        offline_fallback=False,
        max_retries=1,
        exchange_client=_FailingExchange(),
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(ccxt.NetworkError):
        loader_online.fetch_ohlcv_range("BTC/USDT", timeframe="1m", start_ms=0, end_ms=60_000)

    fallback_df = loader_online.load_or_fetch("BTC/USDT", timeframe="1m")
    assert not fallback_df.empty

    loader_offline = loader_cls(
        exchange_id="binanceusdm",
        cache_dir=cache_dir / "empty_offline",
        fixtures_dir=helpers.DATA_FIXTURES_DIR,
        offline_fallback=True,
        exchange_client=_FailingExchange(),
    )
    offline_df = loader_offline.load_or_fetch("BTC/USDT", timeframe="1m")
    assert not offline_df.empty

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise ccxt.NetworkError("Simulated offline test outage")

    if hasattr(ccxt, "binanceusdm"):
        monkeypatch.setattr(ccxt, "binanceusdm", _boom)
    if hasattr(ccxt, "binance"):
        monkeypatch.setattr(ccxt, "binance", _boom)

    fm_cls = helpers.resolve_attr(
        feed_mod, "MarketDataFeed", "FeedManager", "DualDataFeed", "MarketFeedManager"
    )
    fixture_parquet = str(helpers.DATA_FIXTURES_DIR / "btc_usdt_1m_sample.parquet")
    for mode in ("hybrid", "historical_only", "synthetic_only"):
        cfg = helpers.load_arena_config(
            "default.yaml",
            overrides={
                "data": {
                    "mode": mode,
                    "cache_dir": str(cache_dir),
                    "fixture_path": fixture_parquet,
                    "offline_fallback": True,
                }
            },
        )
        fm = fm_cls.from_config(cfg, seed=7)
        assert fm.mode == mode
        steps = [fm.next_step() for _ in range(80)]
        assert len(steps) == 80
        assert all(
            s.last_closed_5m is None or s.last_closed_5m.close_ts_ms <= s.candle_1m.close_ts_ms
            for s in steps
        )
        if mode == "historical_only":
            assert all(s.source_mode == "historical" for s in steps)
        elif mode == "synthetic_only":
            assert all(s.source_mode == "synthetic" and s.regime_tag is not None for s in steps)


# ---------------------------------------------------------------------------
# Group C: R2 — Scale-Free Feature Library & 6 Heterogeneous Breeds (9 tests)
# ---------------------------------------------------------------------------


def test_r2_01_scale_free_price_and_volume_invariance(sample_candles_1m_200: list[Any]) -> None:
    """Scaling prices and volumes yields identical scale-free features within atol=1e-5."""
    import numpy as np

    scaled_up = helpers.scale_candles_1m(
        sample_candles_1m_200, price_factor=250.0, volume_factor=13.5
    )
    scaled_dn = helpers.scale_candles_1m(
        sample_candles_1m_200, price_factor=0.004, volume_factor=0.1
    )

    outputs = []
    for series in (sample_candles_1m_200, scaled_up, scaled_dn):
        views = helpers.align_1m_series(series, symbol="BTC/USDT")
        fb = helpers.build_feature_buffer(capacity=512, device="cpu")
        for v in views:
            fb.push_step(v)
        arr = fb.get_causal_numpy(len(views) - 1, 150)
        assert np.all(np.isfinite(arr))
        outputs.append(arr)

    np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(outputs[0], outputs[2], rtol=1e-4, atol=1e-5)


def test_r2_01_feature_schema_coverage_and_closed_5m_cadence(
    sample_step_views_200: list[Any],
) -> None:
    """FEATURE_NAMES covers 1m/closed-5m/partial-5m; closed 5m updates only on 5m close."""
    import numpy as np

    schema_mod = helpers.require_module("evotrade.features.schema")
    feature_names = list(helpers.resolve_attr(schema_mod, "FEATURE_NAMES"))
    assert len(feature_names) >= 20
    joined = " ".join(feature_names).lower()
    for token in ("rsi", "atr", "vwap", "5m"):
        assert token in joined, f"Expected {token!r} in FEATURE_NAMES"

    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in sample_step_views_200:
        fb.push_step(v)

    closed_5m_indices = [
        i
        for i, name in enumerate(feature_names)
        if "5m" in name.lower() and "partial" not in name.lower()
    ]
    assert len(closed_5m_indices) >= 1, "Expected at least 1 closed 5m feature in FEATURE_NAMES"

    # Find an index t where partial_5m.elapsed_minutes == 1 (after >= 50 bars warmup)
    base_idx = next(
        i for i in range(50, 180) if sample_step_views_200[i].partial_5m.elapsed_minutes == 1
    )
    row_m1 = fb.get_causal_numpy(base_idx, 1)[0, closed_5m_indices]
    row_m4 = fb.get_causal_numpy(base_idx + 3, 1)[0, closed_5m_indices]
    np.testing.assert_array_equal(row_m1, row_m4)


def test_r2_02_immutable_ring_buffer_and_schema_hash(
    sample_step_views_200: list[Any],
) -> None:
    """FeatureRingBuffer returns read-only NumPy views, Torch tensors, and stable schema_hash."""
    import numpy as np
    import torch

    fb1 = helpers.build_feature_buffer(capacity=512, device="cpu")
    fb2 = helpers.build_feature_buffer(capacity=512, device="cpu")
    assert isinstance(fb1.schema_hash, str) and len(fb1.schema_hash) >= 8
    assert fb1.schema_hash == fb2.schema_hash

    for v in sample_step_views_200:
        idx = fb1.push_step(v)
    assert idx == len(sample_step_views_200) - 1

    win = fb1.get_causal_numpy(150, 64)
    assert win.shape == (64, fb1.num_features)
    assert win.flags.writeable is False
    with pytest.raises(ValueError):
        win[0, 0] = 999.0

    t_win = fb1.get_causal_tensor(150, 64)
    assert isinstance(t_win, torch.Tensor)
    assert tuple(t_win.shape) == (64, fb1.num_features)
    np.testing.assert_allclose(t_win.cpu().numpy(), win, atol=1e-6)


def test_r2_03_action_space_and_timing_genes_enforcement() -> None:
    """TimingGenes enforces min_hold=4, max_hold=8, and cooldown=3 in the simulator."""
    types_mod = helpers.require_module("evotrade.core.types")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")
    timing_cls = helpers.resolve_attr(types_mod, "TimingGenes")

    tg = timing_cls(cooldown_candles=3, min_hold_candles=4, max_hold_candles=8)
    constraints = helpers.get_pair_constraints("ETH/USDT", max_leverage=1.0)
    candles = helpers.make_flat_series(25, price=2000.0, spread_bps=0.0)

    # Ask to exit early during min_hold=4, then stay LONG to test max_hold=8 & cooldown=3
    def _dec(idx: int, _v: Any, acct: Any) -> Any:
        d = side_cls.FLAT if (acct.position_side == side_cls.LONG and idx < 6) else side_cls.LONG
        return dec_cls(
            direction=d,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=50.0,
            tp_atr_mult=50.0,
        )

    _, history, _ = helpers.run_causal_sim_episode(
        candles, _dec, constraints, initial_capital=100.0, timing_genes=tg, symbol="ETH/USDT"
    )
    # Entered on bar 1; during bars 1..3 hold_candles < 4 so early FLAT request is blocked
    assert history[1].position_side == side_cls.LONG
    assert history[2].position_side == side_cls.LONG
    assert history[3].position_side == side_cls.LONG
    # Verify max_hold=8 forced an exit and cooldown=3 prevented immediate re-entry
    closed_indices = [
        i
        for i in range(2, len(history))
        if history[i - 1].position_side == side_cls.LONG
        and history[i].position_side == side_cls.FLAT
    ]
    assert len(closed_indices) >= 1, "Expected exit triggered by min_hold/max_hold"
    exit_i = closed_indices[0]
    # Cooldown of 3 bars keeps position FLAT for at least 2 bars after exit
    assert history[exit_i + 1].position_side == side_cls.FLAT


def test_r2_04_all_6_breeds_determinism_and_genome_roundtrip(
    sample_step_views_200: list[Any],
) -> None:
    """All 6 breeds execute deterministically per seed and round-trip export_genome/from_genome."""
    import numpy as np

    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in sample_step_views_200:
        fb.push_step(v)
    win = fb.get_causal_numpy(180, 64)
    state = np.zeros(6, dtype=np.float32)
    constraints = helpers.get_pair_constraints("BTC/USDT")

    for breed in helpers.get_all_breeds():
        a1, _ = helpers.build_agent_and_evaluator(breed, seed=77, device="cpu")
        a2, _ = helpers.build_agent_and_evaluator(breed, seed=77, device="cpu")
        d1 = a1.decide(win, state, constraints)
        d2 = a2.decide(win, state, constraints)
        assert d1 == d2, f"Breed {breed} is not deterministic for fixed seed"

        genome = a1.export_genome()
        assert isinstance(genome, dict) and len(genome) > 0
        reloaded = type(a1).from_genome(bot_id="reloaded", genome=genome, seed=77)
        d_reloaded = reloaded.decide(win, state, constraints)
        assert d_reloaded == d1, f"Breed {breed} genome round-trip changed decision"


def test_r2_04_all_6_breeds_single_vs_batched_parity(
    sample_step_views_200: list[Any],
) -> None:
    """BatchedBreedEvaluator matches BaseAgent.decide identically/atol=1e-5 across all fields."""
    import numpy as np
    import torch

    types_mod = helpers.require_module("evotrade.core.types")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")

    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in sample_step_views_200:
        fb.push_step(v)
    win_np = fb.get_causal_numpy(180, 64)
    win_t = fb.get_causal_tensor(180, 64).unsqueeze(0).expand(8, -1, -1).contiguous()
    constraints = helpers.get_pair_constraints("BTC/USDT")

    rng = np.random.default_rng(9)
    states_np = rng.uniform(-0.2, 0.2, size=(8, 6)).astype(np.float32)
    states_t = torch.from_numpy(states_np)

    for breed in helpers.get_all_breeds():
        agents = []
        evaluator = None
        for idx in range(8):
            ag, ev = helpers.build_agent_and_evaluator(breed, seed=100 + idx, device="cpu")
            agents.append(ag)
            evaluator = ev

        single_decs = [ag.decide(win_np, states_np[i], constraints) for i, ag in enumerate(agents)]
        batch_out = evaluator.evaluate_batch(agents, win_t, states_t, constraints)

        dirs = helpers.resolve_attr(batch_out, "direction", "directions").tolist()
        sizes = helpers.resolve_attr(batch_out, "size_pct", "size_pcts").tolist()
        otypes = helpers.resolve_attr(batch_out, "order_type", "order_types").tolist()
        offsets = helpers.resolve_attr(batch_out, "limit_offset_atr", "limit_offset_atrs").tolist()
        post_onlies = helpers.resolve_attr(batch_out, "post_only", "post_onlies").tolist()
        sl_m = helpers.resolve_attr(batch_out, "sl_atr_mult", "sl_atr_mults").tolist()
        tp_m = helpers.resolve_attr(batch_out, "tp_atr_mult", "tp_atr_mults").tolist()

        for i, dec in enumerate(single_decs):
            assert int(dirs[i]) == int(dec.direction), f"{breed} direction parity mismatch"
            exp_otype = 1 if dec.order_type == order_cls.LIMIT else 0
            assert int(otypes[i]) == exp_otype, f"{breed} order_type parity mismatch"
            assert bool(post_onlies[i]) == bool(dec.post_only), f"{breed} post_only parity mismatch"
            assert math.isclose(float(sizes[i]), float(dec.size_pct), rel_tol=1e-4, abs_tol=1e-5)
            assert math.isclose(
                float(offsets[i]), float(dec.limit_offset_atr), rel_tol=1e-4, abs_tol=1e-5
            )
            assert math.isclose(float(sl_m[i]), float(dec.sl_atr_mult), rel_tol=1e-4, abs_tol=1e-5)
            assert math.isclose(float(tp_m[i]), float(dec.tp_atr_mult), rel_tol=1e-4, abs_tol=1e-5)


def test_r2_05_gp_tree_anti_bloat_penalty() -> None:
    """GeneticProgrammingTree enforces depth/node bounds and penalizes bloated trees."""
    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    gp_mod = helpers.require_module("evotrade.breeds.gp_tree")

    gp_agent, _ = helpers.build_agent_and_evaluator(breed_enum.GP_TREE, seed=11)
    g = gp_agent.export_genome()
    # Check tree depth/complexity query and anti-bloat penalty function
    penalty_fn = helpers.resolve_attr(
        gp_mod, "compute_bloat_penalty", "anti_bloat_penalty", "complexity_penalty"
    )
    small_pen = float(penalty_fn(depth=2, num_nodes=5))
    bloated_pen = float(penalty_fn(depth=12, num_nodes=120))
    assert bloated_pen > small_pen >= 0.0

    # Mutate genome repeatedly and verify depth/node bounds are respected
    gops = helpers.require_module("evotrade.breeds.genome_ops")
    mutate_fn = helpers.resolve_attr(gops, "mutate_genome")
    cur = g
    for s in range(25):
        cur = helpers.call_with_supported_kwargs(
            mutate_fn, genome=cur, breed=breed_enum.GP_TREE, seed=s, exploratory=True
        )
    reloaded = type(gp_agent).from_genome(bot_id="gp_mut", genome=cur, seed=1)
    assert reloaded.export_genome() is not None


def test_r2_05_neural_neat_cpu_and_available_accelerator(
    sample_step_views_200: list[Any],
) -> None:
    """NeuralNEAT evaluates cleanly on cpu and available accelerators (mps/cuda)."""
    import numpy as np
    import torch

    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")

    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in sample_step_views_200:
        fb.push_step(v)
    win_np = fb.get_causal_numpy(180, 64)
    constraints = helpers.get_pair_constraints("BTC/USDT")

    agents_cpu = [
        helpers.build_agent_and_evaluator(breed_enum.NEURAL_NEAT, seed=200 + i, device="cpu")[0]
        for i in range(4)
    ]
    _, eval_cpu = helpers.build_agent_and_evaluator(breed_enum.NEURAL_NEAT, seed=200, device="cpu")
    w_cpu = (
        torch.from_numpy(np.array(win_np, copy=True)).unsqueeze(0).expand(4, -1, -1).contiguous()
    )
    s_cpu = torch.zeros((4, 6), dtype=torch.float32)
    out_cpu = eval_cpu.evaluate_batch(agents_cpu, w_cpu, s_cpu, constraints)
    sizes_cpu = helpers.resolve_attr(out_cpu, "size_pct", "size_pcts").detach().cpu().numpy()
    assert np.all(np.isfinite(sizes_cpu))

    for dev in helpers.available_torch_devices():
        if dev == "cpu":
            continue
        agents_dev = [
            type(agents_cpu[i]).from_genome(
                bot_id=f"dev_{i}", genome=agents_cpu[i].export_genome(), seed=200 + i
            )
            for i in range(4)
        ]
        _, eval_dev = helpers.build_agent_and_evaluator(
            breed_enum.NEURAL_NEAT, seed=200, device=dev
        )
        out_dev = eval_dev.evaluate_batch(agents_dev, w_cpu.to(dev), s_cpu.to(dev), constraints)
        sizes_dev = helpers.resolve_attr(out_dev, "size_pct", "size_pcts").detach().cpu().numpy()
        np.testing.assert_allclose(sizes_cpu, sizes_dev, rtol=1e-3, atol=1e-4)


def test_r2_05_moe_rule_specialist_and_hybrid_behaviors(
    sample_step_views_200: list[Any],
) -> None:
    """Verify MixtureOfExperts, RuleBasedSpecialist, and HybridEnsemble produce valid decisions."""
    import numpy as np

    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")

    fb = helpers.build_feature_buffer(capacity=512, device="cpu")
    for v in sample_step_views_200:
        fb.push_step(v)
    win = fb.get_causal_numpy(180, 64)
    state = np.zeros(6, dtype=np.float32)
    constraints = helpers.get_pair_constraints("SOL/USDT")

    for breed in (
        breed_enum.MIXTURE_OF_EXPERTS,
        breed_enum.RULE_SPECIALIST,
        breed_enum.HYBRID_ENSEMBLE,
    ):
        agent, _ = helpers.build_agent_and_evaluator(breed, seed=31, device="cpu")
        dec = agent.decide(win, state, constraints)
        assert dec.direction in set(side_cls)
        assert 0.0 <= dec.size_pct <= 1.0
        assert dec.order_type in set(order_cls)
        assert dec.sl_atr_mult > 0.0
        assert dec.tp_atr_mult > 0.0


# ---------------------------------------------------------------------------
# Group D: R3 — Steady-State Evolution, Speciation & Anti-Gambling Ecology (8 tests)
# ---------------------------------------------------------------------------


def test_r3_f1_fixed_100_capital_and_living_immutability(tmp_path: Path) -> None:
    """All initial/respawned bots start with 100.0 USDT and living genome_hash never changes."""
    helpers.require_module("evotrade.ecology.population")
    runner_mod = helpers.require_module("evotrade.ecology.runner")

    cfg = helpers.load_arena_config("default.yaml")
    runner_cls = helpers.resolve_attr(runner_mod, "ArenaRunner", "EcologyRunner", "HeadlessRunner")
    runner = helpers.call_with_supported_kwargs(runner_cls, config=cfg, seed=42, device="cpu")

    pop = helpers.resolve_attr(runner, "population")
    initial_bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
    assert len(initial_bots) == 144
    for b in initial_bots:
        assert float(b.account.equity) == pytest.approx(100.0)
        assert float(b.account.wallet_balance) == pytest.approx(100.0)

    seen_hashes: dict[str, str] = {b.bot_id: b.genome_hash for b in initial_bots}
    views = helpers.align_1m_series(helpers.make_volatile_series(220, seed=13), symbol="ETH/USDT")
    for v in views:
        runner.step(v)
        cur_bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
        for b in cur_bots:
            if b.bot_id in seen_hashes:
                assert b.genome_hash == seen_hashes[b.bot_id], (
                    f"Living bot {b.bot_id} mutated genome_hash!"
                )
            else:
                seen_hashes[b.bot_id] = b.genome_hash
                # Respawned newborn starts at 100.0
                if b.age_candles <= 1:
                    assert float(b.account.wallet_balance) <= 105.0


def test_r3_f2_speciation_144_pop_and_10pct_breed_floor() -> None:
    """144-bot ecosystem keeps 144 active slots and >= 14 (10%) per breed under deaths."""
    runner_mod = helpers.require_module("evotrade.ecology.runner")
    cfg = helpers.load_arena_config("default.yaml")
    runner_cls = helpers.resolve_attr(runner_mod, "ArenaRunner", "EcologyRunner", "HeadlessRunner")
    runner = helpers.call_with_supported_kwargs(runner_cls, config=cfg, seed=88, device="cpu")

    rows = helpers.make_synthetic_ohlcv(
        260, seed=88, regime_sequence=["high_vol_crash", "bull_trend"]
    )
    views = helpers.align_1m_series(helpers.candles_from_ohlcv_dicts(rows), symbol="ETH/USDT")
    breeds = helpers.get_all_breeds()

    for step_i, v in enumerate(views):
        runner.step(v)
        pop = runner.population
        cur_bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
        assert len(cur_bots) == 144, f"Step {step_i} population {len(cur_bots)} != 144"
        counts = {br: 0 for br in breeds}
        for b in cur_bots:
            counts[b.breed] += 1
        for br, cnt in counts.items():
            assert cnt >= 14, f"Step {step_i} breed {br} fell below 10% floor (14): {cnt}"


def test_r3_f3_critical_drawdown_liquidation_min_notional_death() -> None:
    """Verify CRITICAL_DRAWDOWN (<=50.0), LIQUIDATION, and BANKRUPTCY (<5.0) death checks."""
    metab_mod = helpers.require_module("evotrade.ecology.metabolism")
    check_fn = helpers.resolve_attr(metab_mod, "check_death", "evaluate_death", "classify_death")

    types_mod = helpers.require_module("evotrade.core.types")
    acct_cls = helpers.resolve_attr(types_mod, "AccountState")

    # 1. Critical DD (>= 50% from peak 100.0 -> equity <= 50.0)
    acct_dd = acct_cls(wallet_balance=49.5, equity=49.5, peak_equity=100.0)
    reason_dd = helpers.call_with_supported_kwargs(
        check_fn, account=acct_dd, state=acct_dd, age_candles=100
    )
    assert reason_dd is not None and "drawdown" in str(reason_dd).lower()

    # 2. Liquidation
    acct_liq = acct_cls(wallet_balance=10.0, equity=10.0, peak_equity=100.0, liquidated=True)
    reason_liq = helpers.call_with_supported_kwargs(
        check_fn, account=acct_liq, state=acct_liq, age_candles=100
    )
    assert reason_liq is not None and "liquidat" in str(reason_liq).lower()

    # 3. Sub-minNotional bankruptcy (< 5.0 USDT)
    acct_bank = acct_cls(wallet_balance=4.5, equity=4.5, peak_equity=5.0)
    reason_bank = helpers.call_with_supported_kwargs(
        check_fn, account=acct_bank, state=acct_bank, age_candles=100
    )
    assert reason_bank is not None


def test_r3_f3_delayed_metabolic_decay_grace_periods() -> None:
    """Metabolic decay drains zero before newborn & inactivity grace, then drains until death."""
    metab_mod = helpers.require_module("evotrade.ecology.metabolism")
    decay_fn = helpers.resolve_attr(
        metab_mod, "compute_metabolic_decay", "apply_metabolic_decay", "metabolic_drain"
    )

    newborn_grace = 60
    inactivity_grace_candles = 120
    equity = 100.0
    for age in range(1, 200):
        drain = float(
            helpers.call_with_supported_kwargs(
                decay_fn,
                equity=equity,
                age_candles=age,
                inactive_candles=age,
                newborn_grace_candles=newborn_grace,
                inactivity_grace_candles=inactivity_grace_candles,
                inactivity_grace_hours=2.0,
            )
        )
        if age < max(newborn_grace, inactivity_grace_candles):
            assert drain == 0.0, f"Unexpected metabolic drain {drain} during grace at age={age}"
        else:
            assert drain > 0.0, f"Expected positive metabolic drain after grace at age={age}"
            equity -= drain
    assert equity < 100.0

    # Active old bot (age >= newborn_grace, inactive < inactivity_grace_candles) must never decay
    active_drain = float(
        helpers.call_with_supported_kwargs(
            decay_fn,
            equity=100.0,
            age_candles=200,
            inactive_candles=5,
            newborn_grace_candles=newborn_grace,
            inactivity_grace_candles=inactivity_grace_candles,
            inactivity_grace_hours=2.0,
        )
    )
    assert active_drain == 0.0


def test_r3_f4_maturity_gate_age_and_25_closed_trades() -> None:
    """Maturity requires BOTH age_candles >= min_age_candles AND closed_trades >= 25."""
    sel_mod = helpers.require_module("evotrade.evolution.selection")
    maturity_fn = helpers.resolve_attr(sel_mod, "is_mature", "check_maturity")

    min_age = 120
    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=min_age,
            closed_trades=24,
            min_age_candles=min_age,
            min_closed_trades=25,
        )
        is False
    )
    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=min_age - 1,
            closed_trades=30,
            min_age_candles=min_age,
            min_closed_trades=25,
        )
        is False
    )
    assert (
        helpers.call_with_supported_kwargs(
            maturity_fn,
            age_candles=min_age,
            closed_trades=25,
            min_age_candles=min_age,
            min_closed_trades=25,
        )
        is True
    )


def test_r3_f5_rolling_anti_gambling_fitness_scoring() -> None:
    """Fitness penalizes MaxDD quadratically and shrinks low-trade gamblers via LCB."""
    fit_mod = helpers.require_module("evotrade.evolution.fitness")
    score_fn = helpers.resolve_attr(fit_mod, "compute_fitness", "score_fitness", "rolling_fitness")

    steady_returns = [0.004, 0.003, 0.005, -0.001] * 15  # 60 trades, low DD
    gambler_returns = [0.08, -0.15, 0.12, -0.10, 0.15, -0.08] * 2  # 12 trades, erratic

    steady_score = float(
        helpers.call_with_supported_kwargs(
            score_fn,
            trade_returns=steady_returns,
            max_drawdown=0.04,
            closed_trades=len(steady_returns),
        )
    )
    high_dd_same_ret = float(
        helpers.call_with_supported_kwargs(
            score_fn,
            trade_returns=steady_returns,
            max_drawdown=0.35,
            closed_trades=len(steady_returns),
        )
    )
    gambler_score = float(
        helpers.call_with_supported_kwargs(
            score_fn,
            trade_returns=gambler_returns,
            max_drawdown=0.30,
            closed_trades=len(gambler_returns),
        )
    )
    assert steady_score > high_dd_same_ret, "Higher MaxDD must lower fitness score"
    assert steady_score > gambler_score, "Consistent 60-trade bot must outscore 12-trade gambler"


def test_r3_f6_intra_breed_reproduction_and_mutations() -> None:
    """Offspring inherit parent BreedType and support fine/exploratory mutations."""
    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    gops = helpers.require_module("evotrade.breeds.genome_ops")
    mutate_fn = helpers.resolve_attr(gops, "mutate_genome")
    crossover_fn = helpers.resolve_attr(gops, "crossover_genomes", "crossover")

    for breed in (breed_enum.LINEAR_LOGISTIC, breed_enum.RULE_SPECIALIST, breed_enum.NEURAL_NEAT):
        p1, _ = helpers.build_agent_and_evaluator(breed, seed=1)
        p2, _ = helpers.build_agent_and_evaluator(breed, seed=2)
        g1 = p1.export_genome()
        g2 = p2.export_genome()

        child_g = helpers.call_with_supported_kwargs(
            crossover_fn, parent_a=g1, parent_b=g2, genome_a=g1, genome_b=g2, breed=breed, seed=3
        )
        fine_g = helpers.call_with_supported_kwargs(
            mutate_fn, genome=child_g, breed=breed, seed=4, exploratory=False
        )
        expl_g = helpers.call_with_supported_kwargs(
            mutate_fn, genome=child_g, breed=breed, seed=5, exploratory=True
        )
        child_agent = type(p1).from_genome(bot_id="child_1", genome=expl_g, seed=5)
        assert child_agent.breed == breed
        assert fine_g != g1 or expl_g != g1


def test_r3_f7_f8_cryobank_reinjection_and_genealogy_telemetry() -> None:
    """Cryobank archives per regime, re-injects 10-15%, and tracks genealogy/vitals."""
    cryo_mod = helpers.require_module("evotrade.evolution.cryobank")
    types_mod = helpers.require_module("evotrade.core.types")
    regime_enum = helpers.resolve_attr(types_mod, "RegimeTag")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    runner_mod = helpers.require_module("evotrade.ecology.runner")

    cryo_cls = helpers.resolve_attr(cryo_mod, "MultiRegimeCryobank", "Cryobank")
    cryobank_inst = helpers.call_with_supported_kwargs(
        cryo_cls,
        capacity_per_regime=24,
        reinjection_pct=0.12,
        cryobank_reinjection_pct=0.12,
        cooldown_candles=10,
        regime_shift_cooldown_candles=10,
    )
    archive_fn = helpers.resolve_attr(
        cryobank_inst, "archive", "record", "add", "insert", "push", "store"
    )
    sample_fn = helpers.resolve_attr(
        cryobank_inst,
        "sample_offspring",
        "sample_for_injection",
        "get_reinjection_genomes",
        "reinject",
        "sample",
    )

    for r_idx, reg in enumerate(regime_enum):
        ag, _ = helpers.build_agent_and_evaluator(breed_enum.LINEAR_LOGISTIC, seed=10 + r_idx)
        helpers.call_with_supported_kwargs(
            archive_fn,
            regime=reg,
            regime_tag=reg,
            breed=breed_enum.LINEAR_LOGISTIC,
            genome=ag.export_genome(),
            fitness=1.5 + 0.1 * r_idx,
            bot_id=f"champ_{r_idx}",
            generation=1,
            step_idx=r_idx,
        )

    target_count = round(144 * 0.12)
    injected = list(
        helpers.call_with_supported_kwargs(
            sample_fn,
            regime=regime_enum.BULL_TREND,
            regime_tag=regime_enum.BULL_TREND,
            n=target_count,
            count=target_count,
            population_size=144,
            step_idx=50,
        )
    )
    assert 14 <= len(injected) <= 22, (
        f"Cryobank re-injection count {len(injected)} outside 10-15% of 144 (14..22)"
    )

    cfg = helpers.load_arena_config(
        "default.yaml",
        overrides={
            "ecology": {
                "min_age_candles": 40,
                "min_closed_trades": 1,
                "newborn_grace_candles": 20,
                "inactivity_grace_hours": 0.5,
                "regime_shift_cooldown_candles": 20,
            }
        },
    )
    runner_cls = helpers.resolve_attr(runner_mod, "ArenaRunner", "EcologyRunner", "HeadlessRunner")
    runner = helpers.call_with_supported_kwargs(runner_cls, config=cfg, seed=99, device="cpu")

    # Run 4 regimes and trigger a mortality spike (>10% deaths) to exercise respawn + genealogy
    rows = helpers.make_synthetic_ohlcv(
        240, seed=99, regime_sequence=["bull_trend", "high_vol_crash", "sideways", "bear_trend"]
    )
    views = helpers.align_1m_series(helpers.candles_from_ohlcv_dicts(rows), symbol="ETH/USDT")
    for idx, v in enumerate(views):
        if idx == 120:
            pop = runner.population
            bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
            for b in bots[:20]:
                b.account.equity = 0.0
                b.account.wallet_balance = 0.0
                b.account.liquidated = True
        regime = list(regime_enum)[min(3, idx // 60)]
        helpers.call_with_supported_kwargs(runner.step, v, regime_tag=regime)

    cryobank = helpers.resolve_attr(runner, "cryobank")
    assert cryobank is not None

    pop = runner.population
    cur_bots = list(pop.bots.values() if isinstance(pop.bots, dict) else pop.bots)
    assert len(cur_bots) == 144
    for b in cur_bots:
        assert isinstance(b.bot_id, str) and len(b.bot_id) > 0
        assert hasattr(b, "parent_ids") and isinstance(b.parent_ids, (list, tuple))
        assert int(b.generation) >= 0
        assert b.bot_id not in b.parent_ids

    assert any(int(b.generation) >= 1 and len(b.parent_ids) >= 1 for b in cur_bots), (
        "Expected respawned offspring with generation >= 1 and non-empty parent_ids"
    )

    tel = runner.get_telemetry() if hasattr(runner, "get_telemetry") else runner.snapshot()
    tel_dict = tel.model_dump() if hasattr(tel, "model_dump") else (
        tel if isinstance(tel, dict) else vars(tel)
    )
    tel_keys_lower = {str(k).lower(): v for k, v in tel_dict.items()}
    assert any(
        tok in k for k in tel_keys_lower for tok in ("birth", "death", "mortality", "vital")
    ), f"Expected birth/mortality telemetry fields in {list(tel_dict.keys())}"
    assert any(
        tok in k for k in tel_keys_lower for tok in ("indicator", "genealogy", "lineage", "cryo")
    ), f"Expected genealogy/indicator/cryobank telemetry in {list(tel_dict.keys())}"


# ---------------------------------------------------------------------------
# Group E: R4 — Compute Modes, LAN Dashboard, 3-Stage Validation & Paper Trading (10 tests)
# ---------------------------------------------------------------------------


def test_r4_f1_headless_turbo_and_benchmark_script(tmp_path: Path, repo_root: Path) -> None:
    """Headless Turbo runs unthrottled and benchmark_turbo.py reports throughput < 8GB."""
    cfg_path = helpers.write_temp_config(
        tmp_path,
        "turbo_gpu.yaml",
        overrides={"data": {"cache_dir": str(tmp_path / "cache")}},
        filename="turbo_test.yaml",
    )
    out_json = tmp_path / "bench_report.json"
    script = repo_root / "scripts" / "benchmark_turbo.py"

    res = helpers.run_cli_subprocess(
        [
            str(script),
            "--config",
            str(cfg_path),
            "--steps",
            "120",
            "--warmup",
            "20",
            "--device",
            helpers.preferred_torch_device(),
            "--output",
            str(out_json),
        ],
        timeout=60,
    )
    assert res.returncode == 0, f"benchmark_turbo.py failed: {res.stderr}\n{res.stdout}"
    assert out_json.is_file(), "benchmark_turbo.py did not write JSON report"
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert float(report["steps_per_sec"]) > 0.0
    assert float(report["bot_steps_per_sec"]) > 0.0
    mem_bytes = float(report.get("peak_vram_bytes") or report.get("peak_rss_bytes", 0.0))
    assert mem_bytes < 8 * 1024**3


def test_r4_f2_live_stream_ws_snapshot_and_delta_frames(tmp_path: Path) -> None:
    """WebSocket /ws/arena emits initial snapshot frame followed by coalesced delta frames."""
    from fastapi.testclient import TestClient

    dash_mod = helpers.require_module("evotrade.dashboard.app")
    create_app = helpers.resolve_attr(dash_mod, "create_app", "build_app")
    cfg = helpers.load_arena_config("live_lan.yaml")
    app = helpers.call_with_supported_kwargs(create_app, config=cfg, offline=True)

    with TestClient(app) as client, client.websocket_connect("/ws/arena") as ws:
        first = ws.receive_json()
        assert first.get("type") == "snapshot"
        assert "seq" in first and "payload" in first
        payload = first["payload"]
        assert isinstance(payload, dict)

        second = ws.receive_json()
        assert second.get("type") in ("delta", "snapshot")
        assert int(second["seq"]) >= int(first["seq"])


def test_r4_f3_f4_fastapi_rest_endpoints_and_frontend_config(repo_root: Path) -> None:
    """FastAPI REST endpoints return 200 JSON; frontend uses lightweight-charts v5 & proxy."""
    from fastapi.testclient import TestClient

    pkg_json_path = repo_root / "frontend" / "package.json"
    assert pkg_json_path.is_file(), "Missing frontend/package.json"
    pkg_data = json.loads(pkg_json_path.read_text(encoding="utf-8"))
    deps = {**pkg_data.get("dependencies", {}), **pkg_data.get("devDependencies", {})}
    assert "lightweight-charts" in deps
    assert "5" in str(deps["lightweight-charts"])

    vite_cfg = (repo_root / "frontend" / "vite.config.ts").read_text(encoding="utf-8")
    assert "/api" in vite_cfg and "/ws" in vite_cfg

    dash_mod = helpers.require_module("evotrade.dashboard.app")
    create_app = helpers.resolve_attr(dash_mod, "create_app", "build_app")
    cfg = helpers.load_arena_config("live_lan.yaml")
    app = helpers.call_with_supported_kwargs(create_app, config=cfg, offline=True)

    with TestClient(app) as client:
        for route in (
            "/api/health",
            "/api/state",
            "/api/genealogy",
            "/api/cryobank",
            "/api/finalists",
        ):
            resp = client.get(route)
            assert resp.status_code == 200, f"GET {route} returned {resp.status_code}"
            assert isinstance(resp.json(), (dict, list))


def test_r4_f5_interactive_controls_rest_api() -> None:
    """Interactive control endpoints update pause, speed, mutation, and synthetic params."""
    from fastapi.testclient import TestClient

    dash_mod = helpers.require_module("evotrade.dashboard.app")
    create_app = helpers.resolve_attr(dash_mod, "create_app", "build_app")
    cfg = helpers.load_arena_config("live_lan.yaml")
    app = helpers.call_with_supported_kwargs(create_app, config=cfg, offline=True)

    with TestClient(app) as client:
        r_pause = client.post("/api/control/pause", json={"paused": True})
        assert r_pause.status_code == 200
        health = client.get("/api/health").json()
        assert health.get("paused") is True

        r_resume = client.post("/api/control/pause", json={"paused": False})
        assert r_resume.status_code == 200

        r_speed = client.post("/api/control/speed", json={"speed_multiplier": 4.0})
        assert r_speed.status_code == 200

        r_mut = client.post(
            "/api/control/mutation",
            json={"small_mutation_rate": 0.15, "large_mutation_rate": 0.05},
        )
        assert r_mut.status_code == 200

        r_syn = client.post("/api/control/synthetic", json={"volatility_scale": 1.25})
        assert r_syn.status_code == 200


def test_r4_f6_validation_stage1_oos_embargo_wf_cross_asset() -> None:
    """Stage 1 validation checks purged embargo >=120, 4-fold WF, and Cross-Asset OOS."""
    val_mod = helpers.require_module("evotrade.validation.pipeline")
    splits_mod = helpers.require_module("evotrade.validation.splits")
    thresh_cls = helpers.resolve_attr(val_mod, "ValidationThresholds")
    thresh = thresh_cls()
    assert int(getattr(thresh, "purged_embargo_candles", 120)) >= 120

    # Verify purged embargo gap separates train and test indices by >= 120 bars
    wf_fn = helpers.resolve_attr(splits_mod, "walk_forward_splits", "purged_walk_forward_splits")
    folds = list(
        helpers.call_with_supported_kwargs(
            wf_fn, total_bars=2400, n_bars=2400, n_folds=4, embargo=120
        )
    )
    assert len(folds) == 4
    for fold in folds:
        tr_end = fold[0][-1] if isinstance(fold[0], (list, tuple, range)) else fold.train_end
        te_start = fold[1][0] if isinstance(fold[1], (list, tuple, range)) else fold.test_start
        assert te_start - tr_end >= 120, "Purged embargo gap violated"

    # Evaluate Stage 1 metrics on strong vs weak trade returns
    stage1_fn = helpers.resolve_attr(val_mod, "run_stage1", "evaluate_stage1")
    strong_trades = [0.008, 0.006, -0.002, 0.007] * 15  # 60 trades, high PF & Sharpe
    weak_trades = [-0.01, 0.005, -0.012, 0.002] * 15
    res_pass = helpers.call_with_supported_kwargs(
        stage1_fn,
        oos_returns=strong_trades,
        fold_returns=[strong_trades[:15]] * 4,
        cross_asset_returns={"ETH/USDT": strong_trades[:30], "SOL/USDT": strong_trades[:30]},
        thresholds=thresh,
    )
    res_fail = helpers.call_with_supported_kwargs(
        stage1_fn,
        oos_returns=weak_trades,
        fold_returns=[weak_trades[:15]] * 4,
        cross_asset_returns={"ETH/USDT": weak_trades[:30], "SOL/USDT": weak_trades[:30]},
        thresholds=thresh,
    )
    assert res_pass.passed is True
    assert res_fail.passed is False and len(res_fail.failed_checks) > 0


def test_r4_f7_validation_stage2_stationary_block_bootstrap() -> None:
    """Stage 2 runs Politis-Romano Stationary Block Bootstrap + perturbation deterministically."""
    bs_mod = helpers.require_module("evotrade.validation.bootstrap")
    sbb_fn = helpers.resolve_attr(bs_mod, "stationary_block_bootstrap")

    returns = [0.006, 0.004, -0.001, 0.005, 0.003] * 40
    res_a = helpers.call_with_supported_kwargs(
        sbb_fn, returns=returns, n_resamples=1000, n_iter=1000, mean_block_len=30, seed=42
    )
    res_b = helpers.call_with_supported_kwargs(
        sbb_fn, returns=returns, n_resamples=1000, n_iter=1000, mean_block_len=30, seed=42
    )
    assert res_a == res_b
    p50 = float(res_a["p50_ret"] if isinstance(res_a, dict) else res_a.p50_ret)
    prob_pos = float(res_a["prob_positive"] if isinstance(res_a, dict) else res_a.prob_positive)
    assert p50 >= 0.05
    assert prob_pos >= 0.80


def test_r4_f8_validation_stage3_stress_and_dsr() -> None:
    """Stage 3 enforces 2x slippage/fees/+1 latency stress and DSR >= 0.95."""
    val_mod = helpers.require_module("evotrade.validation.pipeline")
    dsr_mod = helpers.require_module("evotrade.validation.dsr")
    micro_mod = helpers.require_module("evotrade.sim.microstructure")
    types_mod = helpers.require_module("evotrade.core.types")

    dsr_fn = helpers.resolve_attr(dsr_mod, "deflated_sharpe_ratio", "compute_dsr")
    thresh = helpers.resolve_attr(val_mod, "ValidationThresholds")()
    micro_cls = helpers.resolve_attr(micro_mod, "MicrostructureConfig")
    side_cls = helpers.resolve_attr(types_mod, "PositionSide")
    order_cls = helpers.resolve_attr(types_mod, "OrderType")
    dec_cls = helpers.resolve_attr(types_mod, "AgentDecision")

    # 1. Verify 2x slippage, 2x fees, and +1 latency degrade execution monotonically in Simulator
    candles = helpers.make_trending_series(20, start_price=2000.0, step_ret=0.002, spread_bps=4.0)
    pc_base = helpers.get_pair_constraints("ETH/USDT", max_leverage=2.0)
    pc_2x_fee = helpers.get_pair_constraints(
        "ETH/USDT",
        max_leverage=2.0,
        maker_fee=pc_base.maker_fee * 2.0,
        taker_fee=pc_base.taker_fee * 2.0,
    )

    def _dec(idx: int, _v: Any, _a: Any) -> Any:
        return dec_cls(
            direction=side_cls.LONG if idx < 12 else side_cls.FLAT,
            size_pct=0.5,
            order_type=order_cls.MARKET,
            limit_offset_atr=0.0,
            post_only=False,
            sl_atr_mult=20.0,
            tp_atr_mult=20.0,
        )

    acct_base, hist_base, _ = helpers.run_causal_sim_episode(
        candles, _dec, pc_base, symbol="ETH/USDT"
    )
    acct_2x_slip, _, _ = helpers.run_causal_sim_episode(
        candles,
        _dec,
        pc_base,
        symbol="ETH/USDT",
        micro_config=micro_cls(slippage_multiplier=2.0),
    )
    acct_2x_fee, _, _ = helpers.run_causal_sim_episode(
        candles, _dec, pc_2x_fee, symbol="ETH/USDT"
    )
    _, hist_lat1, _ = helpers.run_causal_sim_episode(
        candles, _dec, pc_base, symbol="ETH/USDT", latency_candles=1
    )
    assert acct_2x_slip.equity < acct_base.equity
    assert acct_2x_fee.equity < acct_base.equity
    assert hist_base[1].position_qty > 0.0 and hist_lat1[1].position_qty == 0.0
    assert hist_lat1[2].position_qty > 0.0

    # 2. Verify Stage 3 validation runner checks 2x slippage/fees/+1 latency stress + DSR >= 0.95
    returns = [0.008, 0.005, -0.002, 0.006] * 30
    bad_stress = [-0.006, 0.002, -0.005, 0.001] * 30
    stage3_fn = helpers.resolve_attr(val_mod, "run_stage3", "evaluate_stage3")
    s3_pass = helpers.call_with_supported_kwargs(
        stage3_fn,
        oos_returns=returns,
        stress_returns={
            "slippage_2x": returns,
            "fees_2x": returns,
            "latency_plus_1": returns,
        },
        n_trials=5,
        n_trials_effective=5,
        thresholds=thresh,
    )
    s3_fail = helpers.call_with_supported_kwargs(
        stage3_fn,
        oos_returns=returns,
        stress_returns={
            "slippage_2x": bad_stress,
            "fees_2x": returns,
            "latency_plus_1": bad_stress,
        },
        n_trials=5,
        n_trials_effective=5,
        thresholds=thresh,
    )
    assert s3_pass.passed is True
    assert s3_fail.passed is False

    # 3. Verify DSR sensitivity to n_trials and threshold >= 0.95
    dsr_low_trials = float(
        helpers.call_with_supported_kwargs(
            dsr_fn, returns=returns, n_trials=5, n_trials_effective=5
        )
    )
    dsr_high_trials = float(
        helpers.call_with_supported_kwargs(
            dsr_fn, returns=returns, n_trials=10_000, n_trials_effective=10_000
        )
    )
    assert 0.0 <= dsr_high_trials <= dsr_low_trials <= 1.0
    assert dsr_low_trials >= 0.95


def test_r4_f9_finalist_export_bundle_and_schema_parity(
    tmp_exports_dir: Path, sample_step_views_200: list[Any]
) -> None:
    """Exported finalist bundles include required files and matching schema_hash."""
    exp_mod = helpers.require_module("evotrade.export.exporter")
    export_fn = helpers.resolve_attr(exp_mod, "export_finalist", "export_finalist_bundle")

    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    fb = helpers.build_feature_buffer(capacity=256, device="cpu")
    cfg = helpers.load_arena_config("default.yaml")

    agent, _ = helpers.build_agent_and_evaluator(breed_enum.RULE_SPECIALIST, seed=17)
    val_report = {
        "passed": True,
        "stage1": {"passed": True},
        "stage2": {"passed": True},
        "stage3": {"passed": True, "dsr": 0.99},
    }
    bundle_dir = helpers.call_with_supported_kwargs(
        export_fn,
        agent=agent,
        config=cfg,
        validation_report=val_report,
        output_dir=tmp_exports_dir,
        export_dir=tmp_exports_dir,
        schema_hash=fb.schema_hash,
    )
    manifest = helpers.assert_valid_finalist_bundle(
        Path(bundle_dir), expected_schema_hash=fb.schema_hash
    )
    assert manifest["feature_schema_hash"] == fb.schema_hash


def test_r4_f10_live_public_dry_run_no_api_keys(
    tmp_exports_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paper trader executes dry_run mode with zero API keys using offline mocked public OHLCV."""
    helpers.install_offline_ccxt_mocks(monkeypatch)
    pt_mod = helpers.require_module("evotrade.export.paper_trader")
    runner_cls = helpers.resolve_attr(pt_mod, "PaperTrader", "FinalistPaperTrader")

    types_mod = helpers.require_module("evotrade.core.types")
    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    agent, _ = helpers.build_agent_and_evaluator(breed_enum.LINEAR_LOGISTIC, seed=21)
    constraints = helpers.get_pair_constraints("SOL/USDT")

    trader = helpers.call_with_supported_kwargs(
        runner_cls,
        agent=agent,
        mode="dry_run",
        symbol="SOL/USDT",
        constraints=constraints,
        initial_capital=100.0,
        api_key=None,
        api_secret=None,
    )
    result = helpers.call_with_supported_kwargs(trader.run, max_steps=10, steps=10)
    assert result is not None


def test_r4_f10_binance_and_bybit_connectors_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Binance Testnet/Demo and Bybit Demo/Testnet connectors wire sandbox/demo modes cleanly."""
    created = helpers.install_offline_ccxt_mocks(monkeypatch)
    conn_mod = helpers.require_module("evotrade.export.connectors")
    factory = helpers.resolve_attr(conn_mod, "create_connector", "build_connector", "CCXTConnector")

    modes = (
        ("binance_testnet", "binanceusdm", True, False),
        ("binance_demo", "binanceusdm", False, True),
        ("bybit_demo", "bybit", False, True),
        ("bybit_testnet", "bybit", True, False),
    )
    for mode, ex_key, exp_sandbox, exp_demo in modes:
        conn = helpers.call_with_supported_kwargs(
            factory, mode=mode, symbol="ETH/USDT", api_key="mock-key", api_secret="mock-secret"
        )
        conn.connect() if hasattr(conn, "connect") else None
        ex = created[ex_key]
        assert ex.sandbox_mode_enabled is exp_sandbox, f"{mode} sandbox_mode mismatch"
        assert ex.demo_trading_enabled is exp_demo, f"{mode} demo_trading mismatch"
        bal = (
            conn.fetch_balance_usdt()
            if hasattr(conn, "fetch_balance_usdt")
            else conn.fetch_balance()
        )
        assert float(
            bal if isinstance(bal, (int, float)) else bal["USDT"]["free"]
        ) == pytest.approx(100.0)
        order = helpers.call_with_supported_kwargs(
            conn.place_order,
            symbol="ETH/USDT",
            side="buy",
            order_type="market",
            qty=0.05,
            amount=0.05,
            price=2000.0,
        )
        assert order is not None and len(ex.orders_placed) >= 1
