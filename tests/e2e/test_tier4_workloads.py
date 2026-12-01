"""Tier 4 E2E Tests: Full End-to-End Real-World Application Workloads (W1 .. W5).

All ``evotrade.*`` and heavy numerical/web imports are strictly lazy inside test bodies.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from . import helpers


def test_w1_headless_turbo_and_vram_benchmark(tmp_path: Path, repo_root: Path) -> None:
    """W1: Headless Turbo CLI + benchmark_turbo.py throughput & <8GB memory/VRAM check."""
    device = helpers.preferred_torch_device()
    cfg_path = helpers.write_temp_config(
        tmp_path,
        "turbo_gpu.yaml",
        overrides={"data": {"cache_dir": str(tmp_path / "cache")}},
        filename="turbo_w1.yaml",
    )
    bench_json = tmp_path / "bench_w1.json"

    run_script = repo_root / "scripts" / "run_arena.py"
    res_run = helpers.run_cli_subprocess(
        [
            str(run_script),
            "--config",
            str(cfg_path),
            "--mode",
            "headless_turbo",
            "--steps",
            "150",
        ],
        timeout=90,
    )
    assert res_run.returncode == 0, f"run_arena.py headless_turbo failed:\n{res_run.stderr}"

    bench_script = repo_root / "scripts" / "benchmark_turbo.py"
    res_bench = helpers.run_cli_subprocess(
        [
            str(bench_script),
            "--config",
            str(cfg_path),
            "--steps",
            "120",
            "--warmup",
            "20",
            "--device",
            device,
            "--output",
            str(bench_json),
        ],
        timeout=90,
    )
    assert res_bench.returncode == 0, f"benchmark_turbo.py failed:\n{res_bench.stderr}"
    assert bench_json.is_file()
    report = json.loads(bench_json.read_text(encoding="utf-8"))
    assert float(report["steps_per_sec"]) > 0.0
    assert float(report["bot_steps_per_sec"]) > 0.0
    if device == "cuda" and "peak_vram_bytes" in report:
        assert float(report["peak_vram_bytes"]) < 8 * 1024**3
    if "peak_rss_bytes" in report:
        assert float(report["peak_rss_bytes"]) < 8 * 1024**3


def test_w2_live_stream_lan_server_ws_ui_controls(tmp_path: Path, repo_root: Path) -> None:
    """W2: Single-port LAN server, built frontend UI, REST endpoints, 10-15 Hz WS, and controls."""
    import urllib.request

    from fastapi.testclient import TestClient

    live_raw = helpers.load_yaml_dict("live_lan.yaml")
    live_dump = json.dumps(live_raw)
    assert "0.0.0.0" in live_dump and "8000" in live_dump

    dist_index = repo_root / "frontend" / "dist" / "index.html"
    assert dist_index.is_file(), "frontend/dist/index.html missing (run npm run build)"

    dash_mod = helpers.require_module("evotrade.dashboard.app")
    create_app = helpers.resolve_attr(dash_mod, "create_app", "build_app")
    cfg = helpers.load_arena_config("live_lan.yaml")
    app = helpers.call_with_supported_kwargs(create_app, config=cfg, offline=True)

    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "text/html" in r_root.headers.get("content-type", "")

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health.get("status") == "ok"

        for ep in ("/api/state", "/api/genealogy", "/api/cryobank", "/api/finalists"):
            resp = client.get(ep)
            assert resp.status_code == 200, f"{ep} failed with {resp.status_code}"

        with client.websocket_connect("/ws/arena") as ws:
            snap = ws.receive_json()
            assert snap.get("type") == "snapshot"
            seq_prev = int(snap["seq"])
            t0 = time.monotonic()
            frames = 0
            while time.monotonic() - t0 < 0.45 and frames < 8:
                msg = ws.receive_json()
                assert msg.get("type") in ("delta", "snapshot")
                assert int(msg["seq"]) >= seq_prev
                seq_prev = int(msg["seq"])
                frames += 1

        assert client.post("/api/control/pause", json={"paused": True}).status_code == 200
        assert client.get("/api/health").json().get("paused") is True
        assert client.post("/api/control/pause", json={"paused": False}).status_code == 200
        assert client.post("/api/control/speed", json={"speed_multiplier": 3.0}).status_code == 200
        assert (
            client.post(
                "/api/control/mutation",
                json={"small_mutation_rate": 0.12, "large_mutation_rate": 0.04},
            ).status_code
            == 200
        )
        assert (
            client.post("/api/control/synthetic", json={"volatility_scale": 1.15}).status_code
            == 200
        )

    # Also verify live_stream CLI subprocess binds ephemeral localhost port cleanly
    port = helpers.find_free_port()
    cfg_path = helpers.write_temp_config(
        tmp_path,
        "live_lan.yaml",
        overrides={"data": {"cache_dir": str(tmp_path / "cache")}},
        filename="live_w2.yaml",
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_arena.py"),
            "--config",
            str(cfg_path),
            "--mode",
            "live_stream",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = False
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/health", timeout=1.0
                ) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        assert ready, f"live_stream server failed to become ready on port {port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_w3_validation_pipeline_finalist_export_and_paper_trading(
    tmp_exports_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W3: 3-stage validation -> 3-5 finalists -> dry_run + mocked Binance/Bybit."""
    created = helpers.install_offline_ccxt_mocks(monkeypatch)
    val_mod = helpers.require_module("evotrade.validation.pipeline")
    exp_mod = helpers.require_module("evotrade.export.exporter")
    pt_mod = helpers.require_module("evotrade.export.paper_trader")
    conn_mod = helpers.require_module("evotrade.export.connectors")
    types_mod = helpers.require_module("evotrade.core.types")

    breed_enum = helpers.resolve_attr(types_mod, "BreedType")
    thresh = helpers.resolve_attr(val_mod, "ValidationThresholds")()
    validate_fn = helpers.resolve_attr(
        val_mod, "validate_candidate", "run_validation_pipeline", "evaluate_candidate"
    )
    export_fn = helpers.resolve_attr(exp_mod, "export_finalist", "export_finalist_bundle")

    fb = helpers.build_feature_buffer(capacity=256, device="cpu")
    cfg = helpers.load_arena_config("default.yaml")

    good_rets = [0.009, 0.007, -0.002, 0.008, 0.006] * 24
    bad_rets = [-0.01, 0.004, -0.012, 0.002] * 24

    candidates = [
        (breed_enum.LINEAR_LOGISTIC, good_rets, 1),
        (breed_enum.RULE_SPECIALIST, good_rets, 2),
        (breed_enum.NEURAL_NEAT, good_rets, 3),
        (breed_enum.HYBRID_ENSEMBLE, good_rets, 4),
        (breed_enum.GP_TREE, bad_rets, 5),
        (breed_enum.MIXTURE_OF_EXPERTS, bad_rets, 6),
    ]

    exported_bundles: list[Path] = []
    for breed, rets, seed in candidates:
        agent, _ = helpers.build_agent_and_evaluator(breed, seed=seed)
        v_res = helpers.call_with_supported_kwargs(
            validate_fn,
            oos_returns=rets,
            fold_returns=[rets[:30]] * 4,
            cross_asset_returns={"ETH/USDT": rets[:40], "SOL/USDT": rets[:40]},
            stress_returns={"slippage_2x": rets, "fees_2x": rets, "latency_plus_1": rets},
            n_trials=10,
            n_trials_effective=10,
            thresholds=thresh,
            seed=42,
        )
        if v_res.passed:
            report_dict = (
                v_res.model_dump()
                if hasattr(v_res, "model_dump")
                else {"passed": True, "dsr": getattr(v_res, "dsr", 0.98)}
            )
            b_dir = Path(
                helpers.call_with_supported_kwargs(
                    export_fn,
                    agent=agent,
                    config=cfg,
                    validation_report=report_dict,
                    output_dir=tmp_exports_dir,
                    export_dir=tmp_exports_dir,
                    schema_hash=fb.schema_hash,
                )
            )
            exported_bundles.append(b_dir)

    assert 3 <= len(exported_bundles) <= 5
    for b_dir in exported_bundles:
        helpers.assert_valid_finalist_bundle(b_dir, expected_schema_hash=fb.schema_hash)

    # Dry-run paper trading with no API keys
    agent0, _ = helpers.build_agent_and_evaluator(breed_enum.RULE_SPECIALIST, seed=2)
    pt_cls = helpers.resolve_attr(pt_mod, "PaperTrader", "FinalistPaperTrader")
    trader = helpers.call_with_supported_kwargs(
        pt_cls,
        agent=agent0,
        mode="dry_run",
        symbol="SOL/USDT",
        constraints=helpers.get_pair_constraints("SOL/USDT"),
        initial_capital=100.0,
    )
    pt_out = helpers.call_with_supported_kwargs(trader.run, max_steps=20, steps=20)
    assert pt_out is not None

    # Mocked Binance Testnet/Demo & Bybit Demo/Testnet connectors
    factory = helpers.resolve_attr(conn_mod, "create_connector", "build_connector", "CCXTConnector")
    for mode, ex_key in (
        ("binance_testnet", "binanceusdm"),
        ("binance_demo", "binanceusdm"),
        ("bybit_demo", "bybit"),
        ("bybit_testnet", "bybit"),
    ):
        conn = helpers.call_with_supported_kwargs(
            factory, mode=mode, symbol="ETH/USDT", api_key="k", api_secret="s"
        )
        conn.connect() if hasattr(conn, "connect") else None
        assert ex_key in created


def test_w4_multi_asset_curriculum_ecology_reproducibility() -> None:
    """W4: Two 144-bot multi-regime runs are bit-identical and preserve ecology invariants."""
    runner_mod = helpers.require_module("evotrade.ecology.runner")
    runner_cls = helpers.resolve_attr(runner_mod, "ArenaRunner", "EcologyRunner", "HeadlessRunner")
    cfg = helpers.load_arena_config("default.yaml")

    rows = helpers.make_synthetic_ohlcv(
        400,
        seed=20261129,
        regime_sequence=["bull_trend", "high_vol_crash", "sideways", "bear_trend"],
    )
    views = helpers.align_1m_series(
        helpers.candles_from_ohlcv_dicts(rows), symbol="ETH/USDT", source_mode="synthetic"
    )
    breeds = helpers.get_all_breeds()

    def _run_once() -> list[tuple[str, str, float, int]]:
        runner = helpers.call_with_supported_kwargs(
            runner_cls, config=cfg, seed=20261129, device="cpu"
        )
        for v in views:
            runner.step(v)
            cur = list(
                runner.population.bots.values()
                if isinstance(runner.population.bots, dict)
                else runner.population.bots
            )
            assert len(cur) == 144
            for br in breeds:
                assert sum(1 for b in cur if b.breed == br) >= 14
        final_bots = list(
            runner.population.bots.values()
            if isinstance(runner.population.bots, dict)
            else runner.population.bots
        )
        return sorted(
            (b.bot_id, b.genome_hash, float(b.account.equity), int(b.account.total_trades))
            for b in final_bots
        )

    snap_a = _run_once()
    snap_b = _run_once()
    assert snap_a == snap_b, "Multi-regime 144-bot ecology run was not bit-identical for fixed seed"


def test_w5_repo_config_frontend_italian_audit(repo_root: Path) -> None:
    """W5: Repo metadata, 4 YAML presets, Lightweight Charts v5, Italian README, zero sibling."""
    import tomllib

    # 1. Toolchain & fixtures
    assert (repo_root / ".python-version").read_text(encoding="utf-8").strip().startswith("3.12")
    assert (repo_root / "uv.lock").is_file()
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert "3.12" in pyproject.get("project", {}).get("requires-python", "")
    assert len(list((repo_root / "data" / "fixtures").glob("*"))) >= 1

    # 2. All 4 YAML presets validate
    for preset in ("default.yaml", "turbo_gpu.yaml", "live_lan.yaml", "synthetic_stress.yaml"):
        assert helpers.load_arena_config(preset) is not None

    # 3. Frontend v5 API & built dist
    fe_src = repo_root / "frontend" / "src"
    assert fe_src.is_dir()
    fe_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in fe_src.rglob("*")
        if p.suffix in (".ts", ".tsx")
    )
    assert "addSeries" in fe_text and "createSeriesMarkers" in fe_text
    assert "addCandlestickSeries" not in fe_text and "setMarkers" not in fe_text
    assert (repo_root / "frontend" / "dist" / "index.html").is_file()
    assert len(list((repo_root / "frontend" / "dist" / "assets").glob("*"))) >= 1

    # 4. Italian Quickstart README
    readme = (repo_root / "README.md").read_text(encoding="utf-8").lower()
    for kw in ("ubuntu", "mac mini", "8000", "uv"):
        assert kw in readme
    assert (
        sum(1 for w in ("guida", "avvio", "configurazione", "installazione", "rete") if w in readme)
        >= 3
    )

    # 5. Zero sibling Arena references
    sibling_name = helpers.forbidden_sibling_name()
    forbidden_abs = str(repo_root.parent / sibling_name)
    import_re = re.compile(rf"(?:^|\s)(?:from|import)\s+{sibling_name}\b", re.MULTILINE)
    skip_dirs = {".venv", "node_modules", ".git", "__pycache__", "dist", ".pytest_cache"}
    for path in repo_root.rglob("*"):
        if any(part in skip_dirs for part in path.parts) or not path.is_file():
            continue
        if "tests" in path.parts and "e2e" in path.parts:
            continue
        if path.suffix in (".py", ".toml", ".yaml", ".yml", ".json", ".ts", ".tsx", ".md"):
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert forbidden_abs not in content and not import_re.search(content), (
                f"Forbidden sibling reference found in {path}"
            )
