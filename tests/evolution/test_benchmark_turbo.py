"""Tests for scripts/benchmark_turbo.py CLI and JSON reporting (R4-F1)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from evotrade.core.config import load_config


def test_benchmark_turbo_help_and_cpu_execution(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "benchmark_turbo.py"

    help_res = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_res.returncode == 0
    assert "--device" in help_res.stdout

    cfg = load_config(
        "configs/turbo_gpu.yaml",
        overrides={"data": {"mode": "synthetic_only", "cache_dir": str(tmp_path / "cache")}},
    )
    cfg_path = tmp_path / "turbo_bench.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    out_json = tmp_path / "bench_cpu.json"

    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config",
            str(cfg_path),
            "--steps",
            "30",
            "--warmup",
            "5",
            "--device",
            "cpu",
            "--output",
            str(out_json),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["steps_per_sec"] > 0.0
    assert report["bot_steps_per_sec"] > 0.0
    assert report["peak_rss_bytes"] < 8 * (1024**3)
    assert report["within_8gb_budget"] is True


def test_benchmark_turbo_available_accelerator(tmp_path: Path) -> None:
    dev = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "benchmark_turbo.py"
    out_json = tmp_path / "bench_accel.json"

    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config",
            "configs/turbo_gpu.yaml",
            "--steps",
            "30",
            "--warmup",
            "5",
            "--device",
            dev,
            "--output",
            str(out_json),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["steps_per_sec"] > 0.0
    assert report["peak_rss_bytes"] < 8 * (1024**3)
    assert report["peak_vram_bytes"] < 8 * (1024**3)
