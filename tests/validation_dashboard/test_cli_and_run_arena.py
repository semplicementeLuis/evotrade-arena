"""M4B unit and subprocess tests for evotrade.cli and scripts/run_arena.py."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cli_and_run_arena_help() -> None:
    root = _repo_root()
    res_script = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_arena.py"), "--help"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res_script.returncode == 0, res_script.stderr
    assert "--mode" in res_script.stdout

    res_cli = subprocess.run(
        [sys.executable, "-m", "evotrade.cli", "--help"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res_cli.returncode == 0, res_cli.stderr
    assert (
        "run" in res_cli.stdout
        and "benchmark" in res_cli.stdout
        and "validate" in res_cli.stdout
    )


def test_run_arena_and_cli_headless_turbo_json(tmp_path: Path) -> None:
    root = _repo_root()
    res_script = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "run_arena.py"),
            "--config",
            "configs/default.yaml",
            "--mode",
            "headless_turbo",
            "--steps",
            "6",
            "--device",
            "cpu",
            "--seed",
            "7",
            "--offline",
            "--json",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert res_script.returncode == 0, res_script.stderr
    payload = json.loads(res_script.stdout)
    assert payload["mode"] == "headless_turbo"
    assert payload["steps_executed"] == 6
    assert payload["population_size"] == 144

    res_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "evotrade.cli",
            "run",
            "--config",
            "configs/default.yaml",
            "--mode",
            "headless_turbo",
            "--steps",
            "4",
            "--device",
            "cpu",
            "--offline",
            "--json",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert res_cli.returncode == 0, res_cli.stderr
    payload_cli = json.loads(res_cli.stdout)
    assert payload_cli["steps_executed"] == 4
    _ = tmp_path


def test_run_arena_live_stream_readiness_and_sigterm() -> None:
    root = _repo_root()
    port = _find_free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            str(root / "scripts" / "run_arena.py"),
            "--config",
            "configs/live_lan.yaml",
            "--mode",
            "live_stream",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ws-hz",
            "12",
            "--offline",
        ],
        cwd=str(root),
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
                ) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        assert data["status"] == "ok"
                        ready = True
                        break
            except Exception:
                time.sleep(0.2)
        assert ready, f"live_stream server failed to become ready on port {port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_run_arena_explicit_missing_config_fails_and_omitted_config_falls_back(
    tmp_path: Path,
) -> None:
    root = _repo_root()
    missing_cfg = tmp_path / "does_not_exist.yaml"

    res_missing = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "run_arena.py"),
            "--config",
            str(missing_cfg),
            "--mode",
            "headless_turbo",
            "--steps",
            "1",
            "--device",
            "cpu",
            "--offline",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res_missing.returncode != 0
    assert "not found" in res_missing.stderr.lower()

    # When --config is omitted outside repo root (no configs/default.yaml in CWD),
    # ArenaConfig() defaults are used cleanly.
    res_omitted = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "run_arena.py"),
            "--mode",
            "headless_turbo",
            "--steps",
            "2",
            "--device",
            "cpu",
            "--offline",
            "--json",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert res_omitted.returncode == 0, res_omitted.stderr
    payload = json.loads(res_omitted.stdout)
    assert payload["steps_executed"] == 2
