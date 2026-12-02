"""Unified CLI entrypoint for EvoTrade Arena (`python -m evotrade.cli`)."""

from __future__ import annotations

import argparse
import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_main(script_name: str) -> Callable[[list[str] | None], int]:
    script_path = _REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"_evotrade_script_{script_name}", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn: Any = module.main
    return fn  # type: ignore[no-any-return]


def _build_top_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evotrade.cli",
        description="EvoTrade Arena CLI: run, benchmark, and validate/export strategies.",
    )
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser(
        "run",
        help="Run EvoTrade Arena in headless_turbo or live_stream LAN mode.",
        add_help=False,
    )
    run_p.add_argument("-h", "--help", action="store_true", help="Show run help message.")

    bench_p = sub.add_parser(
        "benchmark",
        help="Run Headless Turbo throughput & memory/VRAM benchmark.",
        add_help=False,
    )
    bench_p.add_argument("-h", "--help", action="store_true", help="Show benchmark help message.")

    val_p = sub.add_parser(
        "validate",
        help="Run 3-stage validation and export standalone finalist bundles.",
        add_help=False,
    )
    val_p.add_argument("-h", "--help", action="store_true", help="Show validate help message.")

    dl_p = sub.add_parser(
        "download",
        help="Download multi-month real historical 1m OHLCV + 8h funding data into local cache.",
        add_help=False,
    )
    dl_p.add_argument("-h", "--help", action="store_true", help="Show download help message.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI commands (`run`, `benchmark`, `validate`) or direct `run` flags."""
    args_list = list(argv) if argv is not None else None
    if args_list is None:
        import sys

        args_list = sys.argv[1:]

    if not args_list or args_list[0] in ("-h", "--help"):
        _build_top_parser().print_help()
        return 0

    cmd = args_list[0]
    rest = args_list[1:]
    if cmd == "run":
        return _load_script_main("run_arena.py")(rest)
    if cmd == "benchmark":
        return _load_script_main("benchmark_turbo.py")(rest)
    if cmd == "validate":
        return _load_script_main("validate_and_export.py")(rest)
    if cmd == "download":
        return _load_script_main("download_history.py")(rest)
    if cmd.startswith("-"):
        return _load_script_main("run_arena.py")(args_list)

    _build_top_parser().error(f"Unknown command: {cmd!r}")
    return 2


app = main

if __name__ == "__main__":
    raise SystemExit(main())
