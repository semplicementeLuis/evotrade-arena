"""Shared pytest fixtures for EvoTrade Arena E2E tests (Tiers 1-4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from . import helpers


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root path."""
    return helpers.REPO_ROOT


@pytest.fixture
def default_config() -> Any:
    """Lazily load and validate ``configs/default.yaml`` via ``ArenaConfig``."""
    return helpers.load_arena_config("default.yaml")


@pytest.fixture
def sample_candles_1m_200() -> list[Any]:
    """Return a deterministic 200-bar volatile 1m ``Candle1m`` sequence."""
    return helpers.make_volatile_series(200, seed=42)


@pytest.fixture
def sample_step_views_200(sample_candles_1m_200: list[Any]) -> list[Any]:
    """Return causally aligned ``MarketStepView`` objects for 200 1m bars."""
    return helpers.align_1m_series(
        sample_candles_1m_200, symbol="BTC/USDT", source_mode="synthetic"
    )


@pytest.fixture
def tmp_exports_dir(tmp_path: Path) -> Path:
    """Return an isolated temporary directory for finalist bundle export tests."""
    out = tmp_path / "exports" / "finalists"
    out.mkdir(parents=True, exist_ok=True)
    return out
