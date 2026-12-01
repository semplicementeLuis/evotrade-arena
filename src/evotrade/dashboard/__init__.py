"""FastAPI LAN dashboard, WebSocket telemetry streamer, and control plane."""

from __future__ import annotations

from .app import build_app, create_app
from .controller import DashboardController, UnsupportedModeError
from .schemas import (
    HealthResponse,
    MutationControlRequest,
    PauseControlRequest,
    SpeedControlRequest,
    SyntheticControlRequest,
    ValidationRunRequest,
    ValidationStatusResponse,
)

__all__ = [
    "DashboardController",
    "HealthResponse",
    "MutationControlRequest",
    "PauseControlRequest",
    "SpeedControlRequest",
    "SyntheticControlRequest",
    "UnsupportedModeError",
    "ValidationRunRequest",
    "ValidationStatusResponse",
    "build_app",
    "create_app",
]
