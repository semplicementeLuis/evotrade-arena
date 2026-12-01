"""Steady-state ecological runner, population manager, metabolism, and live telemetry."""

from __future__ import annotations

from evotrade.ecology.metabolism import (
    apply_metabolic_decay,
    check_death,
    classify_death,
    compute_metabolic_decay,
    evaluate_death,
    metabolic_drain,
)
from evotrade.ecology.population import (
    BotRecord,
    GenealogyEvent,
    LivingBot,
    Population,
    PopulationManager,
    VitalEvent,
)
from evotrade.ecology.runner import (
    ArenaControlState,
    ArenaRunner,
    EcologyRunner,
    HeadlessRunner,
    TelemetryStateBuffer,
)

__all__ = [
    "ArenaControlState",
    "ArenaRunner",
    "BotRecord",
    "EcologyRunner",
    "GenealogyEvent",
    "HeadlessRunner",
    "LivingBot",
    "Population",
    "PopulationManager",
    "TelemetryStateBuffer",
    "VitalEvent",
    "apply_metabolic_decay",
    "check_death",
    "classify_death",
    "compute_metabolic_decay",
    "evaluate_death",
    "metabolic_drain",
]
