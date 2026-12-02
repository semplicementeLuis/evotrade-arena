"""Lightweight SQLite Experiment Tracker for recording and comparing evolution runs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    name TEXT NOT NULL,
    mode TEXT NOT NULL,
    symbol TEXT NOT NULL,
    curriculum_symbols TEXT NOT NULL,
    device TEXT NOT NULL,
    seed INTEGER NOT NULL,
    steps_executed INTEGER NOT NULL,
    population_size INTEGER NOT NULL,
    mature_count INTEGER NOT NULL,
    mean_equity REAL NOT NULL,
    max_equity REAL NOT NULL,
    births_total INTEGER NOT NULL,
    deaths_total INTEGER NOT NULL,
    cryobank_archived INTEGER NOT NULL,
    validation_passed INTEGER NOT NULL,
    best_dsr REAL NOT NULL,
    tags TEXT NOT NULL,
    notes TEXT NOT NULL,
    config_json TEXT NOT NULL
)
"""


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, prefix=full))
        else:
            out[full] = v
    return out


class ExperimentTracker:
    """Thread-safe local SQLite store for EvoTrade Arena experiment snapshots & A/B comparison."""

    def __init__(self, db_path: Path | str = "data/experiments.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(_CREATE_TABLE_SQL)
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": str(row["run_id"]),
            "created_at": str(row["created_at"]),
            "name": str(row["name"]),
            "mode": str(row["mode"]),
            "symbol": str(row["symbol"]),
            "curriculum_symbols": json.loads(str(row["curriculum_symbols"])),
            "device": str(row["device"]),
            "seed": int(row["seed"]),
            "steps_executed": int(row["steps_executed"]),
            "population_size": int(row["population_size"]),
            "mature_count": int(row["mature_count"]),
            "mean_equity": float(row["mean_equity"]),
            "max_equity": float(row["max_equity"]),
            "births_total": int(row["births_total"]),
            "deaths_total": int(row["deaths_total"]),
            "cryobank_archived": int(row["cryobank_archived"]),
            "validation_passed": int(row["validation_passed"]),
            "best_dsr": float(row["best_dsr"]),
            "tags": json.loads(str(row["tags"])),
            "notes": str(row["notes"]),
            "config": json.loads(str(row["config_json"])),
        }

    def record_run(
        self,
        *,
        name: str | None = None,
        mode: str = "live_stream",
        symbol: str = "BTC/USDT",
        curriculum_symbols: Sequence[str] = (),
        device: str = "cpu",
        seed: int = 42,
        steps_executed: int = 0,
        population_size: int = 144,
        mature_count: int = 0,
        mean_equity: float = 100.0,
        max_equity: float = 100.0,
        births_total: int = 0,
        deaths_total: int = 0,
        cryobank_archived: int = 0,
        validation_passed: int = 0,
        best_dsr: float = 0.0,
        tags: Sequence[str] = (),
        notes: str = "",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert a new experiment run record and return its dictionary representation."""
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(UTC).isoformat()
        eff_name = (name or f"{symbol}_{mode}_step{steps_executed}").strip()
        curr_list = list(curriculum_symbols) if curriculum_symbols else [symbol]
        clean_tags = [str(t).strip() for t in tags if str(t).strip()]
        cfg_dict = config if isinstance(config, dict) else {}

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    run_id, created_at, name, mode, symbol, curriculum_symbols,
                    device, seed, steps_executed, population_size, mature_count,
                    mean_equity, max_equity, births_total, deaths_total,
                    cryobank_archived, validation_passed, best_dsr, tags, notes, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    created_at,
                    eff_name,
                    str(mode),
                    str(symbol),
                    json.dumps(curr_list),
                    str(device),
                    int(seed),
                    int(steps_executed),
                    int(population_size),
                    int(mature_count),
                    float(mean_equity),
                    float(max_equity),
                    int(births_total),
                    int(deaths_total),
                    int(cryobank_archived),
                    int(validation_passed),
                    float(best_dsr),
                    json.dumps(clean_tags),
                    str(notes),
                    json.dumps(cfg_dict),
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM experiments WHERE run_id = ?", (run_id,)
            ).fetchone()
            assert row is not None
            return self._row_to_dict(row)

    def list_runs(
        self,
        *,
        limit: int = 50,
        mode: str | None = None,
        symbol: str | None = None,
    ) -> list[dict[str, Any]]:
        """List stored experiment runs ordered newest-first."""
        clauses: list[str] = []
        params: list[Any] = []
        if mode:
            clauses.append("mode = ?")
            params.append(str(mode))
        if symbol:
            clauses.append("symbol = ?")
            params.append(str(symbol))

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(500, int(limit))))
        sql = f"SELECT * FROM experiments {where} ORDER BY created_at DESC LIMIT ?"

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE run_id = ?", (str(run_id),)
            ).fetchone()
            return None if row is None else self._row_to_dict(row)

    def delete_run(self, run_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM experiments WHERE run_id = ?", (str(run_id),))
            conn.commit()
            return cur.rowcount > 0

    def compare_runs(self, run_ids: Sequence[str]) -> dict[str, Any]:
        """Compare metrics and config parameter diffs across 2+ experiment runs."""
        runs: list[dict[str, Any]] = []
        for rid in run_ids:
            rec = self.get_run(rid)
            if rec is not None:
                runs.append(rec)

        flat_configs = [_flatten_dict(r.get("config", {})) for r in runs]
        all_keys: set[str] = set()
        for fc in flat_configs:
            all_keys.update(fc.keys())

        config_diffs: list[dict[str, Any]] = []
        for key in sorted(all_keys):
            vals = [fc.get(key) for fc in flat_configs]
            # Keep only keys that differ across the compared runs
            serialized = {json.dumps(v, sort_keys=True, default=str) for v in vals}
            if len(serialized) > 1:
                config_diffs.append(
                    {
                        "param": key,
                        "values": {r["run_id"]: v for r, v in zip(runs, vals, strict=True)},
                    }
                )

        return {
            "runs": runs,
            "config_diffs": config_diffs,
        }


__all__ = ["ExperimentTracker"]
