"""SQLite run-history manager for AeroGuard-Sim."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import DATA_DIR

DEFAULT_DB_PATH: Path = DATA_DIR / "aeroguard_history.db"


class DatabaseManager:
    """Manages local SQLite persistence of simulation runs."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS simulations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    body_type TEXT NOT NULL,
                    mach REAL NOT NULL,
                    aoa REAL NOT NULL,
                    altitude_km REAL NOT NULL DEFAULT 0.0,
                    material TEXT NOT NULL,
                    max_pressure REAL NOT NULL,
                    max_thermal REAL NOT NULL,
                    max_stress REAL NOT NULL,
                    safety_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    report_path TEXT DEFAULT ''
                )
                """
            )
            # Graceful migration for pre-Phase-4 databases missing altitude_km
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(simulations)").fetchall()
            }
            if "altitude_km" not in columns:
                conn.execute(
                    "ALTER TABLE simulations ADD COLUMN altitude_km REAL NOT NULL DEFAULT 0.0"
                )
            conn.commit()

    def insert_run(
        self,
        body_type: str,
        mach: float,
        aoa: float,
        material: str,
        max_pressure: float,
        max_thermal: float,
        max_stress: float,
        safety_score: float,
        risk_level: str,
        latency_ms: float,
        altitude_km: float = 0.0,
        report_path: str = "",
        timestamp: str | None = None,
    ) -> int:
        """Insert a completed simulation record and return its row ID."""
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO simulations (
                    timestamp, body_type, mach, aoa, altitude_km, material,
                    max_pressure, max_thermal, max_stress,
                    safety_score, risk_level, latency_ms, report_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    body_type,
                    float(mach),
                    float(aoa),
                    float(altitude_km),
                    material,
                    float(max_pressure),
                    float(max_thermal),
                    float(max_stress),
                    float(safety_score),
                    risk_level,
                    float(latency_ms),
                    report_path,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_report_path(self, run_id: int, report_path: str) -> None:
        """Attach an exported report PNG path to an existing simulation record."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE simulations SET report_path = ? WHERE id = ?",
                (report_path, int(run_id)),
            )
            conn.commit()

    def get_recent_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch the most recent simulation runs ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, body_type, mach, aoa, altitude_km, material,
                       max_pressure, max_thermal, max_stress,
                       safety_score, risk_level, latency_ms, report_path
                FROM simulations
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_run(self, run_id: int) -> bool:
        """Delete a simulation run by ID. Returns True if a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM simulations WHERE id = ?",
                (int(run_id),),
            )
            conn.commit()
            return cursor.rowcount > 0
