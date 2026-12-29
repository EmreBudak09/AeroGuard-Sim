"""SQLite run-history manager for AeroGuard-Sim."""

from __future__ import annotations

import sqlite3
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import DATA_DIR

DEFAULT_DB_PATH: Path = DATA_DIR / "aeroguard_history.db"


class DatabaseManager:
    """Manages local SQLite persistence of simulation runs."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self._memory_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self.db_path: Path | str = ":memory:"
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row
        else:
            self.db_path = Path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        if self._is_memory:
            assert self._memory_conn is not None
            return nullcontext(self._memory_conn)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def close(self) -> None:
        """Close the persistent connection if using an in-memory database."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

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
            # v2.0 Real AirfRANS CFD run-history table (coexists cleanly with v1.0)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cfd_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    case_name TEXT NOT NULL,
                    u_inf_ms REAL NOT NULL,
                    aoa_deg REAL NOT NULL,
                    max_velocity_ms REAL NOT NULL,
                    min_velocity_ms REAL NOT NULL,
                    min_pressure_pa REAL NOT NULL,
                    max_pressure_pa REAL NOT NULL,
                    inference_ms REAL NOT NULL,
                    report_path TEXT DEFAULT ''
                )
                """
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

    # ------------------------------------------------------------------
    # v2.0 Real AirfRANS CFD Run History Helpers
    # ------------------------------------------------------------------

    def insert_cfd_run(
        self,
        case_name: str,
        u_inf_ms: float,
        aoa_deg: float,
        max_velocity_ms: float,
        min_velocity_ms: float,
        min_pressure_pa: float,
        max_pressure_pa: float,
        inference_ms: float,
        report_path: str = "",
        timestamp: str | None = None,
    ) -> int:
        """Insert a v2.0 AirfRANS CFD run and return its row ID."""
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO cfd_runs (
                    timestamp, case_name, u_inf_ms, aoa_deg,
                    max_velocity_ms, min_velocity_ms,
                    min_pressure_pa, max_pressure_pa,
                    inference_ms, report_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    case_name,
                    float(u_inf_ms),
                    float(aoa_deg),
                    float(max_velocity_ms),
                    float(min_velocity_ms),
                    float(min_pressure_pa),
                    float(max_pressure_pa),
                    float(inference_ms),
                    report_path,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_cfd_report_path(self, run_id: int, report_path: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE cfd_runs SET report_path = ? WHERE id = ?",
                (report_path, int(run_id)),
            )
            conn.commit()

    def get_recent_cfd_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, case_name, u_inf_ms, aoa_deg,
                       max_velocity_ms, min_velocity_ms,
                       min_pressure_pa, max_pressure_pa,
                       inference_ms, report_path
                FROM cfd_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_cfd_run(self, run_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM cfd_runs WHERE id = ?",
                (int(run_id),),
            )
            conn.commit()
            return cursor.rowcount > 0
