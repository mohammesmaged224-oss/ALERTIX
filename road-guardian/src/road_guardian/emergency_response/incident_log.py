"""Persistent incident log (SQLite) with operator feedback.

Every Danger/Crash decision is stored once. The operator can mark an event as a false alarm or as confirmed:
this is the data needed later to calibrate the thresholds and weights of the fusion layer.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Dict, List, Optional

from ..data_contracts import IncidentContext, PipelineResult, RiskLevel

FEEDBACK_VALUES = ("false_alarm", "confirmed")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    vehicle_id TEXT NOT NULL,
    road_name TEXT,
    level TEXT NOT NULL,
    risk_score REAL NOT NULL,
    crash_confirmed INTEGER NOT NULL,
    crash_suspected INTEGER NOT NULL,
    top_source TEXT,
    origin TEXT NOT NULL,
    report_en TEXT,
    feedback TEXT,
    UNIQUE (vehicle_id, event_time, level)
)
"""


class IncidentLog:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path)
        connection.row_factory = sqlite3.Row
        return connection

    def record(self, result: PipelineResult, context: IncidentContext, origin: str = "live") -> Optional[int]:
        """Stores Danger and Crash decisions. The same event (vehicle, time, level) is stored only once."""
        decision = result.decision
        if decision.level.severity_rank < RiskLevel.DANGER.severity_rank:
            return None
        top = decision.top_contribution
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO incidents (event_time, vehicle_id, road_name, level, risk_score, crash_confirmed, "
                "crash_suspected, top_source, origin, report_en) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (context.timestamp.isoformat(), context.vehicle_id, context.road_name_en or context.road_name,
                 decision.level.value, decision.risk_score, int(decision.crash_confirmed), int(decision.crash_suspected),
                 top.source_key if top else None, origin, result.report.text_en if result.report else None),
            )
            return cursor.lastrowid if cursor.rowcount else None

    def recent(self, limit: int = 100) -> List[Dict]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT * FROM incidents ORDER BY event_time DESC, id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def set_feedback(self, incident_id: int, feedback: Optional[str]) -> None:
        if feedback is not None and feedback not in FEEDBACK_VALUES:
            raise ValueError(f"feedback must be one of {FEEDBACK_VALUES} or None")
        with closing(self._connect()) as connection, connection:
            connection.execute("UPDATE incidents SET feedback = ? WHERE id = ?", (feedback, incident_id))

    def summary(self) -> Dict[str, int]:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total, "
                "SUM(CASE WHEN feedback='false_alarm' THEN 1 ELSE 0 END) AS false_alarms, "
                "SUM(CASE WHEN feedback='confirmed' THEN 1 ELSE 0 END) AS confirmed, "
                "SUM(CASE WHEN feedback IS NULL THEN 1 ELSE 0 END) AS unreviewed FROM incidents").fetchone()
        return {key: int(row[key] or 0) for key in ("total", "false_alarms", "confirmed", "unreviewed")}
