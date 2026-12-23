"""SQLite-backed experiment run history for `riven.experiments.run_batch`."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DB_PATH = Path.home() / ".riven" / "history.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at REAL NOT NULL,
    code TEXT NOT NULL,
    physical_error_rate REAL NOT NULL,
    trials INTEGER NOT NULL,
    logical_failures INTEGER NOT NULL,
    logical_error_rate REAL NOT NULL,
    analytic_logical_error_rate REAL,
    union_find_trials INTEGER
)
"""


def _add_union_find_column(conn: sqlite3.Connection) -> None:
    """Databases from before the column get it; their rows keep NULL there."""

    def missing() -> bool:
        return "union_find_trials" not in [row[1] for row in conn.execute("PRAGMA table_info(runs)")]

    if missing():
        try:
            conn.execute("ALTER TABLE runs ADD COLUMN union_find_trials INTEGER")
        except sqlite3.OperationalError:
            if missing():  # otherwise another process has just added it
                raise


class ExperimentHistory:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(_SCHEMA)
        _add_union_find_column(self._conn)
        self._conn.commit()

    def __enter__(self) -> ExperimentHistory:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def record_points(self, points: Sequence[Any]) -> None:
        if not points:
            return
        now = time.time()
        rows = []
        for point in points:
            d = asdict(point) if is_dataclass(point) else dict(point)
            rows.append(
                (
                    now,
                    d["code"],
                    d["physical_error_rate"],
                    d["trials"],
                    d["logical_failures"],
                    d["logical_error_rate"],
                    d.get("analytic_logical_error_rate"),
                    d.get("union_find_trials"),
                )
            )
        with self._lock:
            self._conn.executemany(
                "INSERT INTO runs (recorded_at, code, physical_error_rate, trials, "
                "logical_failures, logical_error_rate, analytic_logical_error_rate, union_find_trials) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def query(self, code: str | None = None, since: float | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql = "SELECT * FROM runs"
        clauses = []
        params: list[Any] = []
        if code is not None:
            clauses.append("code = ?")
            params.append(code)
        if since is not None:
            clauses.append("recorded_at >= ?")
            params.append(since)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY recorded_at DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            cur = self._conn.execute(sql, params)
            columns = [d[0] for d in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    def distinct_codes(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT DISTINCT code FROM runs ORDER BY code").fetchall()
            return [r[0] for r in rows]

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True


_default_instance: ExperimentHistory | None = None
_default_lock = threading.Lock()


def default_history() -> ExperimentHistory:
    global _default_instance
    with _default_lock:
        if _default_instance is None or _default_instance._closed:
            _default_instance = ExperimentHistory()
        return _default_instance
