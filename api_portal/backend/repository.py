from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PortalRepository(ABC):
    @abstractmethod
    def add_execution(self, entry: dict[str, Any]) -> None: ...

    @abstractmethod
    def executions(self, limit: int = 100) -> list[dict[str, Any]]: ...

    @abstractmethod
    def metrics(self) -> dict[str, Any]: ...

    @abstractmethod
    def add_test_run(self, entry: dict[str, Any]) -> None: ...

    @abstractmethod
    def update_test_run(self, run_id: str, updates: dict[str, Any]) -> None: ...

    @abstractmethod
    def test_runs(self, limit: int = 50) -> list[dict[str, Any]]: ...

    @abstractmethod
    def test_run(self, run_id: str) -> dict[str, Any] | None: ...


class SQLitePortalRepository(PortalRepository):
    """SQLite implementation; schema creation only, with no seed data."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS executions (
                    id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, user_id TEXT NOT NULL,
                    method TEXT NOT NULL, endpoint TEXT NOT NULL, query_json TEXT NOT NULL,
                    headers_json TEXT NOT NULL, body_json TEXT NOT NULL,
                    http_status INTEGER, elapsed_ms REAL NOT NULL, response_bytes INTEGER NOT NULL,
                    outcome TEXT NOT NULL, error_summary TEXT,
                    response_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS executions_timestamp_idx
                    ON executions(timestamp DESC);
                CREATE TABLE IF NOT EXISTS test_runs (
                    id TEXT PRIMARY KEY, user_id TEXT NOT NULL, started_at TEXT NOT NULL,
                    finished_at TEXT, status TEXT NOT NULL, total INTEGER NOT NULL DEFAULT 0,
                    passed INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0,
                    skipped INTEGER NOT NULL DEFAULT 0, duration_seconds REAL,
                    output TEXT NOT NULL DEFAULT ''
                );
            """)
            columns = {
                row["name"] for row in db.execute("PRAGMA table_info(executions)")
            }
            if "response_json" not in columns:
                db.execute(
                    "ALTER TABLE executions ADD COLUMN response_json TEXT NOT NULL DEFAULT '{}'"
                )

    def add_execution(self, e: dict[str, Any]) -> None:
        e.setdefault("response_json", "{}")
        with self._lock, self._connect() as db:
            db.execute(
                """INSERT INTO executions VALUES
                (:id,:timestamp,:user_id,:method,:endpoint,:query_json,:headers_json,
                 :body_json,:http_status,:elapsed_ms,:response_bytes,:outcome,:error_summary,
                 :response_json)""",
                e,
            )

    @staticmethod
    def _execution(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key, target in (
            ("query_json", "query"), ("headers_json", "headers"), ("body_json", "body"),
            ("response_json", "response"),
        ):
            item[target] = json.loads(item.pop(key))
        return item

    def executions(
        self,
        limit: int = 100,
        *,
        endpoint: str = "",
        date_from: str = "",
        date_to: str = "",
        status: str = "",
    ) -> list[dict[str, Any]]:
        clauses = []
        values: list[Any] = []
        if endpoint:
            clauses.append("endpoint LIKE ?")
            values.append(f"%{endpoint}%")
        if date_from:
            clauses.append("timestamp >= ?")
            values.append(f"{date_from}T00:00:00")
        if date_to:
            clauses.append("timestamp < ?")
            values.append(f"{date_to}T00:00:00")
        if status:
            if status in {"success", "failure"}:
                clauses.append("outcome = ?")
                values.append(status)
            elif status.isdigit():
                clauses.append("http_status = ?")
                values.append(int(status))
            else:
                clauses.append("outcome = ?")
                values.append("failure")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as db:
            rows = db.execute(
                f"SELECT * FROM executions {where} ORDER BY timestamp DESC LIMIT ?",
                (*values, max(1, min(limit, 500))),
            ).fetchall()
        return [self._execution(row) for row in rows]

    def execution(self, execution_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
        return self._execution(row) if row else None

    def metrics(self) -> dict[str, Any]:
        with self._lock, self._connect() as db:
            summary = db.execute("""
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN outcome='success' THEN 1 ELSE 0 END) AS succeeded,
                       SUM(CASE WHEN outcome!='success' THEN 1 ELSE 0 END) AS failed,
                       COALESCE(AVG(CASE WHEN timestamp >= datetime('now','-30 days')
                                         THEN elapsed_ms END),0) AS average_latency_ms
                FROM executions
            """).fetchone()
            last_execution = db.execute(
                "SELECT MAX(timestamp) AS timestamp FROM executions"
            ).fetchone()["timestamp"]
            endpoints = db.execute("""
                SELECT endpoint, COUNT(*) AS calls,
                       COALESCE(AVG(elapsed_ms),0) AS average_latency_ms
                FROM executions
                WHERE timestamp >= datetime('now','-30 days')
                GROUP BY endpoint ORDER BY calls DESC LIMIT 10
            """).fetchall()
            daily = db.execute("""
                SELECT substr(timestamp,1,10) AS day, COUNT(*) AS calls,
                       SUM(CASE WHEN outcome='success' THEN 1 ELSE 0 END) AS succeeded,
                       SUM(CASE WHEN outcome!='success' THEN 1 ELSE 0 END) AS failed
                FROM executions WHERE timestamp >= datetime('now','-30 days')
                GROUP BY day ORDER BY day
            """).fetchall()
        return {
            "total": summary["total"] or 0, "succeeded": summary["succeeded"] or 0,
            "failed": summary["failed"] or 0,
            "average_latency_ms": round(summary["average_latency_ms"] or 0, 2),
            "last_execution": last_execution,
            "endpoints": [dict(row) for row in endpoints],
            "average_by_endpoint": [
                {"endpoint": row["endpoint"], "average_latency_ms": round(row["average_latency_ms"], 2)}
                for row in endpoints
            ],
            "daily": [dict(row) for row in daily],
        }

    def add_test_run(self, entry: dict[str, Any]) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                """INSERT INTO test_runs
                (id,user_id,started_at,status,total,passed,failed,skipped,output)
                VALUES (:id,:user_id,:started_at,:status,0,0,0,0,'')""",
                entry,
            )

    def update_test_run(self, run_id: str, updates: dict[str, Any]) -> None:
        allowed = {"finished_at", "status", "total", "passed", "failed", "skipped",
                   "duration_seconds", "output"}
        updates = {key: value for key, value in updates.items() if key in allowed}
        if not updates:
            return
        fields = ", ".join(f"{key}=:{key}" for key in updates)
        with self._lock, self._connect() as db:
            db.execute(f"UPDATE test_runs SET {fields} WHERE id=:id", {**updates, "id": run_id})

    def test_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT * FROM test_runs ORDER BY started_at DESC LIMIT ?",
                              (max(1, min(limit, 200)),)).fetchall()
        return [dict(row) for row in rows]

    def test_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM test_runs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None
