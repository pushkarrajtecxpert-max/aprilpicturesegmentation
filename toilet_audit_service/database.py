from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SqlTarget:
    driver: Optional[str]
    server: Optional[str]
    database: Optional[str]


class ReadOnlySqlRepository:
    """SQL Server reads only. No inserts, updates, deletes, or schema changes."""

    def __init__(self, connection_string: str | None) -> None:
        self.connection_string = connection_string

    def describe_target(self) -> dict[str, Optional[str]]:
        if not self.connection_string:
            return {"configured": False, "driver": None, "server": None, "database": None}
        parts: dict[str, str] = {}
        for item in self.connection_string.split(";"):
            if "=" in item:
                key, value = item.split("=", 1)
                parts[key.strip().lower()] = value.strip()
        return {
            "configured": True,
            "driver": parts.get("driver"),
            "server": parts.get("server"),
            "database": parts.get("database") or parts.get("initial catalog"),
        }

    def parameter_is_applicable(self, parameter: str) -> Optional[bool]:
        if not self.connection_string or not parameter:
            return None
        try:
            import pyodbc
        except ImportError:
            return None
        query = """
            SELECT TOP 1 IsPredictionApplicable
            FROM dbo.TSPL_TP_Parameter_Master
            WHERE Status = ?
              AND LTRIM(RTRIM(Checklist_Name)) = LTRIM(RTRIM(?))
        """
        try:
            with pyodbc.connect(self.connection_string, timeout=10) as connection:
                cursor = connection.cursor()
                cursor.execute(query, ("Active", parameter))
                row = cursor.fetchone()
            return None if row is None else bool(row[0])
        except Exception:
            return None
