"""Lightweight SQLite repository for runtime prediction tracking & research sessions."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from repositories.schema import TABLES


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SQLiteStore:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self._lock:
            for table, columns in TABLES.items():
                cols_sql = ", ".join(f'"{c}" TEXT' if c != "id" else '"id" TEXT PRIMARY KEY' for c in columns)
                self._conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({cols_sql})')
            self._conn.commit()

    def insert(self, table: str, record: Dict[str, Any]) -> Dict[str, Any]:
        columns = TABLES[table]
        row = {c: record.get(c) for c in columns}
        row["id"] = str(row.get("id") or uuid.uuid4().hex)
        if "created_at" in columns and not row.get("created_at"):
            row["created_at"] = utc_now()

        placeholders = ", ".join("?" for _ in columns)
        col_names = ", ".join(f'"{c}"' for c in columns)
        values = [str(row[c]) if isinstance(row[c], bool) else row[c] for c in columns]

        with self._lock:
            self._conn.execute(f'INSERT INTO "{table}" ({col_names}) VALUES ({placeholders})', values)
            self._conn.commit()
        return row

    def find(self, table: str, limit: Optional[int] = None, **filters) -> List[Dict[str, Any]]:
        where_clauses = []
        params = []
        for k, v in filters.items():
            if k in TABLES[table]:
                where_clauses.append(f'"{k}" = ?')
                params.append(str(v) if isinstance(v, bool) else v)
        sql = f'SELECT * FROM "{table}"'
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        if limit:
            sql += f" ORDER BY rowid DESC LIMIT {int(limit)}"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        result = [dict(r) for r in rows]
        return list(reversed(result)) if limit else result

    def find_one(self, table: str, **filters) -> Optional[Dict[str, Any]]:
        rows = self.find(table, **filters)
        return rows[0] if rows else None

    def update(self, table: str, record_id: str, changes: Dict[str, Any]) -> bool:
        columns = TABLES[table]
        sets = []
        params = []
        for k, v in changes.items():
            if k in columns and k != "id":
                sets.append(f'"{k}" = ?')
                params.append(str(v) if isinstance(v, bool) else v)
        if not sets:
            return False
        params.append(record_id)
        with self._lock:
            cur = self._conn.execute(f'UPDATE "{table}" SET {", ".join(sets)} WHERE "id" = ?', params)
            self._conn.commit()
            return cur.rowcount > 0
