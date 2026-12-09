"""Repository factory (SQLite runtime store)."""

from __future__ import annotations

import threading
from typing import Optional

from core.settings import settings
from repositories.sqlite_store import SQLiteStore

_lock = threading.Lock()
_repo: Optional[SQLiteStore] = None


def get_repository() -> SQLiteStore:
    global _repo
    if _repo is None:
        with _lock:
            if _repo is None:
                _repo = SQLiteStore(settings.RUNTIME_DB_PATH)
    return _repo


def set_repository(repo: Optional[SQLiteStore]) -> None:
    global _repo
    with _lock:
        _repo = repo
