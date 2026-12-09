"""Shared pytest configuration and test fixtures for MarketLens AI."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"

for p in (str(PROJECT_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(autouse=True)
def isolated_runtime_repo():
    from repositories import set_repository
    from repositories.sqlite_store import SQLiteStore

    store = SQLiteStore(":memory:")
    set_repository(store)
    yield store
    set_repository(None)
