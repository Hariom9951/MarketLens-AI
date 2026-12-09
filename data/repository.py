"""
SQLite-backed financial market data repository with LRU in-memory caching.

Provides fast, thread-safe read access to bundled historical OHLCV datasets,
instrument catalog metadata, and ingestion freshness tracking without requiring
external databases or live API connectivity.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from data.pipeline import DataQualityReport, utc_now_iso, validate_and_clean_ohlcv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "marketlens.db"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data" / "catalog.json"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS instruments (
    symbol TEXT PRIMARY KEY,
    yahoo_symbol TEXT,
    bse_symbol TEXT,
    name TEXT NOT NULL,
    market TEXT NOT NULL,
    category TEXT NOT NULL,
    exchange TEXT NOT NULL,
    currency TEXT NOT NULL,
    sector TEXT,
    industry TEXT
);

CREATE TABLE IF NOT EXISTS ohlcv_prices (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER NOT NULL,
    PRIMARY KEY (symbol, date)
);

CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_date ON ohlcv_prices(symbol, date);

CREATE TABLE IF NOT EXISTS data_freshness (
    symbol TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    raw_rows INTEGER NOT NULL,
    valid_rows INTEGER NOT NULL,
    duplicates_removed INTEGER NOT NULL,
    missing_values_filled INTEGER NOT NULL,
    invalid_rows_dropped INTEGER NOT NULL,
    date_start TEXT,
    date_end TEXT,
    is_monotonic INTEGER NOT NULL,
    ingested_at TEXT NOT NULL
);
"""


def normalize_symbol_alias(raw: str, catalog: List[Dict]) -> str:
    """Resolve TCS, TCS.NS, TCS.BO, ^NSEI, NIFTY50, ^BSESN, SENSEX, ^GSPC -> canonical symbol."""
    cleaned = (raw or "").strip().upper()
    if not cleaned:
        return ""
    for item in catalog:
        candidates = {
            (item.get("symbol") or "").upper(),
            (item.get("yahoo_symbol") or "").upper(),
            (item.get("bse_symbol") or "").upper(),
        }
        if cleaned in candidates:
            return item["symbol"].upper()
    return cleaned.split(".")[0]


class MarketDataRepository:
    def __init__(
        self,
        db_path: Optional[Path] = None,
        catalog_path: Optional[Path] = None,
    ):
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.catalog_path = Path(catalog_path or DEFAULT_CATALOG_PATH)
        self._lock = threading.RLock()
        self._frame_cache: Dict[str, pd.DataFrame] = {}
        self._catalog: List[Dict] = self._load_catalog()
        self.ensure_schema()

    def _load_catalog(self) -> List[Dict]:
        if self.catalog_path.exists():
            payload = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            return payload.get("instruments", [])
        return []

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(SCHEMA_SQL)
                for item in self._catalog:
                    conn.execute(
                        """
                        INSERT INTO instruments
                        (symbol, yahoo_symbol, bse_symbol, name, market, category, exchange, currency, sector, industry)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(symbol) DO UPDATE SET
                            yahoo_symbol=excluded.yahoo_symbol,
                            bse_symbol=excluded.bse_symbol,
                            name=excluded.name,
                            market=excluded.market,
                            category=excluded.category,
                            exchange=excluded.exchange,
                            currency=excluded.currency,
                            sector=excluded.sector,
                            industry=excluded.industry
                        """,
                        (
                            item["symbol"],
                            item.get("yahoo_symbol"),
                            item.get("bse_symbol"),
                            item["name"],
                            item["market"],
                            item["category"],
                            item["exchange"],
                            item["currency"],
                            item.get("sector"),
                            item.get("industry"),
                        ),
                    )
                conn.commit()

    def canonical_symbol(self, raw: str) -> str:
        return normalize_symbol_alias(raw, self._catalog)

    def upsert_prices(self, symbol: str, df: pd.DataFrame, report: DataQualityReport) -> int:
        canon = self.canonical_symbol(symbol)
        rows = [
            (
                canon,
                row["Date"].strftime("%Y-%m-%d"),
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                int(row["Volume"]),
            )
            for _, row in df.iterrows()
        ]
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM ohlcv_prices WHERE symbol = ?", (canon,))
                conn.executemany(
                    "INSERT INTO ohlcv_prices (symbol, date, open, high, low, close, volume) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
                conn.execute(
                    """
                    INSERT INTO data_freshness
                    (symbol, source, raw_rows, valid_rows, duplicates_removed, missing_values_filled,
                     invalid_rows_dropped, date_start, date_end, is_monotonic, ingested_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol) DO UPDATE SET
                        source=excluded.source,
                        raw_rows=excluded.raw_rows,
                        valid_rows=excluded.valid_rows,
                        duplicates_removed=excluded.duplicates_removed,
                        missing_values_filled=excluded.missing_values_filled,
                        invalid_rows_dropped=excluded.invalid_rows_dropped,
                        date_start=excluded.date_start,
                        date_end=excluded.date_end,
                        is_monotonic=excluded.is_monotonic,
                        ingested_at=excluded.ingested_at
                    """,
                    (
                        canon,
                        report.source,
                        report.raw_rows,
                        report.valid_rows,
                        report.duplicates_removed,
                        report.missing_values_filled,
                        report.invalid_rows_dropped,
                        report.date_start,
                        report.date_end,
                        1 if report.is_monotonic else 0,
                        report.ingested_at or utc_now_iso(),
                    ),
                )
                conn.commit()
            self._frame_cache.pop(canon, None)
        return len(rows)

    def list_instruments(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT i.*, f.source, f.valid_rows, f.date_start, f.date_end, f.ingested_at
                FROM instruments i
                INNER JOIN data_freshness f ON i.symbol = f.symbol
                ORDER BY
                    CASE i.category
                        WHEN 'Index' THEN 0
                        WHEN 'NSE/BSE Equity' THEN 1
                        ELSE 2
                    END,
                    i.symbol
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_instrument(self, symbol: str) -> Optional[Dict]:
        canon = self.canonical_symbol(symbol)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT i.*, f.source, f.valid_rows, f.date_start, f.date_end, f.ingested_at,
                       f.duplicates_removed, f.missing_values_filled, f.invalid_rows_dropped
                FROM instruments i
                LEFT JOIN data_freshness f ON i.symbol = f.symbol
                WHERE i.symbol = ?
                """,
                (canon,),
            ).fetchone()
        return dict(row) if row else None

    def get_prices(self, symbol: str) -> Optional[pd.DataFrame]:
        canon = self.canonical_symbol(symbol)
        with self._lock:
            if canon in self._frame_cache:
                return self._frame_cache[canon].copy()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume FROM ohlcv_prices WHERE symbol = ? ORDER BY date ASC",
                (canon,),
            ).fetchall()
        if not rows:
            return None
        df = pd.DataFrame(
            rows,
            columns=["Date", "Open", "High", "Low", "Close", "Volume"],
        )
        df["Date"] = pd.to_datetime(df["Date"])
        meta = self.get_freshness(canon)
        df.attrs["source"] = (meta or {}).get("source", "sqlite_bundled")
        df.attrs["ingested_at"] = (meta or {}).get("ingested_at")
        with self._lock:
            # Keep bounded cache (max 25 DataFrames in memory)
            if len(self._frame_cache) >= 25:
                oldest = next(iter(self._frame_cache))
                self._frame_cache.pop(oldest, None)
            self._frame_cache[canon] = df
        return df.copy()

    def get_freshness(self, symbol: str) -> Optional[Dict]:
        canon = self.canonical_symbol(symbol)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM data_freshness WHERE symbol = ?", (canon,)).fetchone()
        return dict(row) if row else None

    def get_all_freshness(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, i.name, i.market, i.category, i.exchange, i.currency
                FROM data_freshness f
                JOIN instruments i ON i.symbol = f.symbol
                ORDER BY f.symbol
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def ingest_dataframe(self, symbol: str, df: pd.DataFrame, source: str) -> DataQualityReport:
        canon = self.canonical_symbol(symbol)
        cleaned, report = validate_and_clean_ohlcv(df, symbol=canon, source=source)
        self.upsert_prices(canon, cleaned, report)
        return report
