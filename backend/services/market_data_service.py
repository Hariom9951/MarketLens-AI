"""
MarketLens AI Market Data Service facade.

Delegates historical storage & retrieval to `data.repository.MarketDataRepository`
(SQLite bundled offline-first dataset) with optional live Yahoo Finance refresh when
`LIVE_MARKET_DATA=true`, automatically falling back to the local SQLite dataset if
an external provider is unavailable.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.settings import settings  # noqa: E402
from core.validation import base_symbol  # noqa: E402
from data.pipeline import fetch_from_yahoo_chart, validate_and_clean_ohlcv  # noqa: E402
from data.repository import MarketDataRepository  # noqa: E402

logger = logging.getLogger(__name__)

PERIOD_DAYS = {
    "1d": 1, "5d": 5, "1mo": 31, "3mo": 92, "6mo": 183,
    "1y": 365, "2y": 730, "5y": 1826, "10y": 3652,
}

_cache_lock = threading.Lock()
_live_cache: Dict[str, tuple[float, pd.DataFrame]] = {}
_LIVE_TTL_SECONDS = 900


class StockNotFoundError(LookupError):
    pass


def filter_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    if df.empty or period in (None, "max"):
        return df
    last = df["Date"].iloc[-1]
    if period == "ytd":
        out = df[df["Date"] >= pd.Timestamp(year=last.year, month=1, day=1)]
    elif period == "1d":
        out = df.tail(1)
    elif period == "5d":
        out = df.tail(5)
    elif period in PERIOD_DAYS:
        out = df[df["Date"] >= last - pd.Timedelta(days=PERIOD_DAYS[period])]
    else:
        return df
    out = out.copy()
    out.attrs = dict(df.attrs)
    return out


class StockService:
    def __init__(self, db_path: Optional[str] = None, live: Optional[bool] = None):
        self.repo = MarketDataRepository(db_path=Path(db_path) if db_path else Path(settings.MARKET_DB_PATH))
        self.live = settings.LIVE_MARKET_DATA if live is None else live

    def list_supported(self) -> List[Dict]:
        return self.repo.list_instruments()

    def get_stock(self, symbol: str) -> Dict:
        canon = self.repo.canonical_symbol(base_symbol(symbol))
        info = self.repo.get_instrument(canon)
        if info:
            return info
        return {
            "symbol": canon,
            "name": canon,
            "exchange": "NSE/BSE",
            "market": "India",
            "category": "Equity",
            "currency": "INR",
            "sector": None,
            "industry": None,
        }

    def _load_live(self, canon: str, yahoo_symbol: str) -> Optional[pd.DataFrame]:
        key = f"live:{canon}"
        with _cache_lock:
            cached = _live_cache.get(key)
            if cached and time.monotonic() - cached[0] < _LIVE_TTL_SECONDS:
                return cached[1].copy()
        raw = fetch_from_yahoo_chart(yahoo_symbol, range_str="5y", timeout=settings.HTTP_TIMEOUT_SECONDS)
        if raw is None or raw.empty:
            return None
        cleaned, _ = validate_and_clean_ohlcv(raw, symbol=canon, source=f"yahoo_live:{yahoo_symbol}")
        cleaned.attrs["source"] = "yahoo_live"
        cleaned.attrs["ingested_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with _cache_lock:
            if len(_live_cache) >= 20:
                _live_cache.pop(next(iter(_live_cache)), None)
            _live_cache[key] = (time.monotonic(), cleaned)
        return cleaned.copy()

    def get_price_history(self, symbol: str, period: str = "max") -> pd.DataFrame:
        canon = self.repo.canonical_symbol(base_symbol(symbol))
        df = None
        if self.live:
            meta = self.repo.get_instrument(canon)
            yahoo_sym = (meta or {}).get("yahoo_symbol") or f"{canon}{settings.DEFAULT_EXCHANGE_SUFFIX}"
            df = self._load_live(canon, yahoo_sym)
        if df is None:
            df = self.repo.get_prices(canon)
        if df is None or df.empty:
            raise StockNotFoundError(f"No historical market dataset found for {canon}")
        return filter_period(df, period)

    def get_live_price(self, symbol: str) -> Dict:
        canon = self.repo.canonical_symbol(base_symbol(symbol))
        df = self.get_price_history(canon, "1mo")
        latest, prev = df.iloc[-1], (df.iloc[-2] if len(df) > 1 else df.iloc[-1])
        change = float(latest["Close"] - prev["Close"])
        info = self.get_stock(canon)
        return {
            "symbol": canon,
            "name": info.get("name", canon),
            "currency": info.get("currency", "INR"),
            "price": round(float(latest["Close"]), 2),
            "open": round(float(latest["Open"]), 2),
            "high": round(float(latest["High"]), 2),
            "low": round(float(latest["Low"]), 2),
            "volume": int(latest["Volume"]) if pd.notna(latest["Volume"]) else 0,
            "previous_close": round(float(prev["Close"]), 2),
            "change": round(change, 2),
            "change_pct": round(change / float(prev["Close"]) * 100, 2) if prev["Close"] else 0.0,
            "as_of": pd.Timestamp(latest["Date"]).strftime("%Y-%m-%d"),
            "source": df.attrs.get("source", "bundled_sqlite"),
            "ingested_at": df.attrs.get("ingested_at"),
            "is_live": df.attrs.get("source") == "yahoo_live",
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def get_stock_metrics(self, symbol: str) -> Dict:
        canon = self.repo.canonical_symbol(base_symbol(symbol))
        df = self.get_price_history(canon, "max")
        close = df["Close"]
        last_year = filter_period(df, "1y")

        def ret(days: int) -> Optional[float]:
            window = df[df["Date"] >= df["Date"].iloc[-1] - pd.Timedelta(days=days)]
            if len(window) < 2:
                return None
            return round((float(window["Close"].iloc[-1]) / float(window["Close"].iloc[0]) - 1.0) * 100.0, 2)

        return {
            "symbol": canon,
            "last_close": round(float(close.iloc[-1]), 2),
            "high_52w": round(float(last_year["High"].max()), 2),
            "low_52w": round(float(last_year["Low"].min()), 2),
            "avg_volume_3m": int(filter_period(df, "3mo")["Volume"].mean()),
            "return_1m_pct": ret(30),
            "return_3m_pct": ret(91),
            "return_1y_pct": ret(365),
            "history_start": pd.Timestamp(df["Date"].iloc[0]).strftime("%Y-%m-%d"),
            "history_end": pd.Timestamp(df["Date"].iloc[-1]).strftime("%Y-%m-%d"),
            "trading_days": int(len(df)),
            "source": df.attrs.get("source", "bundled_sqlite"),
            "ingested_at": df.attrs.get("ingested_at"),
        }

    def get_data_status(self) -> Dict:
        freshness = self.repo.get_all_freshness()
        return {
            "total_instruments": len(freshness),
            "live_market_data_enabled": self.live,
            "offline_demo_ready": len(freshness) > 0,
            "datasets": freshness,
        }


stock_service = StockService()
