"""
Financial data ingestion, validation, cleaning, and time-series alignment pipeline.

Design rules:
- Strictly causal missing-value handling (never backfill future prices into past rows).
- Explicit schema validation and duplicate detection with structured quality metrics.
- Supports bundled CSVs, pre-extracted JSON snapshots, and optional live Yahoo Finance ingestion.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_OHLCV_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")


class DataSchemaError(ValueError):
    """Raised when an OHLCV dataset fails required schema or sanity checks."""


@dataclass
class DataQualityReport:
    symbol: str
    source: str
    raw_rows: int
    valid_rows: int
    duplicates_removed: int
    missing_values_filled: int
    invalid_rows_dropped: int
    date_start: Optional[str]
    date_end: Optional[str]
    is_monotonic: bool
    ingested_at: str

    def to_dict(self) -> Dict:
        return asdict(self)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_and_clean_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    source: str = "unknown",
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """Validate schema, clean anomalies, deduplicate, and align OHLCV chronologically."""
    if df is None or df.empty:
        raise DataSchemaError(f"Empty dataset for {symbol}")

    frame = df.copy()
    # Handle yfinance multi-index columns if present
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [c[0] if isinstance(c, tuple) else c for c in frame.columns]

    missing_cols = [c for c in REQUIRED_OHLCV_COLUMNS if c not in frame.columns]
    if missing_cols:
        raise DataSchemaError(f"Dataset for {symbol} missing columns: {missing_cols}")

    raw_rows = int(len(frame))
    frame = frame[list(REQUIRED_OHLCV_COLUMNS)].copy()

    # Parse dates safely (supports ISO YYYY-MM-DD and DD-MM-YYYY)
    parsed_iso = pd.to_datetime(frame["Date"], format="%Y-%m-%d", errors="coerce")
    if parsed_iso.isna().mean() > 0.5:
        frame["Date"] = pd.to_datetime(frame["Date"], dayfirst=True, errors="coerce")
    else:
        frame["Date"] = parsed_iso

    if hasattr(frame["Date"].dt, "tz") and frame["Date"].dt.tz is not None:
        frame["Date"] = frame["Date"].dt.tz_localize(None)
    frame["Date"] = frame["Date"].dt.normalize()

    for col in ("Open", "High", "Low", "Close", "Volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    before_drop = len(frame)
    frame = frame.dropna(subset=["Date", "Close"])
    frame = frame[frame["Close"] > 0]

    # Sort ascending BEFORE deduplication and causal filling
    frame = frame.sort_values("Date", ascending=True)
    before_dedup = len(frame)
    frame = frame.drop_duplicates(subset=["Date"], keep="last")
    duplicates_removed = int(before_dedup - len(frame))

    # Causal missing-value handling: fill Open/High/Low from prior/same Close, Volume=0
    missing_filled = 0
    for col in ("Open", "High", "Low"):
        na_count = int(frame[col].isna().sum())
        if na_count:
            frame[col] = frame[col].fillna(frame["Close"])
            missing_filled += na_count

    vol_na = int(frame["Volume"].isna().sum())
    if vol_na:
        frame["Volume"] = frame["Volume"].fillna(0)
        missing_filled += vol_na
    frame["Volume"] = frame["Volume"].clip(lower=0).astype("int64")

    # Enforce OHLC envelope consistency (High >= max(O,C,L), Low <= min(O,C,H))
    frame["High"] = np.maximum(frame["High"], np.maximum(frame["Open"], frame["Close"]))
    frame["Low"] = np.minimum(frame["Low"], np.minimum(frame["Open"], frame["Close"]))
    frame = frame[frame["Low"] > 0].reset_index(drop=True)

    invalid_dropped = int(before_drop - duplicates_removed - len(frame))
    if frame.empty:
        raise DataSchemaError(f"No valid OHLCV rows remain after cleaning for {symbol}")

    report = DataQualityReport(
        symbol=symbol,
        source=source,
        raw_rows=raw_rows,
        valid_rows=int(len(frame)),
        duplicates_removed=duplicates_removed,
        missing_values_filled=missing_filled,
        invalid_rows_dropped=max(0, invalid_dropped),
        date_start=frame["Date"].iloc[0].strftime("%Y-%m-%d"),
        date_end=frame["Date"].iloc[-1].strftime("%Y-%m-%d"),
        is_monotonic=bool(frame["Date"].is_monotonic_increasing),
        ingested_at=utc_now_iso(),
    )
    return frame, report


def align_trading_calendar(
    df: pd.DataFrame,
    benchmark_dates: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Align series to a clean chronological index and optionally mark benchmark overlap."""
    out = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    if benchmark_dates is not None and not benchmark_dates.empty:
        bench_set = set(pd.to_datetime(benchmark_dates).dt.normalize())
        out["aligned_with_benchmark"] = out["Date"].isin(bench_set)
    return out


def load_from_csv(path: Path, symbol: str) -> Tuple[pd.DataFrame, DataQualityReport]:
    raw = pd.read_csv(path)
    return validate_and_clean_ohlcv(raw, symbol=symbol, source=f"csv:{path.name}")


def load_from_snapshot_json(path: Path, symbol: str) -> Tuple[pd.DataFrame, DataQualityReport]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    prices = payload.get("prices") or {}
    frame = pd.DataFrame(
        {
            "Date": prices.get("date", []),
            "Open": prices.get("open", []),
            "High": prices.get("high", []),
            "Low": prices.get("low", []),
            "Close": prices.get("close", []),
            "Volume": prices.get("volume", []),
        }
    )
    src = f"bundled_snapshot:{prices.get('source', 'historical')}"
    return validate_and_clean_ohlcv(frame, symbol=symbol, source=src)


def fetch_from_yahoo_chart(yahoo_symbol: str, range_str: str = "5y", timeout: float = 10.0) -> Optional[pd.DataFrame]:
    """Lightweight Yahoo Finance v8 chart API fetcher using requests (no heavy SDK required)."""
    import requests

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
    params = {"range": range_str, "interval": "1d", "events": "history"}
    headers = {"User-Agent": "MarketLensAI/1.0 (Educational Research)"}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            logger.warning("Yahoo chart HTTP %s for %s", resp.status_code, yahoo_symbol)
            return None
        data = resp.json()
        result = ((data.get("chart") or {}).get("result") or [None])[0]
        if not result:
            return None
        timestamps = result.get("timestamp") or []
        quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
        adj = ((result.get("indicators") or {}).get("adjclose") or [{}])[0]
        if not timestamps or not quote.get("close"):
            return None
        dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None).normalize()
        df = pd.DataFrame(
            {
                "Date": dates,
                "Open": quote.get("open"),
                "High": quote.get("high"),
                "Low": quote.get("low"),
                "Close": adj.get("adjclose") or quote.get("close"),
                "Volume": quote.get("volume"),
            }
        )
        return df
    except Exception as exc:
        logger.warning("Yahoo chart fetch failed for %s: %s", yahoo_symbol, exc)
        return None
