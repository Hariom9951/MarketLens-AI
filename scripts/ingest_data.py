"""
MarketLens AI — Offline Financial Data Ingestion Script.

Populates data/marketlens.db with validated, deduplicated, aligned OHLCV time-series:
1. Uses bundled snapshots (frontend/public/snapshots/*.json) and CSVs (backend/services/data/*.csv)
   so all 15+ NSE/BSE stocks work completely offline.
2. Fetches missing catalog assets (e.g., ICICIBANK, NIFTY50, SENSEX, SP500, AAPL, MSFT)
   from Yahoo Finance when --live is passed or when missing from local storage.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.pipeline import (  # noqa: E402
    fetch_from_yahoo_chart,
    load_from_csv,
    load_from_snapshot_json,
    validate_and_clean_ohlcv,
)
from data.repository import MarketDataRepository  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ingest_data")


def _fetch_yfinance_fallback(yahoo_symbol: str, period: str = "5y"):
    df = fetch_from_yahoo_chart(yahoo_symbol, range_str=period)
    if df is not None and not df.empty:
        return df, f"yahoo_chart:{yahoo_symbol}"
    try:
        import yfinance as yf
        raw = yf.Ticker(yahoo_symbol).history(period=period, interval="1d", auto_adjust=False)
        if raw is not None and not raw.empty:
            raw = raw.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
            return raw, f"yfinance:{yahoo_symbol}"
    except Exception as exc:
        logger.warning("yfinance fallback failed for %s: %s", yahoo_symbol, exc)
    return None, None


def run_ingestion(live_refresh: bool = False) -> dict:
    repo = MarketDataRepository()
    catalog_path = PROJECT_ROOT / "data" / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8")).get("instruments", [])

    snapshots_dir = PROJECT_ROOT / "frontend" / "public" / "snapshots"
    csv_dir = PROJECT_ROOT / "backend" / "services" / "data"

    summary = {"ingested": [], "failed": []}

    for item in catalog:
        sym = item["symbol"]
        yahoo_sym = item.get("yahoo_symbol") or sym
        loaded = False

        if live_refresh:
            raw_df, src = _fetch_yfinance_fallback(yahoo_sym)
            if raw_df is not None:
                cleaned, report = validate_and_clean_ohlcv(raw_df, symbol=sym, source=src)
                repo.upsert_prices(sym, cleaned, report)
                summary["ingested"].append(report.to_dict())
                loaded = True
                logger.info("Ingested live %s (%d rows, %s -> %s)", sym, report.valid_rows, report.date_start, report.date_end)

        if not loaded:
            snap_file = snapshots_dir / f"{sym}.json"
            csv_file = csv_dir / f"{sym}.csv"
            if snap_file.exists():
                cleaned, report = load_from_snapshot_json(snap_file, symbol=sym)
                repo.upsert_prices(sym, cleaned, report)
                summary["ingested"].append(report.to_dict())
                loaded = True
                logger.info("Ingested snapshot %s (%d rows)", sym, report.valid_rows)
            elif csv_file.exists():
                cleaned, report = load_from_csv(csv_file, symbol=sym)
                repo.upsert_prices(sym, cleaned, report)
                summary["ingested"].append(report.to_dict())
                loaded = True
                logger.info("Ingested CSV %s (%d rows)", sym, report.valid_rows)

        if not loaded:
            # Fetch missing instruments (indices, international, ICICIBANK) if not bundled yet
            raw_df, src = _fetch_yfinance_fallback(yahoo_sym)
            if raw_df is not None:
                cleaned, report = validate_and_clean_ohlcv(raw_df, symbol=sym, source=src)
                repo.upsert_prices(sym, cleaned, report)
                summary["ingested"].append(report.to_dict())
                loaded = True
                logger.info("Fetched & stored %s (%d rows, %s -> %s)", sym, report.valid_rows, report.date_start, report.date_end)
            else:
                summary["failed"].append(sym)
                logger.warning("Could not ingest %s", sym)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest MarketLens AI financial datasets into SQLite.")
    parser.add_argument("--live", action="store_true", help="Force live refresh from Yahoo Finance")
    args = parser.parse_args()
    result = run_ingestion(live_refresh=args.live)
    print(f"Ingested {len(result['ingested'])} instruments; failed: {result['failed']}")
