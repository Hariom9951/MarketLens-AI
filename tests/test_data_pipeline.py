"""Tests for financial data ingestion, schema validation, causal cleaning, and SQLite repository."""

import numpy as np
import pandas as pd
import pytest

from data.pipeline import DataSchemaError, validate_and_clean_ohlcv
from data.repository import MarketDataRepository


def test_schema_validation_rejects_missing_columns():
    bad = pd.DataFrame({"Date": ["2025-01-01"], "Close": [100.0]})
    with pytest.raises(DataSchemaError):
        validate_and_clean_ohlcv(bad, symbol="TEST")


def test_deduplication_and_chronological_sorting():
    raw = pd.DataFrame(
        {
            "Date": ["2025-01-03", "2025-01-01", "2025-01-02", "2025-01-02"],
            "Open": [102.0, 100.0, 101.0, 101.5],
            "High": [103.0, 101.0, 102.0, 102.5],
            "Low": [101.0, 99.0, 100.0, 100.5],
            "Close": [102.5, 100.5, 101.5, 101.8],
            "Volume": [1000, 1200, 1100, 1500],
        }
    )
    cleaned, report = validate_and_clean_ohlcv(raw, symbol="TEST", source="unit_test")
    assert report.duplicates_removed == 1
    assert report.valid_rows == 3
    assert report.is_monotonic is True
    assert cleaned["Date"].is_monotonic_increasing
    assert cleaned.iloc[1]["Close"] == pytest.approx(101.8)


def test_missing_value_handling_is_strictly_causal():
    raw = pd.DataFrame(
        {
            "Date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "Open": [100.0, np.nan, 104.0],
            "High": [101.0, 103.0, 105.0],
            "Low": [99.0, 100.0, 103.0],
            "Close": [100.5, 102.0, 104.5],
            "Volume": [1000, np.nan, 1200],
        }
    )
    cleaned, report = validate_and_clean_ohlcv(raw, symbol="TEST")
    assert report.missing_values_filled == 2
    # Missing Open filled from same-day Close, never from future day (104.0)
    assert cleaned.iloc[1]["Open"] == pytest.approx(102.0)
    assert cleaned.iloc[1]["Volume"] == 0


def test_sqlite_repository_has_indian_and_international_datasets():
    repo = MarketDataRepository()
    instruments = {row["symbol"]: row for row in repo.list_instruments()}
    for expected in ("TCS", "RELIANCE", "INFY", "NIFTY50", "SENSEX", "SP500", "AAPL", "MSFT"):
        assert expected in instruments
    assert repo.canonical_symbol("TCS.NS") == "TCS"
    assert repo.canonical_symbol("^NSEI") == "NIFTY50"
    assert repo.canonical_symbol("^BSESN") == "SENSEX"
    assert repo.canonical_symbol("^GSPC") == "SP500"
    df = repo.get_prices("NIFTY50")
    assert df is not None and len(df) > 500
