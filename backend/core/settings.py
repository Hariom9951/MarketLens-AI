"""
Centralised, environment-driven settings for MarketLens AI.

Designed for zero-cost deployment (512 MB RAM, no mandatory paid API keys,
no paid databases, and offline-first bundled SQLite data + pre-trained artifacts).
"""

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    ENV = os.getenv("APP_ENV", "production")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # Data & Storage
    MARKET_DB_PATH = os.getenv("MARKET_DB_PATH", str(PROJECT_ROOT / "data" / "marketlens.db"))
    CATALOG_PATH = os.getenv("CATALOG_PATH", str(PROJECT_ROOT / "data" / "catalog.json"))
    RUNTIME_DB_PATH = os.getenv("RUNTIME_DB_PATH", ":memory:")
    REPORTS_DIR = os.getenv("REPORTS_DIR", "/tmp/marketlens_reports")
    LIVE_MARKET_DATA = _bool("LIVE_MARKET_DATA", False)
    DEFAULT_EXCHANGE_SUFFIX = os.getenv("DEFAULT_EXCHANGE_SUFFIX", ".NS")

    # Frontend static bundle (served from same origin in production container)
    STATIC_DIR = os.getenv("STATIC_DIR", str(PROJECT_ROOT / "frontend" / "build"))

    # ML & Explainability
    MODEL_ARTIFACTS_DIR = os.getenv("MODEL_ARTIFACTS_DIR", str(PROJECT_ROOT / "models" / "artifacts"))
    MODEL_REPORT_PATH = os.getenv("MODEL_REPORT_PATH", str(PROJECT_ROOT / "models" / "evaluation_report.json"))
    PREDICTION_HORIZONS = [int(h) for h in os.getenv("PREDICTION_HORIZONS", "1,5").split(",") if h.strip()]

    # Research Assistant & News
    DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", str(PROJECT_ROOT / "data" / "documents"))
    NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
    NEWS_PAGE_SIZE = int(os.getenv("NEWS_PAGE_SIZE", "8"))
    OLLAMA_ENABLED = _bool("OLLAMA_ENABLED", False)

    # Reliability & Limits
    RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "6"))
    WORKER_THREADS = int(os.getenv("WORKER_THREADS", "2"))
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", str(256 * 1024)))
    CACHE_ENABLED = _bool("CACHE_ENABLED", True)
    CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "600"))
    CACHE_MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "256"))


settings = Settings()

DISCLAIMER = (
    "MarketLens AI provides educational market analytics, experimental forecasts, and document-grounded "
    "research summaries. Outputs are probabilistic, derived from historical data, and are not "
    "personalized investment advice or guarantees of future returns."
)
