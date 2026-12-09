"""Input validation and sanitization helpers for MarketLens AI APIs."""

from __future__ import annotations

import re

_SYMBOL_RE = re.compile(r"^[\^A-Z0-9&\-]{1,20}(\.(NS|BO))?$")
MAX_QUESTION_CHARS = 1000
MAX_TEXT_CHARS = 3000
VALID_PERIODS = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}


class ValidationError(ValueError):
    pass


def clean_symbol(raw: str) -> str:
    symbol = (raw or "").strip().upper()
    if not _SYMBOL_RE.match(symbol):
        raise ValidationError(f"Invalid market symbol: {raw!r}")
    return symbol


def base_symbol(symbol: str) -> str:
    cleaned = clean_symbol(symbol)
    if cleaned.startswith("^"):
        alias = {"^NSEI": "NIFTY50", "^BSESN": "SENSEX", "^GSPC": "SP500"}
        return alias.get(cleaned, cleaned)
    return cleaned.split(".")[0].upper()


def clean_period(raw: str, default: str = "1y") -> str:
    period = (raw or default).strip().lower()
    if period not in VALID_PERIODS:
        raise ValidationError(f"Invalid period: {raw!r}. Allowed: {sorted(VALID_PERIODS)}")
    return period


def clean_horizon(raw, default: int = 5) -> int:
    try:
        horizon = int(default if raw is None else raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError("horizon must be an integer") from exc
    if horizon not in {1, 5} and not (1 <= horizon <= 20):
        raise ValidationError("horizon must be between 1 and 20 trading days")
    return horizon


def clean_question(raw) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("A non-empty 'question' is required")
    question = raw.strip()
    if len(question) > MAX_QUESTION_CHARS:
        raise ValidationError(f"Question must be at most {MAX_QUESTION_CHARS} characters")
    return question


def clean_sentiment_text(raw) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("A non-empty 'text' field is required")
    text = raw.strip()
    if len(text) > MAX_TEXT_CHARS:
        raise ValidationError(f"Text must be at most {MAX_TEXT_CHARS} characters")
    return text
