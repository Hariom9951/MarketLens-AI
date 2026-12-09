"""News & curated offline sentiment facade."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Dict, List

import requests

from analytics.sentiment import sentiment_analyzer
from core.settings import settings
from core.validation import base_symbol
from repositories import get_repository
from services.market_data_service import stock_service

logger = logging.getLogger(__name__)


def fetch_latest_news(symbol: str, page_size: int = None) -> Dict:
    base = stock_service.repo.canonical_symbol(base_symbol(symbol))
    company = stock_service.get_stock(base)["name"]
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if not settings.NEWS_API_KEY:
        offline = sentiment_analyzer.get_symbol_sentiment(base)
        return {
            "articles": offline["articles"],
            "sentiment_summary": offline["sentiment_summary"],
            "mode": offline["mode"],
            "provider_available": False,
            "retrieved_at": retrieved_at,
        }

    params = {
        "q": f'"{company}" OR {base}',
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": page_size or settings.NEWS_PAGE_SIZE,
        "apiKey": settings.NEWS_API_KEY,
    }
    try:
        resp = requests.get("https://newsapi.org/v2/everything", params=params, timeout=settings.HTTP_TIMEOUT_SECONDS)
        data = resp.json() if resp.status_code == 200 else None
    except (requests.RequestException, ValueError) as exc:
        logger.warning("NewsAPI failed for %s: %s", base, exc)
        data = None

    if not data or data.get("status") != "ok" or not data.get("articles"):
        offline = sentiment_analyzer.get_symbol_sentiment(base)
        return {
            "articles": offline["articles"],
            "sentiment_summary": offline["sentiment_summary"],
            "mode": offline["mode"],
            "provider_available": False,
            "retrieved_at": retrieved_at,
        }

    analyzed, summary = sentiment_analyzer.analyze_documents(data["articles"])
    for a in analyzed:
        a["retrieved_at"] = retrieved_at
    return {
        "articles": analyzed,
        "sentiment_summary": summary,
        "mode": "live_feed",
        "provider_available": True,
        "retrieved_at": retrieved_at,
    }


def persist_articles(symbol: str, articles: List[Dict], repo=None) -> int:
    repo = repo or get_repository()
    base = base_symbol(symbol)
    known = {r.get("url") for r in repo.find("news_articles", stock_id=base)}
    added = 0
    for a in articles:
        if not a.get("url") or a["url"] in known:
            continue
        repo.insert(
            "news_articles",
            {
                "stock_id": base,
                "title": a.get("title"),
                "description": a.get("description"),
                "url": a.get("url"),
                "source": (a.get("source") or {}).get("name") if isinstance(a.get("source"), dict) else a.get("source"),
                "published_at": a.get("publishedAt") or a.get("date"),
                "retrieved_at": a.get("retrieved_at"),
                "sentiment": a.get("sentiment"),
                "sentiment_score": str(a.get("sentiment_score")),
            },
        )
        known.add(a["url"])
        added += 1
    return added
