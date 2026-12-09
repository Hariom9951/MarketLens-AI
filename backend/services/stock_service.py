"""Stock data handler without heavy server-side Plotly dependency."""

from __future__ import annotations

import logging
from flask import jsonify

from core.validation import base_symbol
from services.market_data_service import StockNotFoundError, stock_service
from services.sentiment_service import fetch_stock_news_with_sentiment

logger = logging.getLogger(__name__)


def get_stock_data_handler(symbol: str, chart_period: str = "1mo", table_period: str = "1mo"):
    try:
        canon = stock_service.repo.canonical_symbol(base_symbol(symbol))
        try:
            chart_df = stock_service.get_price_history(canon, chart_period)
            table_df = stock_service.get_price_history(canon, table_period)
        except StockNotFoundError:
            return jsonify({"error": f"No data found for ticker {canon}"}), 404

        latest = chart_df.iloc[-1]
        info = stock_service.get_stock(canon)
        stock_basic_info = {
            "name": info.get("name", canon),
            "exchange": info.get("exchange", "NSE/BSE"),
            "open": round(float(latest["Open"]), 2),
            "close": round(float(latest["Close"]), 2),
            "high": round(float(latest["High"]), 2),
            "low": round(float(latest["Low"]), 2),
            "volume": int(latest["Volume"]),
        }

        table_out = table_df.copy()
        table_out["Date"] = table_out["Date"].dt.strftime("%d-%m-%Y")
        news_data = fetch_stock_news_with_sentiment(canon)

        return jsonify(
            {
                "symbol": canon,
                "stock_data": table_out.to_dict(orient="records"),
                "prices": {
                    "date": chart_df["Date"].dt.strftime("%Y-%m-%d").tolist(),
                    "open": chart_df["Open"].round(2).tolist(),
                    "high": chart_df["High"].round(2).tolist(),
                    "low": chart_df["Low"].round(2).tolist(),
                    "close": chart_df["Close"].round(2).tolist(),
                    "volume": chart_df["Volume"].astype(int).tolist(),
                },
                "stock_info": stock_basic_info,
                "stock_news": news_data.get("articles", []),
                "sentiment_summary": news_data.get("sentiment_summary", {}),
                "chart_period": chart_period,
                "table_period": table_period,
                "source": chart_df.attrs.get("source", "bundled_sqlite"),
            }
        )
    except Exception as exc:
        logger.exception("Error in get_stock_data_handler for %s", symbol)
        return jsonify({"error": str(exc)}), 500
