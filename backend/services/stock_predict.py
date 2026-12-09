"""Legacy-compatible linear trend projection handler backed by SQLite MarketDataRepository."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from flask import jsonify
from sklearn.linear_model import LinearRegression

from core.validation import base_symbol
from services.market_data_service import StockNotFoundError, stock_service


def predict_stock_handler(symbol: str):
    """Illustrative long-term linear trend projection (educational comparison only)."""
    try:
        canon = stock_service.repo.canonical_symbol(base_symbol(symbol))
        try:
            data = stock_service.get_price_history(canon, "max")[["Date", "Close"]].copy()
        except StockNotFoundError:
            return jsonify({"error": f"Price data not found for {canon}"}), 404

        data = data.sort_values("Date")
        X = data["Date"].map(datetime.toordinal).to_numpy().reshape(-1, 1)
        y = data["Close"].to_numpy().flatten()

        model = LinearRegression().fit(X, y)
        future_dates = [datetime.now() + timedelta(days=365 * i) for i in range(1, 11)]
        future_ordinals = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
        predictions = model.predict(future_ordinals)
        predicted_dates = [d.strftime("%Y-%m-%d") for d in future_dates]

        current_price = float(y[-1])
        returns = [
            {
                "stocks_bought": qty,
                "current_price": round(current_price * qty, 2),
                "after_1_year": round(float(predictions[0]) * qty, 2),
                "after_5_years": round(float(predictions[4]) * qty, 2),
                "after_10_years": round(float(predictions[9]) * qty, 2),
            }
            for qty in (10, 20, 50, 100)
        ]

        return jsonify(
            {
                "symbol": canon,
                "predictions": [round(float(p), 2) for p in predictions],
                "predicted_dates": predicted_dates,
                "actual": [round(float(v), 2) for v in y],
                "actual_dates": data["Date"].dt.strftime("%Y-%m-%d").tolist(),
                "returns": returns,
                "disclaimer": "Illustrative linear trend extrapolation only; not a validated forecast.",
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Internal Server Error: {str(exc)}"}), 500
