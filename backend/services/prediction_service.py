"""
PredictionService facade delegating to `ml.inference.InferenceEngine`.

Keeps runtime inference fast and memory-bounded (<400 MB RAM) by loading compact
pre-trained artifacts from `models/artifacts/` rather than training inside HTTP requests.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from core.settings import settings
from core.validation import base_symbol
from ml.inference import InferenceEngine, inference_engine
from repositories import get_repository
from repositories.sqlite_store import utc_now
from services.market_data_service import stock_service


class PredictionService:
    def __init__(self, engine: InferenceEngine = None, repository=None):
        self.engine = engine or inference_engine
        self._repo = repository

    @property
    def repo(self):
        return self._repo or get_repository()

    def predict(self, symbol: str, horizon: int = 5, store: bool = True) -> Dict:
        canon = stock_service.repo.canonical_symbol(base_symbol(symbol))
        df = stock_service.get_price_history(canon, "max")
        result = self.engine.predict(canon, horizon=horizon, df=df)
        if store:
            self._store(result)
        return result

    def predict_all(self, symbol: str) -> List[Dict]:
        return [self.predict(symbol, h) for h in settings.PREDICTION_HORIZONS]

    def _store(self, result: Dict) -> None:
        try:
            existing = self.repo.find_one(
                "predictions",
                stock_id=result["symbol"],
                prediction_date=result["prediction_date"],
                horizon=str(result["horizon_trading_days"]),
                model_version=result["model_version"],
            )
            if existing:
                return
            self.repo.insert(
                "predictions",
                {
                    "stock_id": result["symbol"],
                    "prediction_date": result["prediction_date"],
                    "target_date": result["target_date"],
                    "horizon": str(result["horizon_trading_days"]),
                    "base_price": str(result["base_price"]),
                    "predicted_price": str(result["predicted_price"]),
                    "predicted_direction": result["predicted_direction"],
                    "confidence": str(result["confidence"]),
                    "model_version": result["model_version"],
                },
            )
        except Exception:
            pass

    def evaluate_prediction(self, symbol: str) -> Dict:
        base = stock_service.repo.canonical_symbol(base_symbol(symbol))
        df = stock_service.get_price_history(base, "max").set_index("Date")
        evaluated, pending = [], 0
        for rec in self.repo.find("predictions", stock_id=base):
            if rec.get("evaluated_at"):
                evaluated.append(rec)
                continue
            target = pd.Timestamp(rec["target_date"])
            realised = df[df.index >= target]
            if realised.empty:
                pending += 1
                continue
            actual = float(realised["Close"].iloc[0])
            actual_dir = "up" if actual > float(rec["base_price"]) else "down"
            changes = {
                "actual_price": str(round(actual, 2)),
                "actual_direction": actual_dir,
                "is_correct": actual_dir == rec["predicted_direction"],
                "evaluated_at": utc_now(),
            }
            self.repo.update("predictions", rec["id"], changes)
            evaluated.append({**rec, **changes})
        hits = [r for r in evaluated if r.get("is_correct") in (True, 1, "TRUE", "True")]
        return {
            "symbol": base,
            "evaluated": len(evaluated),
            "pending": pending,
            "live_directional_accuracy": round(len(hits) / len(evaluated), 4) if evaluated else None,
            "records": evaluated[-20:],
        }


prediction_service = PredictionService()
