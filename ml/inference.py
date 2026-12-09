"""
Lightweight, lazy-loaded production inference engine.

Loads compact pre-trained `.joblib` artifacts from `models/artifacts/` on demand,
keeps an LRU cache bounded to prevent memory growth, and produces predictions with
calibrated confidence, uncertainty bands, and local feature attributions.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from data.repository import MarketDataRepository
from ml.explainability import MODEL_LIMITATIONS, explain_single_prediction
from ml.features import FEATURE_COLUMNS, engineer_features

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
REPORT_PATH = PROJECT_ROOT / "models" / "evaluation_report.json"


class InferenceEngine:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR, max_cached: int = 12):
        self.artifacts_dir = Path(artifacts_dir)
        self.max_cached = max_cached
        self._cache: OrderedDict[tuple, Dict] = OrderedDict()
        self._lock = threading.RLock()
        self._repo = MarketDataRepository()

    def _load_artifact(self, symbol: str, horizon: int) -> Optional[Dict]:
        canon = self._repo.canonical_symbol(symbol)
        key = (canon, int(horizon))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        path = self.artifacts_dir / f"{canon}_h{horizon}.joblib"
        if not path.exists():
            return None

        artifact = joblib.load(path)
        with self._lock:
            if len(self._cache) >= self.max_cached:
                self._cache.popitem(last=False)
            self._cache[key] = artifact
        return artifact

    def predict(self, symbol: str, horizon: int = 5, df: Optional[pd.DataFrame] = None) -> Dict:
        canon = self._repo.canonical_symbol(symbol)
        artifact = self._load_artifact(canon, horizon)
        if artifact is None:
            raise FileNotFoundError(f"No pre-trained model artifact found for {canon} (horizon={horizon})")

        price_df = df if df is not None else self._repo.get_prices(canon)
        if price_df is None or len(price_df) < 60:
            raise ValueError(f"Insufficient price history for inference on {canon}")

        feat_df = engineer_features(price_df).dropna(subset=FEATURE_COLUMNS)
        latest = feat_df.iloc[-1]
        x = latest[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)

        prob_up = float(artifact["classifier"].predict_proba(x)[0, 1])
        expected_return = float(artifact["regressor"].predict(x)[0])
        predicted_vol = float(np.clip(artifact["volatility_model"].predict(x)[0], 0.01, 2.0))
        resid_std = float(artifact.get("return_residual_std", 0.02))

        base_price = float(latest["Close"])
        predicted_price = base_price * (1.0 + expected_return)
        # 90% prediction interval (+/- 1.645 * residual std)
        lower_price = base_price * (1.0 + expected_return - 1.645 * resid_std)
        upper_price = base_price * (1.0 + expected_return + 1.645 * resid_std)

        direction = "up" if prob_up >= 0.5 else "down"
        confidence = max(prob_up, 1.0 - prob_up)
        if prob_up >= 0.55:
            outlook = "Bullish"
        elif prob_up <= 0.45:
            outlook = "Bearish"
        else:
            outlook = "Neutral"

        prediction_date = pd.Timestamp(latest["Date"])
        target_date = (prediction_date + pd.tseries.offsets.BDay(horizon)).strftime("%Y-%m-%d")

        local_explanation = explain_single_prediction(
            classifier=artifact["classifier"],
            regressor=artifact["regressor"],
            x_row=x,
            feature_names=FEATURE_COLUMNS,
            feature_baseline=artifact.get("feature_median"),
            top_k=8,
        )

        ev = artifact["evaluation"]
        test_summary = ev["test_summary"]

        return {
            "symbol": canon,
            "horizon_trading_days": horizon,
            "prediction_date": prediction_date.strftime("%Y-%m-%d"),
            "target_date": target_date,
            "base_price": round(base_price, 2),
            "predicted_price": round(predicted_price, 2),
            "prediction_interval_90": {
                "lower_price": round(max(0.01, lower_price), 2),
                "upper_price": round(upper_price, 2),
                "residual_std_pct": round(resid_std * 100.0, 2),
                "calibrated_on": test_summary.get("interval_calibrated_on", "validation_split"),
                "empirical_test_coverage_pct": test_summary.get("empirical_coverage_90_pct"),
            },
            "expected_return_pct": round(expected_return * 100.0, 2),
            "predicted_annualized_volatility_pct": round(predicted_vol * 100.0, 2),
            "predicted_direction": direction,
            "probability_up": round(prob_up, 4),
            "confidence": round(confidence, 4),
            "outlook": outlook,
            "model_version": ev["model_version"],
            "selected_classifier": ev["selected_classifier"],
            "selected_regressor": ev["selected_regressor"],
            "backtest": {
                "method": "Chronological Train/Val/Test (70/15/15) + 5-fold Walk-Forward CV (gap=horizon)",
                "directional_accuracy": test_summary["directional_accuracy"],
                "baseline_accuracy": test_summary["baseline_majority_accuracy"],
                "skill_vs_baseline_pct": test_summary["skill_vs_baseline_pct"],
                "precision": test_summary["precision"],
                "recall": test_summary["recall"],
                "f1_score": test_summary["f1_score"],
                "roc_auc": test_summary["roc_auc"],
                "confusion_matrix": test_summary["confusion_matrix"],
                "mae": test_summary["mae"],
                "rmse": test_summary["rmse"],
                "mape_pct": test_summary["mape_pct"],
                "naive_mae": test_summary["naive_mae"],
                "skill_vs_naive_mae_pct": test_summary["skill_vs_naive_mae_pct"],
                "n_samples": ev["split_sizes"]["test"],
            },
            "local_explanation": local_explanation,
            "limitations": MODEL_LIMITATIONS,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def get_evaluation_report(self) -> Dict:
        if REPORT_PATH.exists():
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        return {"models": {}, "aggregate": {}}

    def get_symbol_explainability(self, symbol: str, horizon: int = 5) -> Dict:
        canon = self._repo.canonical_symbol(symbol)
        artifact = self._load_artifact(canon, horizon)
        if artifact is None:
            raise FileNotFoundError(f"No model artifact for {canon} (horizon={horizon})")
        ev = artifact["evaluation"]
        forecast = self.predict(canon, horizon=horizon)
        return {
            "symbol": canon,
            "horizon_trading_days": horizon,
            "model_version": ev["model_version"],
            "selected_classifier": ev["selected_classifier"],
            "selected_regressor": ev["selected_regressor"],
            "local_explanation": forecast["local_explanation"],
            "global_importance": ev["explainability"],
            "test_summary": ev["test_summary"],
            "limitations": MODEL_LIMITATIONS,
        }


inference_engine = InferenceEngine()
