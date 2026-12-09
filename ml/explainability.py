"""
Explainable AI (XAI) module for MarketLens AI.

Supports:
- Global feature importance (native weights/impurity + permutation importance)
- Local per-prediction feature attributions (linear exact decomposition, SHAP TreeExplainer
  when available offline, and lightweight perturbation sensitivity fallback at runtime)
- Historical error analysis across volatility regimes and worst-miss inspection
- Explicit model transparency & limitations documentation
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from ml.features import FEATURE_LABELS


def _extract_estimator(model):
    """Unwrap sklearn Pipeline if applicable."""
    if hasattr(model, "steps"):
        return model.steps[-1][1], model[:-1]
    return model, None


def compute_global_importance(
    model,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    feature_names: List[str],
    scoring: str = "accuracy",
    random_state: int = 42,
) -> Dict:
    """Compute both native model importance and chronological out-of-sample permutation importance."""
    estimator, _ = _extract_estimator(model)

    native_raw = np.zeros(len(feature_names), dtype=float)
    native_method = "none"
    if hasattr(estimator, "feature_importances_"):
        native_raw = np.asarray(estimator.feature_importances_, dtype=float)
        native_method = "tree_impurity"
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float).ravel()
        native_raw = np.abs(coef)
        native_method = "standardized_abs_coefficient"

    native_sum = float(native_raw.sum()) or 1.0
    native_norm = native_raw / native_sum

    perm_mean = np.zeros(len(feature_names), dtype=float)
    perm_std = np.zeros(len(feature_names), dtype=float)
    if len(X_eval) >= 20:
        perm = permutation_importance(
            model,
            X_eval,
            y_eval,
            n_repeats=8,
            random_state=random_state,
            scoring=scoring,
            n_jobs=1,
        )
        perm_mean = perm.importances_mean
        perm_std = perm.importances_std

    items = []
    for i, name in enumerate(feature_names):
        items.append(
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "native_importance": round(float(native_norm[i]), 5),
                "permutation_importance": round(float(perm_mean[i]), 5),
                "permutation_std": round(float(perm_std[i]), 5),
            }
        )

    items.sort(key=lambda r: (abs(r["permutation_importance"]), r["native_importance"]), reverse=True)
    return {
        "native_method": native_method,
        "scoring_metric": scoring,
        "features": items,
    }


def try_precompute_shap(model, X_sample: np.ndarray, feature_names: List[str]) -> Optional[Dict]:
    """Optionally compute compact SHAP summary during offline training if `shap` is installed."""
    try:
        import shap  # optional training dependency
    except ImportError:
        return None

    estimator, transformer = _extract_estimator(model)
    X_in = transformer.transform(X_sample) if transformer is not None else X_sample
    X_sub = X_in[: min(80, len(X_in))]

    try:
        if hasattr(estimator, "tree_") or hasattr(estimator, "estimators_") or "Boost" in type(estimator).__name__:
            explainer = shap.TreeExplainer(estimator)
            vals = explainer.shap_values(X_sub)
        elif hasattr(estimator, "coef_"):
            explainer = shap.LinearExplainer(estimator, X_sub)
            vals = explainer.shap_values(X_sub)
        else:
            return None

        if isinstance(vals, list):
            vals = vals[1] if len(vals) > 1 else vals[0]
        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
        mean_abs = np.mean(np.abs(arr), axis=0)
        total = float(mean_abs.sum()) or 1.0
        ranked = [
            {
                "feature": feature_names[i],
                "label": FEATURE_LABELS.get(feature_names[i], feature_names[i]),
                "mean_abs_shap": round(float(mean_abs[i]), 6),
                "share_pct": round(float(mean_abs[i] / total * 100), 2),
            }
            for i in range(len(feature_names))
        ]
        ranked.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
        return {"method": "shap_offline_precomputed", "sample_size": int(len(X_sub)), "top_features": ranked[:10]}
    except Exception:
        return None


def explain_single_prediction(
    classifier,
    regressor,
    x_row: np.ndarray,
    feature_names: List[str],
    feature_baseline: Optional[np.ndarray] = None,
    top_k: int = 8,
) -> Dict:
    """Compute local per-feature attributions for a single prediction without heavy runtime libs."""
    x_vec = np.asarray(x_row, dtype=float).reshape(1, -1)
    baseline = (
        np.asarray(feature_baseline, dtype=float).reshape(1, -1)
        if feature_baseline is not None
        else np.zeros_like(x_vec)
    )

    cls_est, cls_pipe = _extract_estimator(classifier)
    if hasattr(cls_est, "coef_") and cls_pipe is not None:
        x_scaled = cls_pipe.transform(x_vec).ravel()
        coef = np.asarray(cls_est.coef_, dtype=float).ravel()
        cls_contrib = x_scaled * coef
        cls_method = "exact_linear_log_odds"
    else:
        base_prob = float(classifier.predict_proba(x_vec)[0, 1])
        cls_contrib = np.zeros(len(feature_names), dtype=float)
        for i in range(len(feature_names)):
            perturbed = x_vec.copy()
            perturbed[0, i] = baseline[0, i]
            p_pert = float(classifier.predict_proba(perturbed)[0, 1])
            cls_contrib[i] = base_prob - p_pert
        cls_method = "baseline_perturbation_probability"

    reg_est, reg_pipe = _extract_estimator(regressor)
    if hasattr(reg_est, "coef_") and reg_pipe is not None:
        x_scaled_r = reg_pipe.transform(x_vec).ravel()
        coef_r = np.asarray(reg_est.coef_, dtype=float).ravel()
        reg_contrib = x_scaled_r * coef_r
        reg_method = "exact_linear_return"
    else:
        base_ret = float(regressor.predict(x_vec)[0])
        reg_contrib = np.zeros(len(feature_names), dtype=float)
        for i in range(len(feature_names)):
            perturbed = x_vec.copy()
            perturbed[0, i] = baseline[0, i]
            r_pert = float(regressor.predict(perturbed)[0])
            reg_contrib[i] = base_ret - r_pert
        reg_method = "baseline_perturbation_return"

    drivers = []
    for i, name in enumerate(feature_names):
        drivers.append(
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "feature_value": round(float(x_vec[0, i]), 5),
                "direction_contribution": round(float(cls_contrib[i]), 5),
                "return_contribution": round(float(reg_contrib[i]), 6),
                "impact": "bullish" if cls_contrib[i] > 0 else ("bearish" if cls_contrib[i] < 0 else "neutral"),
            }
        )
    drivers.sort(key=lambda d: abs(d["direction_contribution"]), reverse=True)
    return {
        "direction_method": cls_method,
        "return_method": reg_method,
        "top_drivers": drivers[:top_k],
    }


def analyze_test_errors(
    dates: pd.Series,
    y_true_price: np.ndarray,
    y_pred_price: np.ndarray,
    y_true_dir: np.ndarray,
    y_pred_dir: np.ndarray,
    vol_20: np.ndarray,
) -> Dict:
    """Inspect model errors across volatility regimes and identify largest historical misses."""
    abs_err = np.abs(y_true_price - y_pred_price)
    pct_err = np.abs((y_true_price - y_pred_price) / np.where(y_true_price == 0, 1.0, y_true_price)) * 100.0
    dir_hit = (y_true_dir == y_pred_dir).astype(float)

    med_vol = float(np.nanmedian(vol_20)) if len(vol_20) else 0.0
    low_mask = vol_20 <= med_vol
    high_mask = vol_20 > med_vol

    def _bucket(mask) -> Dict:
        n = int(np.sum(mask))
        if n == 0:
            return {"n_samples": 0, "mae": None, "mape_pct": None, "directional_accuracy": None}
        return {
            "n_samples": n,
            "mae": round(float(np.mean(abs_err[mask])), 2),
            "mape_pct": round(float(np.mean(pct_err[mask])), 2),
            "directional_accuracy": round(float(np.mean(dir_hit[mask])), 4),
        }

    worst_idx = np.argsort(-pct_err)[:5]
    worst_cases = []
    date_strs = pd.to_datetime(dates).dt.strftime("%Y-%m-%d").tolist()
    for idx in worst_idx:
        worst_cases.append(
            {
                "date": date_strs[int(idx)],
                "actual_price": round(float(y_true_price[idx]), 2),
                "predicted_price": round(float(y_pred_price[idx]), 2),
                "abs_error": round(float(abs_err[idx]), 2),
                "pct_error": round(float(pct_err[idx]), 2),
            }
        )

    return {
        "n_test_samples": int(len(y_true_price)),
        "residual_std_pct": round(float(np.std(((y_pred_price - y_true_price) / y_true_price) * 100.0)), 2)
        if len(y_true_price)
        else 0.0,
        "regime_breakdown": {
            "low_volatility": _bucket(low_mask),
            "high_volatility": _bucket(high_mask),
        },
        "largest_misses": worst_cases,
    }


MODEL_LIMITATIONS = [
    "Daily OHLCV technical indicators carry low signal-to-noise ratio in liquid equity markets (weak-form efficiency).",
    "Models do not observe earnings surprises, macro shocks, RBI/Fed announcements, or intraday order-book flows.",
    "Tree and linear models fitted on historical regimes can degrade rapidly during volatility spikes or structural shifts.",
    "Forecast intervals reflect historical test residuals, not guaranteed future price bounds.",
]
