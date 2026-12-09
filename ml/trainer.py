"""
Offline ML training, chronological evaluation, model selection, and compact artifact export.

Pipeline per (symbol, horizon):
1. Build strictly causal features and forward targets.
2. Chronological split with `gap = horizon` between Train (70%), Validation (15%), Test (15%).
3. Expanding-window TimeSeriesSplit CV (5 folds, gap = horizon) on Train+Validation.
4. Train and evaluate classifiers, regressors, volatility models, and naive baselines.
5. Select best classifier (Validation+CV F1/Accuracy) and regressor (Validation+CV MAE).
6. Evaluate winners and ALL candidates on the held-out chronological Test set.
7. Compute global feature importance, permutation importance, optional offline SHAP, and error analysis.
8. Save compact `.joblib` runtime artifacts to `models/artifacts/` and JSON report to `models/evaluation_report.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.repository import MarketDataRepository  # noqa: E402
from ml.baselines import (  # noqa: E402
    MajorityClassBaseline,
    MomentumPersistenceBaseline,
    RandomWalkReturnBaseline,
)
from ml.explainability import (  # noqa: E402
    MODEL_LIMITATIONS,
    analyze_test_errors,
    compute_global_importance,
    try_precompute_shap,
)
from ml.features import FEATURE_COLUMNS, build_targets, engineer_features  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ml.trainer")

ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
REPORT_PATH = PROJECT_ROOT / "models" / "evaluation_report.json"
MODEL_SCHEMA_VERSION = "3.0"
RANDOM_SEED = 42


def _classifier_candidates(include_optional: bool = False) -> Dict[str, callable]:
    candidates = {
        "logistic_regression_c05": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)
        ),
        "logistic_regression_c01": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_SEED)
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=120, max_depth=5, min_samples_leaf=20, random_state=RANDOM_SEED, n_jobs=1
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
            max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=25, random_state=RANDOM_SEED
        ),
        "baseline_majority": lambda: MajorityClassBaseline(),
        "baseline_persistence": lambda: MomentumPersistenceBaseline(),
    }
    if include_optional:
        try:
            from xgboost import XGBClassifier

            candidates["xgboost"] = lambda: XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                n_jobs=1,
                eval_metric="logloss",
            )
        except ImportError:
            pass
        try:
            from lightgbm import LGBMClassifier

            candidates["lightgbm"] = lambda: LGBMClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                min_child_samples=25,
                random_state=RANDOM_SEED,
                n_jobs=1,
                verbose=-1,
            )
        except ImportError:
            pass
    return candidates


def _regressor_candidates(include_optional: bool = False) -> Dict[str, callable]:
    candidates = {
        "linear_regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "ridge_a10": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=RANDOM_SEED)),
        "ridge_a50": lambda: make_pipeline(StandardScaler(), Ridge(alpha=50.0, random_state=RANDOM_SEED)),
        "random_forest_reg": lambda: RandomForestRegressor(
            n_estimators=120, max_depth=5, min_samples_leaf=20, random_state=RANDOM_SEED, n_jobs=1
        ),
        "hist_gradient_boosting_reg": lambda: HistGradientBoostingRegressor(
            max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=25, random_state=RANDOM_SEED
        ),
        "baseline_random_walk": lambda: RandomWalkReturnBaseline(),
    }
    if include_optional:
        try:
            from xgboost import XGBRegressor

            candidates["xgboost_reg"] = lambda: XGBRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                n_jobs=1,
            )
        except ImportError:
            pass
        try:
            from lightgbm import LGBMRegressor

            candidates["lightgbm_reg"] = lambda: LGBMRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                min_child_samples=25,
                random_state=RANDOM_SEED,
                n_jobs=1,
                verbose=-1,
            )
        except ImportError:
            pass
    return candidates


def chronological_split(
    n_rows: int,
    horizon: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[slice, slice, slice]:
    """Chronological Train / Val / Test slices separated by `gap = horizon` rows to avoid label leakage."""
    train_end = int(n_rows * train_frac)
    val_start = train_end + horizon
    val_end = int(n_rows * (train_frac + val_frac))
    test_start = val_end + horizon
    if val_end - val_start < 40 or n_rows - test_start < 40:
        raise ValueError(f"Insufficient rows ({n_rows}) for chronological split with horizon={horizon}")
    return slice(0, train_end), slice(val_start, val_end), slice(test_start, n_rows)


def _eval_classifier(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    except ValueError:
        auc = 0.5
    return {
        "directional_accuracy": round(float((y_pred == y_true).mean()), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "n_samples": int(len(y_true)),
    }


def _eval_regressor(base_price: np.ndarray, true_price: np.ndarray, pred_return: np.ndarray) -> Dict:
    pred_price = base_price * (1.0 + pred_return)
    mae = float(mean_absolute_error(true_price, pred_price))
    rmse = float(np.sqrt(mean_squared_error(true_price, pred_price)))
    mape = float(np.mean(np.abs((true_price - pred_price) / np.where(true_price == 0, 1.0, true_price))) * 100.0)
    naive_mae = float(mean_absolute_error(true_price, base_price))
    naive_rmse = float(np.sqrt(mean_squared_error(true_price, base_price)))
    skill = ((naive_mae - mae) / naive_mae * 100.0) if naive_mae > 0 else 0.0
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape_pct": round(mape, 3),
        "naive_mae": round(naive_mae, 3),
        "naive_rmse": round(naive_rmse, 3),
        "skill_vs_naive_mae_pct": round(skill, 2),
        "n_samples": int(len(true_price)),
    }


def _walk_forward_cv(X: np.ndarray, y_cls: np.ndarray, y_reg: np.ndarray, base: np.ndarray, actual_p: np.ndarray, horizon: int) -> Dict:
    splitter = TimeSeriesSplit(n_splits=5, gap=horizon)
    cls_cv, reg_cv = {}, {}
    for name, factory in _classifier_candidates().items():
        preds, probs, truth = [], [], []
        for tr, te in splitter.split(X):
            m = factory().fit(X[tr], y_cls[tr])
            preds.extend(m.predict(X[te]))
            probs.extend(m.predict_proba(X[te])[:, 1])
            truth.extend(y_cls[te])
        cls_cv[name] = _eval_classifier(np.array(truth), np.array(preds), np.array(probs))

    for name, factory in _regressor_candidates().items():
        pred_r, true_p, base_p = [], [], []
        for tr, te in splitter.split(X):
            m = factory().fit(X[tr], y_reg[tr])
            pred_r.extend(m.predict(X[te]))
            true_p.extend(actual_p[te])
            base_p.extend(base[te])
        reg_cv[name] = _eval_regressor(np.array(base_p), np.array(true_p), np.array(pred_r))
    return {"classifiers": cls_cv, "regressors": reg_cv}


def train_symbol_horizon(symbol: str, df: pd.DataFrame, horizon: int = 5, save_artifact: bool = True) -> Dict:
    """Run full chronological ML pipeline for one symbol and horizon."""
    featured = build_targets(engineer_features(df), horizon=horizon)
    labelled = featured.dropna(subset=FEATURE_COLUMNS + ["future_close", "target_volatility"]).reset_index(drop=True)

    tr_sl, val_sl, te_sl = chronological_split(len(labelled), horizon=horizon)
    tr_val_end = val_sl.stop

    X = labelled[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_cls = labelled["target_up"].to_numpy(dtype=int)
    y_reg = labelled["target_return"].to_numpy(dtype=float)
    y_vol = labelled["target_volatility"].to_numpy(dtype=float)
    base_close = labelled["Close"].to_numpy(dtype=float)
    actual_price = labelled["future_close"].to_numpy(dtype=float)

    # 1. Walk-forward CV inside Train+Validation (never touches held-out Test!)
    cv_metrics = _walk_forward_cv(
        X[:tr_val_end],
        y_cls[:tr_val_end],
        y_reg[:tr_val_end],
        base_close[:tr_val_end],
        actual_price[:tr_val_end],
        horizon=horizon,
    )

    # 2. Fit all candidates on Train and evaluate on Validation + Test
    cls_candidates = _classifier_candidates()
    reg_candidates = _regressor_candidates()

    cls_test_metrics = {}
    cls_val_metrics = {}
    for name, factory in cls_candidates.items():
        m = factory().fit(X[tr_sl], y_cls[tr_sl])
        cls_val_metrics[name] = _eval_classifier(y_cls[val_sl], m.predict(X[val_sl]), m.predict_proba(X[val_sl])[:, 1])
        m_tv = factory().fit(X[:tr_val_end], y_cls[:tr_val_end])
        cls_test_metrics[name] = _eval_classifier(
            y_cls[te_sl], m_tv.predict(X[te_sl]), m_tv.predict_proba(X[te_sl])[:, 1]
        )

    reg_test_metrics = {}
    reg_val_metrics = {}
    for name, factory in reg_candidates.items():
        m = factory().fit(X[tr_sl], y_reg[tr_sl])
        reg_val_metrics[name] = _eval_regressor(base_close[val_sl], actual_price[val_sl], m.predict(X[val_sl]))
        m_tv = factory().fit(X[:tr_val_end], y_reg[:tr_val_end])
        reg_test_metrics[name] = _eval_regressor(base_close[te_sl], actual_price[te_sl], m_tv.predict(X[te_sl]))

    # Select best non-baseline models using Walk-Forward CV + Validation balanced score
    non_base_cls = [k for k in cls_candidates if not k.startswith("baseline_")]
    best_cls_name = max(
        non_base_cls,
        key=lambda k: (
            0.5 * cv_metrics["classifiers"][k]["directional_accuracy"]
            + 0.5 * cls_val_metrics[k]["directional_accuracy"],
            cv_metrics["classifiers"][k]["f1_score"],
        ),
    )

    non_base_reg = [k for k in reg_candidates if not k.startswith("baseline_")]
    best_reg_name = min(
        non_base_reg,
        key=lambda k: 0.5 * cv_metrics["regressors"][k]["mae"] + 0.5 * reg_val_metrics[k]["mae"],
    )

    # Fit winning models on Train for validation-only calibration & explainability (no test-set leakage!)
    cls_val_model = cls_candidates[best_cls_name]().fit(X[tr_sl], y_cls[tr_sl])
    reg_val_model = reg_candidates[best_reg_name]().fit(X[tr_sl], y_reg[tr_sl])
    val_pred_ret = reg_val_model.predict(X[val_sl])
    # Calibrate residual standard deviation strictly on Validation split (never on Test!)
    return_residual_std = float(np.std(y_reg[val_sl] - val_pred_ret))

    # Explainability on chronological Validation split (out-of-sample, zero test leakage)
    global_cls_imp = compute_global_importance(
        cls_val_model, X[val_sl], y_cls[val_sl], FEATURE_COLUMNS, scoring="accuracy", random_state=RANDOM_SEED
    )
    global_reg_imp = compute_global_importance(
        reg_val_model,
        X[val_sl],
        y_reg[val_sl],
        FEATURE_COLUMNS,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_SEED,
    )
    shap_cls = try_precompute_shap(cls_val_model, X[val_sl], FEATURE_COLUMNS)

    # Fit winning models on Train+Val strictly for held-out Test evaluation
    cls_eval_model = cls_candidates[best_cls_name]().fit(X[:tr_val_end], y_cls[:tr_val_end])
    reg_eval_model = reg_candidates[best_reg_name]().fit(X[:tr_val_end], y_reg[:tr_val_end])

    # Volatility model
    vol_model = HistGradientBoostingRegressor(
        max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, random_state=RANDOM_SEED
    ).fit(X[:tr_val_end], y_vol[:tr_val_end])
    vol_pred_test = np.clip(vol_model.predict(X[te_sl]), 0.01, 2.0)
    vol_mae = round(float(mean_absolute_error(y_vol[te_sl], vol_pred_test)), 4)
    vol_rmse = round(float(np.sqrt(mean_squared_error(y_vol[te_sl], vol_pred_test))), 4)

    test_pred_ret = reg_eval_model.predict(X[te_sl])
    test_pred_price = base_close[te_sl] * (1.0 + test_pred_ret)
    test_pred_dir = cls_eval_model.predict(X[te_sl])

    # Empirical 90% uncertainty interval coverage on held-out Test split using validation-calibrated std
    half_width = 1.645 * return_residual_std
    empirical_coverage_90 = float(
        np.mean((y_reg[te_sl] >= test_pred_ret - half_width) & (y_reg[te_sl] <= test_pred_ret + half_width))
    )

    error_analysis = analyze_test_errors(
        dates=labelled["Date"].iloc[te_sl],
        y_true_price=actual_price[te_sl],
        y_pred_price=test_pred_price,
        y_true_dir=y_cls[te_sl],
        y_pred_dir=test_pred_dir,
        vol_20=labelled["vol_20"].iloc[te_sl].to_numpy(dtype=float),
    )

    # Final refit on all available labelled rows for forward inference
    prod_classifier = cls_candidates[best_cls_name]().fit(X, y_cls)
    prod_regressor = reg_candidates[best_reg_name]().fit(X, y_reg)
    prod_vol_model = HistGradientBoostingRegressor(
        max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=25, random_state=RANDOM_SEED
    ).fit(X, y_vol)

    data_fp = hashlib.sha1(
        f"{symbol}|{len(df)}|{df['Date'].iloc[-1]}|{df['Close'].iloc[-1]:.4f}".encode()
    ).hexdigest()[:10]
    model_version = f"{best_cls_name}+{best_reg_name}-h{horizon}-v{MODEL_SCHEMA_VERSION}-{data_fp}"

    baseline_test_acc = cls_test_metrics["baseline_majority"]["directional_accuracy"]
    winner_test_cls = cls_test_metrics[best_cls_name]
    winner_test_reg = reg_test_metrics[best_reg_name]

    summary = {
        "symbol": symbol,
        "horizon_trading_days": horizon,
        "model_version": model_version,
        "selected_classifier": best_cls_name,
        "selected_regressor": best_reg_name,
        "split_sizes": {
            "train": int(tr_sl.stop - tr_sl.start),
            "validation": int(val_sl.stop - val_sl.start),
            "test": int(te_sl.stop - te_sl.start),
            "leakage_gap_days": horizon,
            "train_end_date": labelled["Date"].iloc[tr_sl.stop - 1].strftime("%Y-%m-%d"),
            "test_start_date": labelled["Date"].iloc[te_sl.start].strftime("%Y-%m-%d"),
            "test_end_date": labelled["Date"].iloc[te_sl.stop - 1].strftime("%Y-%m-%d"),
        },
        "test_summary": {
            "directional_accuracy": winner_test_cls["directional_accuracy"],
            "baseline_majority_accuracy": baseline_test_acc,
            "skill_vs_baseline_pct": round((winner_test_cls["directional_accuracy"] - baseline_test_acc) * 100.0, 2),
            "precision": winner_test_cls["precision"],
            "recall": winner_test_cls["recall"],
            "f1_score": winner_test_cls["f1_score"],
            "roc_auc": winner_test_cls["roc_auc"],
            "confusion_matrix": winner_test_cls["confusion_matrix"],
            "mae": winner_test_reg["mae"],
            "rmse": winner_test_reg["rmse"],
            "mape_pct": winner_test_reg["mape_pct"],
            "naive_mae": winner_test_reg["naive_mae"],
            "skill_vs_naive_mae_pct": winner_test_reg["skill_vs_naive_mae_pct"],
            "volatility_mae": vol_mae,
            "volatility_rmse": vol_rmse,
            "interval_calibrated_on": "validation_split",
            "val_residual_std_pct": round(return_residual_std * 100.0, 3),
            "empirical_coverage_90_pct": round(empirical_coverage_90 * 100.0, 2),
        },
        "walk_forward_cv": cv_metrics,
        "validation_metrics": {"classifiers": cls_val_metrics, "regressors": reg_val_metrics},
        "test_metrics_all_models": {"classifiers": cls_test_metrics, "regressors": reg_test_metrics},
        "explainability": {
            "classifier_global_importance": global_cls_imp,
            "regressor_global_importance": global_reg_imp,
            "shap_summary": shap_cls,
            "error_analysis": error_analysis,
            "limitations": MODEL_LIMITATIONS,
        },
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if save_artifact:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        artifact = {
            "symbol": symbol,
            "horizon": horizon,
            "model_version": model_version,
            "feature_columns": FEATURE_COLUMNS,
            "feature_median": np.nanmedian(X, axis=0).astype(float),
            "classifier": prod_classifier,
            "regressor": prod_regressor,
            "volatility_model": prod_vol_model,
            "return_residual_std": return_residual_std,
            "evaluation": summary,
        }
        artifact_path = ARTIFACTS_DIR / f"{symbol}_h{horizon}.joblib"
        joblib.dump(artifact, artifact_path, compress=3)
        logger.info(
            "Saved %s (%.1f KB) | test_acc=%.3f vs base=%.3f | test_mae=%.2f vs naive=%.2f",
            artifact_path.name,
            artifact_path.stat().st_size / 1024,
            winner_test_cls["directional_accuracy"],
            baseline_test_acc,
            winner_test_reg["mae"],
            winner_test_reg["naive_mae"],
        )

    return summary


def train_all(symbols: List[str] = None, horizons: List[int] = None) -> Dict:
    repo = MarketDataRepository()
    available = [row["symbol"] for row in repo.list_instruments()]
    wanted = symbols or available
    horizons = horizons or [1, 5]

    report = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": RANDOM_SEED,
        "horizons": horizons,
        "models": {},
        "aggregate": {},
    }

    all_acc, all_base, all_skill_mae, all_cov = [], [], [], []
    for sym in wanted:
        df = repo.get_prices(sym)
        if df is None or len(df) < 250:
            logger.warning("Skipping %s: insufficient price history", sym)
            continue
        report["models"][sym] = {}
        for h in horizons:
            try:
                res = train_symbol_horizon(sym, df, horizon=h, save_artifact=True)
                report["models"][sym][str(h)] = res
                ts = res["test_summary"]
                all_acc.append(ts["directional_accuracy"])
                all_base.append(ts["baseline_majority_accuracy"])
                all_skill_mae.append(ts["skill_vs_naive_mae_pct"])
                all_cov.append(ts["empirical_coverage_90_pct"])
            except Exception as exc:
                logger.exception("Failed training %s h=%d: %s", sym, h, exc)

    if all_acc:
        report["aggregate"] = {
            "total_models_trained": len(all_acc),
            "mean_test_directional_accuracy": round(float(np.mean(all_acc)), 4),
            "mean_baseline_majority_accuracy": round(float(np.mean(all_base)), 4),
            "mean_skill_vs_naive_mae_pct": round(float(np.mean(all_skill_mae)), 2),
            "mean_empirical_coverage_90_pct": round(float(np.mean(all_cov)), 2),
        }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote evaluation report to %s", REPORT_PATH)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline MarketLens AI ML training pipeline.")
    parser.add_argument("--symbols", nargs="*", help="Specific symbols to train (default: all in DB)")
    parser.add_argument("--horizons", nargs="*", type=int, default=[1, 5], help="Prediction horizons")
    args = parser.parse_args()
    train_all(symbols=args.symbols, horizons=args.horizons)
