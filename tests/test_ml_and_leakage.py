"""Tests for causal feature engineering, data leakage prevention, ML splits, and explainability."""

import numpy as np
import pandas as pd

from ml.baselines import MajorityClassBaseline, MomentumPersistenceBaseline, RandomWalkReturnBaseline
from ml.features import FEATURE_COLUMNS, build_targets, engineer_features
from ml.inference import inference_engine
from ml.trainer import chronological_split, train_symbol_horizon


def _synthetic_ohlcv(n: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=n)
    rets = rng.normal(0.0005, 0.015, size=n)
    close = 1000.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close * (1 + rng.normal(0, 0.002, size=n)),
            "High": close * (1 + np.abs(rng.normal(0.004, 0.003, size=n))),
            "Low": close * (1 - np.abs(rng.normal(0.004, 0.003, size=n))),
            "Close": close,
            "Volume": rng.integers(100_000, 1_000_000, size=n),
        }
    )


def test_zero_future_data_leakage_in_features():
    """Altering future prices after index T must not change any feature at index <= T."""
    df_orig = _synthetic_ohlcv(260)
    df_perturbed = df_orig.copy()
    cutoff = 200
    df_perturbed.loc[cutoff + 1 :, "Close"] *= 3.5
    df_perturbed.loc[cutoff + 1 :, "High"] *= 3.5
    df_perturbed.loc[cutoff + 1 :, "Low"] *= 3.5
    df_perturbed.loc[cutoff + 1 :, "Volume"] *= 10

    f_orig = engineer_features(df_orig)[FEATURE_COLUMNS].iloc[: cutoff + 1]
    f_pert = engineer_features(df_perturbed)[FEATURE_COLUMNS].iloc[: cutoff + 1]
    pd.testing.assert_frame_equal(f_orig, f_pert)


def test_chronological_split_enforces_leakage_gap():
    tr, val, te = chronological_split(n_rows=500, horizon=5)
    assert tr.stop + 5 == val.start
    assert val.stop + 5 == te.start
    assert tr.stop < val.start < val.stop < te.start < te.stop


def test_baselines_behave_deterministically():
    X = np.array([[0.02, 1.0], [-0.01, 2.0], [0.03, 3.0]])
    y = np.array([1, 0, 1])

    maj = MajorityClassBaseline().fit(X, y)
    assert list(maj.predict(X)) == [1, 1, 1]

    mom = MomentumPersistenceBaseline().fit(X, y)
    assert list(mom.predict(X)) == [1, 0, 1]

    rw = RandomWalkReturnBaseline().fit(X, np.array([0.01, -0.02, 0.03]))
    assert np.allclose(rw.predict(X), 0.0)


def test_end_to_end_training_and_explainability_on_synthetic_series():
    df = _synthetic_ohlcv(380)
    summary = train_symbol_horizon("SYNTH", df, horizon=5, save_artifact=False)
    ts = summary["test_summary"]
    assert 0.0 <= ts["directional_accuracy"] <= 1.0
    assert 0.0 <= ts["roc_auc"] <= 1.0
    assert len(ts["confusion_matrix"]) == 2
    assert ts["mae"] >= 0.0
    assert "baseline_majority" in summary["test_metrics_all_models"]["classifiers"]
    assert "baseline_random_walk" in summary["test_metrics_all_models"]["regressors"]
    assert len(summary["explainability"]["classifier_global_importance"]["features"]) == len(FEATURE_COLUMNS)
    assert "regime_breakdown" in summary["explainability"]["error_analysis"]
    assert ts["interval_calibrated_on"] == "validation_split"
    assert 0.0 <= ts["empirical_coverage_90_pct"] <= 100.0


def test_targets_excluded_from_feature_columns():
    df = build_targets(engineer_features(_synthetic_ohlcv(120)), horizon=5)
    for target_col in ("future_close", "target_return", "target_up", "target_volatility"):
        assert target_col in df.columns
        assert target_col not in FEATURE_COLUMNS


def test_pretrained_inference_and_explainability():
    pred = inference_engine.predict("TCS", horizon=5)
    assert pred["symbol"] == "TCS"
    assert pred["outlook"] in {"Bullish", "Neutral", "Bearish"}
    assert pred["prediction_interval_90"]["lower_price"] <= pred["prediction_interval_90"]["upper_price"]
    assert len(pred["local_explanation"]["top_drivers"]) > 0
