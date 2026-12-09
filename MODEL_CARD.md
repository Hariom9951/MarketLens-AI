# Model Card — MarketLens AI Short-Horizon Forecasting Models

**Model Schema Version:** `3.0`  
**Owner / Extended by:** Hariom  
**Task Type:** Educational short-horizon (1-day and 5-day) equity/index direction classification, return regression, and volatility estimation.

---

## 1. Intended Use & Scope
- **Intended Use:** Academic, educational, and portfolio demonstration of leakage-free time-series ML engineering, walk-forward validation, and model explainability.
- **Out-of-Scope / Prohibited Use:** Real-money trading, automated brokerage execution, or personalized financial advice.

---

## 2. Features & Data Splits
- **23 Strictly Causal Features (`ml/features.py`):**
  - Lagged returns: `ret_1`, `ret_2`, `ret_3`, `ret_5`, `ret_10`, `ret_20`
  - Moving average ratios: `close_sma10`, `close_sma20`, `close_sma50`, `close_ema12`, `close_ema26`, `sma10_sma50`
  - Momentum & oscillators: `rsi_14_norm`, `macd_hist_norm`, `momentum_10`, `roc_5`
  - Volatility & bands: `bb_pct`, `bb_width`, `atr_norm`, `vol_10`, `vol_20`
  - Volume dynamics: `volume_z_20`, `volume_chg_5`
- **Chronological Split Protocol (`ml/trainer.py`):**
  - 70% Train / 15% Validation / 15% Held-Out Test, strictly separated by `gap = horizon` trading days to eliminate multi-day target overlap leakage.
  - 5-fold expanding `TimeSeriesSplit(gap=horizon)` inside Train+Validation for model selection.
  - 90% residual uncertainty intervals (`±1.645 * val_residual_std`) calibrated strictly on the **Validation split** (zero test-set leakage).
  - Reproducible random seed: `42`.

---

## 3. Candidate Models & Baselines
- **Classifiers:** `LogisticRegression` (`C=0.5`, `C=0.1`), `RandomForestClassifier`, `HistGradientBoostingClassifier` (plus optional `XGBoost` / `LightGBM` via `--include-optional` in offline training), benchmarked against `MajorityClassBaseline` and `MomentumPersistenceBaseline`.
- **Regressors:** `LinearRegression`, `Ridge` (`alpha=10`, `alpha=50`), `RandomForestRegressor`, `HistGradientBoostingRegressor`, benchmarked against `RandomWalkReturnBaseline` (0% expected return).
- **Volatility:** `HistGradientBoostingRegressor` predicting forward annualized realized volatility.

---

## 4. Genuine Held-Out Chronological Test Results (`models/evaluation_report.json`)

**Aggregate across 42 trained models (21 instruments × 1-day & 5-day horizons):**
- **Mean Held-Out Test Directional Accuracy:** `50.87%`
- **Mean Majority-Class Baseline Accuracy:** `51.59%`
- **Mean Price MAE Skill vs Zero-Return Random Walk:** `-1.12%`
- **Mean Empirical 90% Interval Test Coverage (validation-calibrated `±1.645σ`):** `83.07%` (reflects fat-tailed equity return distributions and volatility clustering relative to a normal validation band)

> **Key Finding:** Consistent with weak-form market efficiency, public daily OHLCV technical features alone carry a low predictive signal-to-noise ratio and do **not** reliably beat naive baselines across equities. Some assets show modest out-of-sample skill while others underperform the majority baseline, underscoring why naive baseline benchmarking and validation-calibrated uncertainty bands are mandatory.

### Selected Per-Asset Results (Held-Out Chronological Test Split)

| Symbol | 1d Classifier | 1d Acc (Base) | 1d ROC-AUC | 1d MAE (Naive) | 5d Classifier | 5d Acc (Base) | 5d ROC-AUC | 5d MAE (Naive) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `NIFTY50` | `hist_gradient_boosting` | 51.4% (51.4%) | 0.521 | 164.52 (168.16) | `random_forest` | 47.4% (48.0%) | 0.561 | 390.22 (381.86) |
| `SENSEX` | `random_forest` | 54.2% (51.4%) | 0.541 | 551.43 (562.82) | `hist_gradient_boosting` | 51.7% (49.4%) | 0.551 | 1250.54 (1264.38) |
| `SP500` | `random_forest` | 50.0% (51.1%) | 0.514 | 52.65 (52.91) | `logistic_regression_c01` | 53.7% (53.7%) | 0.426 | 118.83 (116.37) |
| `BAJFINANCE` | `logistic_regression_c01` | 60.5% (52.0%) | 0.621 | 15.03 (15.17) | `hist_gradient_boosting` | 59.0% (51.5%) | 0.652 | 32.84 (32.75) |
| `SUNPHARMA` | `hist_gradient_boosting` | 48.6% (49.2%) | 0.540 | 17.24 (17.28) | `random_forest` | 59.5% (51.5%) | 0.615 | 36.91 (37.31) |
| `RELIANCE` | `logistic_regression_c05` | 52.0% (48.6%) | 0.552 | 14.64 (14.47) | `random_forest` | 52.0% (48.0%) | 0.611 | 33.67 (33.81) |
| `TCS` | `hist_gradient_boosting` | 53.7% (53.7%) | 0.541 | 35.98 (36.02) | `logistic_regression_c05` | 45.1% (55.5%) | 0.419 | 82.92 (82.31) |
| `INFY` | `random_forest` | 44.6% (55.4%) | 0.437 | 19.04 (19.14) | `logistic_regression_c05` | 50.3% (50.3%) | 0.529 | 42.71 (42.02) |
| `AAPL` | `hist_gradient_boosting` | 52.2% (53.9%) | 0.514 | 3.75 (3.72) | `random_forest` | 51.4% (66.9%) | 0.442 | 8.33 (8.37) |
| `MSFT` | `hist_gradient_boosting` | 50.0% (51.1%) | 0.497 | 7.17 (7.12) | `hist_gradient_boosting` | 52.0% (52.0%) | 0.493 | 16.52 (16.25) |

---

## 5. Known Limitations
1. Price- and volume-only technical features cannot anticipate earnings surprises, macro announcements, or geopolitical shocks.
2. Point forecasts and 90% residual intervals assume future residual variance resembles the recent test window, which fails during volatility spikes.
3. Full candidate breakdown for all 21 instruments (including `HINDUNILVR` 5d at 35.8% and `KOTAKBANK` 5d at 41.0%) is inspectable live on the **Model Comparison** page and in `models/evaluation_report.json`.
