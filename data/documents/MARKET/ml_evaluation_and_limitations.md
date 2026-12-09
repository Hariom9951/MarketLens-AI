---
title: Machine Learning Evaluation & Forecasting Limitations
source: MarketLens AI Methodology Note
doc_type: ml_methodology
---
Chronological Validation and Data Leakage: Financial time series must never be randomly shuffled during train-test splitting because future price regimes would leak into training folds. MarketLens AI enforces strict chronological Train (70%), Validation (15%), and Test (15%) splits separated by a gap equal to the forecast horizon, plus expanding-window walk-forward cross-validation.

Baseline Comparisons: Every forecasting model is benchmarked against naive baselines: Majority Class Accuracy for direction and Zero-Return Random Walk (current price persistence) for price MAE/RMSE. If a classifier's directional accuracy is near 50% or below the majority baseline, the technical signal is weak and unreliable.

Why Stock Prices Are Hard to Predict: Under weak-form market efficiency, public historical prices and simple technical indicators are rapidly priced in by market participants. Unexpected earnings surprises, macroeconomic policy shifts, geopolitical shocks, and liquidity flows cannot be inferred from OHLCV history alone. Forecasts in MarketLens AI are strictly experimental and educational.
