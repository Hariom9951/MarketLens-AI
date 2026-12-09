"""
Strictly causal financial feature engineering and target construction.

Every feature at row index `t` uses only OHLCV observations from timestamps <= `t`.
Forward targets use `.shift(-horizon)` and are strictly excluded from `FEATURE_COLUMNS`.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from analytics.indicators import compute_indicator_frame

FEATURE_COLUMNS: List[str] = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "close_sma10",
    "close_sma20",
    "close_sma50",
    "close_ema12",
    "close_ema26",
    "sma10_sma50",
    "rsi_14_norm",
    "macd_hist_norm",
    "bb_pct",
    "bb_width",
    "atr_norm",
    "vol_10",
    "vol_20",
    "momentum_10",
    "roc_5",
    "volume_z_20",
    "volume_chg_5",
]

FEATURE_LABELS: Dict[str, str] = {
    "ret_1": "1-Day Return",
    "ret_2": "2-Day Return",
    "ret_3": "3-Day Return",
    "ret_5": "5-Day Return",
    "ret_10": "10-Day Return",
    "ret_20": "20-Day Return",
    "close_sma10": "Price vs SMA(10)",
    "close_sma20": "Price vs SMA(20)",
    "close_sma50": "Price vs SMA(50)",
    "close_ema12": "Price vs EMA(12)",
    "close_ema26": "Price vs EMA(26)",
    "sma10_sma50": "SMA(10) vs SMA(50) Trend",
    "rsi_14_norm": "RSI(14) Normalized",
    "macd_hist_norm": "MACD Histogram / Price",
    "bb_pct": "Bollinger Band %B",
    "bb_width": "Bollinger Band Width",
    "atr_norm": "ATR(14) / Price",
    "vol_10": "10-Day Realized Volatility",
    "vol_20": "20-Day Realized Volatility",
    "momentum_10": "10-Day Price Momentum",
    "roc_5": "5-Day Rate of Change",
    "volume_z_20": "20-Day Volume Z-Score",
    "volume_chg_5": "5-Day Volume Ratio",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal features from an ascending OHLCV DataFrame."""
    f = compute_indicator_frame(df)
    close = f["Close"].astype(float)
    volume = f["Volume"].astype(float)

    for n in (1, 2, 3, 5, 10, 20):
        f[f"ret_{n}"] = close.pct_change(n)

    f["close_sma10"] = close / f["SMA_10"].replace(0, np.nan) - 1.0
    f["close_sma20"] = close / f["SMA_20"].replace(0, np.nan) - 1.0
    f["close_sma50"] = close / f["SMA_50"].replace(0, np.nan) - 1.0
    f["close_ema12"] = close / f["EMA_12"].replace(0, np.nan) - 1.0
    f["close_ema26"] = close / f["EMA_26"].replace(0, np.nan) - 1.0
    f["sma10_sma50"] = f["SMA_10"] / f["SMA_50"].replace(0, np.nan) - 1.0

    f["rsi_14_norm"] = f["RSI_14"] / 100.0
    f["macd_hist_norm"] = f["MACD_hist"] / close.replace(0, np.nan)

    bb_span = (f["BB_upper"] - f["BB_lower"]).replace(0, np.nan)
    f["bb_pct"] = (close - f["BB_lower"]) / bb_span
    f["bb_width"] = bb_span / f["BB_mid"].replace(0, np.nan)
    f["atr_norm"] = f["ATR_14"] / close.replace(0, np.nan)

    daily = close.pct_change()
    f["vol_10"] = daily.rolling(10).std()
    f["vol_20"] = daily.rolling(20).std()
    f["momentum_10"] = close - close.shift(10)
    f["roc_5"] = close / close.shift(5).replace(0, np.nan) - 1.0

    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std().replace(0, np.nan)
    f["volume_z_20"] = ((volume - vol_mean) / vol_std).fillna(0.0).clip(-5.0, 5.0)
    vol_ma5 = volume.rolling(5).mean().replace(0, np.nan)
    f["volume_chg_5"] = ((volume / vol_ma5) - 1.0).fillna(0.0).clip(-3.0, 5.0)

    return f.replace([np.inf, -np.inf], np.nan)


def build_targets(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Attach forward targets for offline training/evaluation ONLY."""
    out = frame.copy()
    close = out["Close"].astype(float)
    out["future_close"] = close.shift(-horizon)
    out["target_return"] = out["future_close"] / close - 1.0
    out["target_up"] = (out["target_return"] > 0.0).astype(int)

    daily_ret = close.pct_change()
    # Forward realized volatility over the next `horizon` trading days (annualized)
    if horizon > 1:
        fwd_vol = daily_ret.rolling(horizon).std().shift(-horizon) * np.sqrt(252.0)
    else:
        fwd_vol = daily_ret.abs().shift(-1) * np.sqrt(252.0)
    out["target_volatility"] = fwd_vol
    return out
