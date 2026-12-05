"""Statistical baselines. Every serious forecasting study needs them: a model is only
interesting if it beats these."""
from __future__ import annotations

import pandas as pd


def _predict_from_col(df: pd.DataFrame, test_start: pd.Timestamp, col: str) -> pd.Series:
    test = df[df["timestamp"] >= test_start]
    return test[col].rename("pred")


def seasonal_naive_daily(df, val_start, test_start, cfg):
    """Tomorrow looks like today: y(t) = y(t - 24h)."""
    return _predict_from_col(df, test_start, "lag_24")


def seasonal_naive_weekly(df, val_start, test_start, cfg):
    """Same hour, same weekday last week: y(t) = y(t - 168h)."""
    return _predict_from_col(df, test_start, "lag_168")


def same_hour_4w_mean(df, val_start, test_start, cfg):
    """Average of the same hour on the same weekday over the last 4 weeks."""
    return _predict_from_col(df, test_start, "same_hour_4w")
