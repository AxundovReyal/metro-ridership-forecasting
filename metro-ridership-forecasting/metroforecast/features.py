"""Feature engineering and time-based splits.

Forecasting task: at midnight (00:00) of every day, forecast the next 24 hourly values for each
station. Every feature for an hour in day d is therefore built only from data available before
00:00 of day d: all lags are >= 24 hours, and rolling windows are computed on the 24-hour-shifted
series. ``tests/test_pipeline.py`` checks this property explicitly.
"""
from __future__ import annotations

import holidays as hol
import numpy as np
import pandas as pd

LAGS = [24, 48, 168, 336]
WEATHER_COLS = ["temp", "precip", "snow"]


def calendar_features(ts: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    ts = pd.DatetimeIndex(ts)
    years = range(ts.year.min() - 1, ts.year.max() + 2)
    ny_hol = hol.US(state="NY", years=years)
    dates = ts.normalize()
    is_hol = np.array([d in ny_hol for d in ts.date])
    nxt = np.array([(d + pd.Timedelta(days=1)).date() in ny_hol for d in dates])
    prv = np.array([(d - pd.Timedelta(days=1)).date() in ny_hol for d in dates])
    return pd.DataFrame({
        "hour": ts.hour, "dow": ts.dayofweek, "month": ts.month,
        "is_weekend": (ts.dayofweek >= 5).astype(int),
        "is_holiday": is_hol.astype(int),
        "day_before_holiday": nxt.astype(int), "day_after_holiday": prv.astype(int),
        "hour_sin": np.sin(2 * np.pi * ts.hour / 24), "hour_cos": np.cos(2 * np.pi * ts.hour / 24),
        "dow_sin": np.sin(2 * np.pi * ts.dayofweek / 7), "dow_cos": np.cos(2 * np.pi * ts.dayofweek / 7),
    }, index=range(len(ts)))


def build_features(df: pd.DataFrame, weather: pd.DataFrame | None) -> pd.DataFrame:
    """Add calendar, lag, rolling and weather features to the long-format frame."""
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    cal = calendar_features(df["timestamp"])
    df = pd.concat([df, cal], axis=1)

    g = df.groupby("station_id")["y"]
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(24)
    sg = shifted.groupby(df["station_id"])
    df["roll_mean_24"] = sg.transform(lambda s: s.rolling(24, min_periods=24).mean())
    df["roll_mean_168"] = sg.transform(lambda s: s.rolling(168, min_periods=168).mean())
    # mean of the same hour over the previous 4 weeks
    df["same_hour_4w"] = pd.concat([g.shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1)

    if weather is not None:
        df = df.merge(weather, on="timestamp", how="left")
        df["precip"] = np.log1p(df["precip"].clip(lower=0))
        df["snow"] = np.log1p(df["snow"].clip(lower=0))
    else:
        for c in WEATHER_COLS:
            df[c] = 0.0
    return df


def split_dates(timestamps: pd.Series, val_days: int, test_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (val_start, test_start); both are midnights at the end of the series."""
    last_day = pd.Timestamp(timestamps.max()).normalize()
    test_start = last_day - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)
    return val_start, test_start
