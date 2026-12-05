"""Forecast accuracy metrics and result tables."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(y, p):
    """Weighted absolute percentage error: sum|err| / sum|y|. Robust to zero-ridership night hours."""
    return float(np.sum(np.abs(y - p)) / max(np.sum(np.abs(y)), 1e-9) * 100)


def mase_scales(df: pd.DataFrame, val_start) -> pd.Series:
    """Per-station in-sample MAE of the weekly seasonal naive forecast (denominator of MASE)."""
    tr = df[df["timestamp"] < val_start].dropna(subset=["lag_168"])
    return (tr["y"] - tr["lag_168"]).abs().groupby(tr["station_id"]).mean()


def metric_table(pred: pd.DataFrame, models: list[str], scales: pd.Series) -> pd.DataFrame:
    rows = []
    for m in models:
        d = pred.dropna(subset=[m])
        err = (d["y"] - d[m]).abs()
        rows.append({
            "model": m,
            "MAE": mae(d["y"], d[m]),
            "RMSE": rmse(d["y"], d[m]),
            "WAPE %": wape(d["y"], d[m]),
            "MASE": float((err.groupby(d["station_id"]).mean() / scales).mean()),
            "Peak-hour WAPE %": wape(d.loc[d["is_peak"], "y"], d.loc[d["is_peak"], m]),
        })
    return pd.DataFrame(rows).set_index("model").sort_values("WAPE %")


def per_station_wape(pred: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    return pd.DataFrame({m: pred.groupby("station_name").apply(lambda d: wape(d["y"], d[m]), include_groups=False)
                         for m in models})


def error_by_hour(pred: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    return pd.DataFrame({m: pred.groupby(pred["timestamp"].dt.hour).apply(
        lambda d: mae(d["y"], d[m]), include_groups=False) for m in models})


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)
