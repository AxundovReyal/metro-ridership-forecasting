"""Static figures for the README / report (saved as PNG)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#2563eb", "#f97316", "#16a34a", "#dc2626", "#9333ea", "#0891b2", "#a16207"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def make_all(out: Path):
    out = Path(out)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    metrics = pd.read_csv(out / "metrics.csv", index_col=0)
    hourly = pd.read_csv(out / "mae_by_hour.csv", index_col=0)
    pred = pd.read_csv(out / "predictions.csv.gz", parse_dates=["timestamp"])
    models = json.loads((out / "run_info.json").read_text())["models"]

    # 1. overall WAPE
    m = metrics["WAPE %"].sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(m) + 1))
    colors = [PALETTE[0] if i == 0 else "#94a3b8" for i in range(len(m))]
    ax.barh(m.index[::-1], m.values[::-1], color=colors[::-1])
    for i, v in enumerate(m.values[::-1]):
        ax.text(v, i, f" {v:.1f}%", va="center")
    ax.set_xlabel("WAPE % (lower is better)")
    ax.set_title("Day-ahead hourly forecast error on the test period")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "wape_by_model.png")
    plt.close(fig)

    # 2. error by hour of day
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, col in enumerate(hourly.columns):
        ax.plot(hourly.index, hourly[col], label=col, color=PALETTE[i % len(PALETTE)], lw=1.8)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("MAE (riders / hour)")
    ax.set_title("Where the errors happen: MAE by hour of day")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "mae_by_hour.png")
    plt.close(fig)

    # 3. one week of forecasts for the busiest station
    busiest = pred.groupby("station_name")["y"].sum().idxmax()
    d = pred[pred["station_name"] == busiest].sort_values("timestamp")
    d = d[d["timestamp"] < d["timestamp"].min() + pd.Timedelta(days=7)]
    best = list(metrics.index[:3])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(d["timestamp"], d["y"], color="black", lw=2, label="Actual")
    for i, col in enumerate(best):
        ax.plot(d["timestamp"], d[col], lw=1.3, ls="--", color=PALETTE[i], label=col)
    ax.set_title(f"{busiest}: first test week (top-3 models)")
    ax.set_ylabel("Riders / hour")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fig_dir / "example_week.png")
    plt.close(fig)

    # 4. feature importance
    fi_path = out / "lightgbm_feature_importance.csv"
    if fi_path.exists():
        fi = pd.read_csv(fi_path, index_col=0).iloc[:, 0].head(12)
        fi = fi / fi.sum() * 100
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(fi.index[::-1], fi.values[::-1], color=PALETTE[0])
        ax.set_xlabel("Share of total gain (%)")
        ax.set_title("LightGBM: most important features")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "feature_importance.png")
        plt.close(fig)
