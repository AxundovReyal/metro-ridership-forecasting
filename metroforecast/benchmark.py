"""Run the full benchmark.

    python -m metroforecast.benchmark --config configs/mta.yaml
    python -m metroforecast.benchmark --config configs/synthetic.yaml   # offline demo
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import load_data
from .evaluate import error_by_hour, mase_scales, metric_table, per_station_wape, to_markdown
from .features import build_features, split_dates
from .models import get_model

log = logging.getLogger("metroforecast")
PEAK_HOURS = {7, 8, 9, 16, 17, 18, 19}


def run(cfg: dict) -> pd.DataFrame:
    np.random.seed(cfg.get("seed", 0))
    out = Path(cfg.get("output_dir", "results"))
    out.mkdir(parents=True, exist_ok=True)

    log.info("Loading data (%s)...", cfg["data"]["source"])
    raw, weather = load_data(cfg)
    df = build_features(raw, weather if cfg.get("weather", True) else None)
    val_start, test_start = split_dates(df["timestamp"], cfg["split"]["val_days"], cfg["split"]["test_days"])
    log.info("%d stations, %s → %s | validation from %s | test from %s",
             df["station_id"].nunique(), df["timestamp"].min().date(), df["timestamp"].max().date(),
             val_start.date(), test_start.date())

    test = df[df["timestamp"] >= test_start][["station_id", "station_name", "timestamp", "y"]].copy()
    test["is_peak"] = test["timestamp"].dt.hour.isin(PEAK_HOURS) & (test["timestamp"].dt.dayofweek < 5)

    labels, timings = {}, {}
    for name in cfg["models"]:
        try:
            fn, label = get_model(name)
            log.info("Running %s ...", label)
            t0 = time.time()
            test[label] = fn(df, val_start, test_start, cfg).reindex(test.index)
            timings[label] = round(time.time() - t0, 1)
            labels[name] = label
        except Exception as e:  # optional models (e.g. Chronos without internet) must not kill the run
            log.warning("Skipping %s: %s: %s", name, type(e).__name__, e)

    models = list(labels.values())
    test = test.dropna(subset=models, how="any")
    scales = mase_scales(df, val_start).rename(index=dict(zip(df["station_id"], df["station_name"])))
    test_named = test.assign(station_id=test["station_name"])

    metrics = metric_table(test_named, models, scales)
    metrics["Runtime (s)"] = [timings[m] for m in metrics.index]
    station = per_station_wape(test, models)
    hourly = error_by_hour(test, models)

    metrics.to_csv(out / "metrics.csv")
    station.to_csv(out / "wape_by_station.csv")
    hourly.to_csv(out / "mae_by_hour.csv")
    test.to_csv(out / "predictions.csv.gz", index=False)
    (out / "results.md").write_text(
        "## Results\n\n" + to_markdown(metrics) + "\n\n### WAPE % by station\n\n" + to_markdown(station) + "\n", encoding="utf-8")
    meta = {"source": cfg["data"]["source"], "stations": int(df["station_id"].nunique()),
            "start": str(df["timestamp"].min()), "end": str(df["timestamp"].max()),
            "val_start": str(val_start), "test_start": str(test_start), "models": models}
    (out / "run_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if "lightgbm" in labels:
        from .models.gbm import lightgbm_model
        if hasattr(lightgbm_model, "feature_importance"):
            lightgbm_model.feature_importance.to_csv(out / "lightgbm_feature_importance.csv")

    from .plots import make_all
    make_all(out)
    log.info("\n%s", metrics.round(2).to_string())
    log.info("Saved results to %s/", out)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Metro ridership forecasting benchmark")
    ap.add_argument("--config", default="configs/mta.yaml")
    ap.add_argument("--models", nargs="*", help="override the list of models")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.models:
        cfg["models"] = args.models
    run(cfg)


if __name__ == "__main__":
    main()
