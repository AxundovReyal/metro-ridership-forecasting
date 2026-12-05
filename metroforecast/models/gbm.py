"""Global LightGBM model: one model for all stations, station id as a categorical feature."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import pandas as pd

from ..features import LAGS, WEATHER_COLS

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

BASE_FEATURES = (["station_cat", "hour", "dow", "month", "is_weekend", "is_holiday",
                  "day_before_holiday", "day_after_holiday"]
                 + [f"lag_{lag}" for lag in LAGS]
                 + ["roll_mean_24", "roll_mean_168", "same_hour_4w"])


def _fit_predict(df, val_start, test_start, cfg, use_weather: bool):
    p = cfg.get("lightgbm", {})
    feats = BASE_FEATURES + (WEATHER_COLS if use_weather else [])
    df = df.copy()
    df["station_cat"] = df["station_id"].astype("category")
    df = df.dropna(subset=[f"lag_{max(LAGS)}"])  # warm-up period without full history

    train = df[df["timestamp"] < val_start]
    val = df[(df["timestamp"] >= val_start) & (df["timestamp"] < test_start)]
    test = df[df["timestamp"] >= test_start]

    params = dict(objective=p.get("objective", "tweedie"), learning_rate=p.get("learning_rate", 0.03),
                  num_leaves=p.get("num_leaves", 63), min_child_samples=p.get("min_child_samples", 50),
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  n_estimators=p.get("n_estimators", 3000), random_state=cfg.get("seed", 0), verbose=-1)
    model = lgb.LGBMRegressor(**params)
    model.fit(train[feats], train["y"], eval_set=[(val[feats], val["y"])], eval_metric="l1",
              callbacks=[lgb.early_stopping(p.get("early_stopping", 100), verbose=False)])
    # refit on train + validation with the tuned number of trees
    params["n_estimators"] = max(model.best_iteration_ or params["n_estimators"], 50)
    final = lgb.LGBMRegressor(**params)
    trval = pd.concat([train, val])
    final.fit(trval[feats], trval["y"])

    pred = pd.Series(final.predict(test[feats]).clip(min=0), index=test.index, name="pred")
    imp = pd.Series(final.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    return pred, imp


def lightgbm_model(df, val_start, test_start, cfg):
    pred, imp = _fit_predict(df, val_start, test_start, cfg, use_weather=True)
    lightgbm_model.feature_importance = imp
    return pred


def lightgbm_no_weather(df, val_start, test_start, cfg):
    """Ablation: same model without weather covariates."""
    pred, _ = _fit_predict(df, val_start, test_start, cfg, use_weather=False)
    return pred
