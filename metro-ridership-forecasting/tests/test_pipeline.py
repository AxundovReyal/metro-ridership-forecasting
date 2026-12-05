"""Tests: no look-ahead leakage, correct metrics, and an end-to-end smoke run."""
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

from metroforecast.data import make_synthetic
from metroforecast.evaluate import mae, wape
from metroforecast.features import LAGS, build_features, split_dates


@pytest.fixture(scope="module")
def data():
    raw, weather = make_synthetic("2025-01-01", "2025-04-01", n_stations=3, seed=1)
    return build_features(raw, weather)


def test_complete_hourly_grid(data):
    for _, g in data.groupby("station_id"):
        assert g["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()


def test_no_lookahead_leakage(data):
    """Changing the future (from midnight of day d on) must not change any feature of day d."""
    raw, weather = make_synthetic("2025-01-01", "2025-04-01", n_stations=3, seed=1)
    cut = pd.Timestamp("2025-03-10")
    tampered = raw.copy()
    tampered.loc[tampered["timestamp"] >= cut, "y"] *= 10
    a = build_features(raw, weather)
    b = build_features(tampered, weather)
    day = (a["timestamp"] >= cut) & (a["timestamp"] < cut + pd.Timedelta(days=1))
    feats = [f"lag_{lag}" for lag in LAGS] + ["roll_mean_24", "roll_mean_168", "same_hour_4w"]
    pd.testing.assert_frame_equal(a.loc[day, feats], b.loc[day, feats])


def test_split_order(data):
    val_start, test_start = split_dates(data["timestamp"], 7, 14)
    assert val_start < test_start <= data["timestamp"].max()
    assert test_start.hour == 0 and (data["timestamp"].max().normalize() - test_start).days == 13


def test_metrics():
    y, p = np.array([10.0, 0.0, 30.0]), np.array([12.0, 1.0, 27.0])
    assert mae(y, p) == pytest.approx(2.0)
    assert wape(y, p) == pytest.approx(6 / 40 * 100)


def test_chronos_wrapper_with_fake_pipeline(data, monkeypatch):
    """Checks shapes/alignment of the Chronos wrapper without downloading model weights."""
    class FakePipe:
        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            q = torch.stack([x[-prediction_length:] for x in inputs])[..., None]
            return q, q[..., 0]

    fake = types.ModuleType("chronos")
    fake.BaseChronosPipeline = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakePipe())
    monkeypatch.setitem(sys.modules, "chronos", fake)
    from metroforecast.models.chronos_model import chronos_model

    val_start, test_start = split_dates(data["timestamp"], 7, 14)
    pred = chronos_model(data, val_start, test_start, {"horizon": 24})
    test = data[data["timestamp"] >= test_start]
    assert pred.index.isin(test.index).all() and len(pred) == len(test)
    # the fake returns "yesterday", so it must equal the 24h seasonal naive
    np.testing.assert_allclose(pred.values, test.loc[pred.index, "lag_24"].values)


def test_end_to_end(tmp_path):
    from metroforecast.benchmark import run
    cfg = {"seed": 0, "output_dir": str(tmp_path), "weather": True, "horizon": 24,
           "data": {"source": "synthetic", "start": "2025-01-01", "end": "2025-03-15", "n_stations": 2},
           "split": {"val_days": 7, "test_days": 7},
           "models": ["seasonal_naive_weekly", "lightgbm", "lstm"],
           "lightgbm": {"n_estimators": 100, "early_stopping": 10},
           "lstm": {"epochs": 1, "hidden": 16, "layers": 1, "train_stride": 12}}
    metrics = run(cfg)
    assert len(metrics) == 3
    assert (tmp_path / "figures" / "wape_by_model.png").exists()
    assert metrics.loc["LightGBM (global)", "WAPE %"] < metrics.loc["Seasonal naive (1 week)", "WAPE %"]


def test_mta_download_parsing(tmp_path, monkeypatch):
    """Offline check of the Socrata download / pagination / grid-completion logic."""
    from metroforecast import data as d

    calls = []

    class Resp:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def fake_get(url, params, timeout):
        calls.append(params)
        if "total" in params["$select"]:
            return Resp([{"station_complex_id": "611", "station_complex": "Times Sq-42 St", "total": "1000"}])
        if params["$offset"] > 0:
            return Resp([])
        return Resp([{"transit_timestamp": "2025-01-01T08:00:00.000", "station_complex_id": "611",
                      "station_complex": "Times Sq-42 St", "y": "123.0"}])

    monkeypatch.setattr(d.requests, "get", fake_get)
    monkeypatch.setattr(d, "PAGE", 1)
    df = d.download_mta("2025-01-01", "2025-01-02", 1, cache_dir=tmp_path)
    assert len(df) == 24 and df["y"].sum() == 123.0
    assert df.loc[df["timestamp"] == "2025-01-01 08:00", "y"].item() == 123.0
    assert "transit_mode = 'subway'" in calls[1]["$where"]
