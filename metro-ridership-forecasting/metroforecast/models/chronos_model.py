"""Zero-shot forecasting with Amazon Chronos-Bolt, a pretrained time-series foundation model.

The model is NOT trained on this data: it only sees the recent history of each station.
Comparing it with models trained on the data is one of the most interesting parts of the study.

Requires: pip install chronos-forecasting
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def chronos_model(df, val_start, test_start, cfg):
    import torch
    from chronos import BaseChronosPipeline

    p = cfg.get("chronos", {})
    H, ctx = cfg.get("horizon", 24), p.get("context", 1024)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = BaseChronosPipeline.from_pretrained(p.get("model", "amazon/chronos-bolt-small"),
                                               device_map=device, torch_dtype=torch.float32)

    jobs = []  # (context tensor, index of the 24 target rows)
    for _, g in df.groupby("station_id"):
        g = g.sort_values("timestamp")
        y, ts = g["y"].values.astype(np.float32), g["timestamp"].values
        for t in np.where((pd.DatetimeIndex(ts) >= test_start) & (pd.DatetimeIndex(ts).hour == 0))[0]:
            if t + H <= len(g):
                jobs.append((torch.tensor(y[max(0, t - ctx):t]), g.index[t:t + H]))

    preds, bs = [], p.get("batch_size", 64)
    for i in range(0, len(jobs), bs):
        batch = jobs[i:i + bs]
        q, _ = pipe.predict_quantiles([c for c, _ in batch], prediction_length=H, quantile_levels=[0.5])
        med = q[..., 0].cpu().numpy()
        preds += [pd.Series(np.clip(m, 0, None), index=idx) for m, (_, idx) in zip(med, batch)]
    return pd.concat(preds).rename("pred")
