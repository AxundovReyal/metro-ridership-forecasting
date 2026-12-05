"""Global encoder LSTM forecaster (PyTorch).

Encoder: LSTM over the last `context` hours of (scaled ridership + covariates).
Decoder: MLP that combines the encoder state, a learned station embedding and the known
inputs of the next 24 hours (calendar, weather, and the same hours 1-4 weeks earlier) into
24 outputs at once (direct multi-step). The network predicts a residual correction on top of
the 4-week same-hour average, which makes training faster and more stable.
Each station is scaled by its mean training ridership so one model can learn from all stations.
"""
from __future__ import annotations

import copy
import logging

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..features import WEATHER_COLS

log = logging.getLogger(__name__)
N_WEEKS = 4  # weekly seasonal inputs (needs 4 weeks of history before the first origin)
COV_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday",
            "day_before_holiday", "day_after_holiday"] + WEATHER_COLS


class WindowDataset(Dataset):
    def __init__(self, y: list[np.ndarray], cov: list[np.ndarray], origins: list[tuple[int, int]],
                 context: int, horizon: int):
        self.y, self.cov, self.origins, self.c, self.h = y, cov, origins, context, horizon

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        s, t = self.origins[i]
        y, cov = self.y[s], self.cov[s]
        past = np.concatenate([y[t - self.c:t, None], cov[t - self.c:t]], axis=1)
        # known future inputs: calendar/weather of the next 24h + the same hours 1..4 weeks earlier
        weeks = [y[t - 168 * k:t - 168 * k + self.h] for k in range(1, N_WEEKS + 1)]
        fut = np.concatenate([cov[t:t + self.h].reshape(-1)] + weeks)
        target = y[t:t + self.h]
        return (torch.from_numpy(past).float(), torch.from_numpy(fut).float(),
                torch.tensor(s), torch.from_numpy(target).float())


class LSTMForecaster(nn.Module):
    def __init__(self, n_stations: int, n_cov: int, horizon: int, hidden: int = 64, layers: int = 2,
                 emb_dim: int = 8, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(n_stations, emb_dim)
        self.lstm = nn.LSTM(1 + n_cov, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + emb_dim + (n_cov + N_WEEKS) * horizon, 2 * hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2 * hidden, horizon))
        self.horizon = horizon

    def forward(self, past, fut, station):
        _, (h, _) = self.lstm(past)
        z = torch.cat([h[-1], self.emb(station), fut], dim=1)
        # residual formulation: the network learns a correction to the 4-week same-hour mean
        anchor = fut[:, -N_WEEKS * self.horizon:].reshape(-1, N_WEEKS, self.horizon).mean(1)
        return anchor + self.head(z)


def _prepare(df: pd.DataFrame, val_start):
    stations = sorted(df["station_id"].unique())
    ys, covs, scales, frames = [], [], [], []
    cov = df[COV_COLS].copy()
    # standardise temperature with training statistics only
    tr = df["timestamp"] < val_start
    cov["temp"] = (cov["temp"] - cov.loc[tr, "temp"].mean()) / (cov.loc[tr, "temp"].std() + 1e-6)
    df = df.assign(**{c: cov[c] for c in COV_COLS})
    for sid in stations:
        g = df[df["station_id"] == sid].sort_values("timestamp")
        scale = g.loc[g["timestamp"] < val_start, "y"].mean() + 1.0
        ys.append((g["y"].values / scale).astype(np.float32))
        covs.append(g[COV_COLS].values.astype(np.float32))
        scales.append(scale)
        frames.append(g)
    return stations, ys, covs, np.array(scales), frames


def _origins(frames, start, end, context, horizon, stride, midnight_only):
    out = []
    for s, g in enumerate(frames):
        ts = g["timestamp"].values
        for t in range(max(context, 168 * N_WEEKS), len(ts) - horizon + 1, 1 if midnight_only else stride):
            t0 = pd.Timestamp(ts[t])
            if start <= t0 and t0 + pd.Timedelta(hours=horizon) <= end and (not midnight_only or t0.hour == 0):
                out.append((s, t))
    return out


def lstm_model(df, val_start, test_start, cfg):
    p = cfg.get("lstm", {})
    H, C = cfg.get("horizon", 24), max(p.get("context", 168), 168)
    torch.manual_seed(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    stations, ys, covs, scales, frames = _prepare(df, val_start)
    t_min, t_max = df["timestamp"].min(), df["timestamp"].max() + pd.Timedelta(hours=1)
    tr_o = _origins(frames, t_min, val_start, C, H, p.get("train_stride", 2), midnight_only=False)
    va_o = _origins(frames, val_start, test_start, C, H, 24, midnight_only=True)
    te_o = _origins(frames, test_start, t_max, C, H, 24, midnight_only=True)

    mk = lambda o, sh: DataLoader(WindowDataset(ys, covs, o, C, H), batch_size=p.get("batch_size", 256),
                                  shuffle=sh, num_workers=0)
    tr_dl, va_dl = mk(tr_o, True), mk(va_o, False)

    model = LSTMForecaster(len(stations), len(COV_COLS), H, p.get("hidden", 64), p.get("layers", 2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    best, best_state, bad = np.inf, None, 0
    for epoch in range(p.get("epochs", 20)):
        model.train()
        for past, fut, s, y in tr_dl:
            opt.zero_grad()
            loss = loss_fn(model(past.to(device), fut.to(device), s.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([loss_fn(model(a.to(device), b.to(device), c.to(device)), d.to(device)).item()
                          for a, b, c, d in va_dl])
        log.info("  LSTM epoch %d  val L1 (scaled) = %.4f", epoch + 1, vl)
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= p.get("patience", 4):
                break
    model.load_state_dict(best_state)

    # predict each test day from its midnight origin
    model.eval()
    preds = []
    with torch.no_grad():
        for (s, t) in te_o:
            past, fut, st, _ = WindowDataset(ys, covs, [(s, t)], C, H)[0]
            out = model(past[None].to(device), fut[None].to(device), st[None].to(device))[0].cpu().numpy()
            idx = frames[s].index[t:t + H]
            preds.append(pd.Series(np.clip(out * scales[s], 0, None), index=idx))
    return pd.concat(preds).rename("pred")
