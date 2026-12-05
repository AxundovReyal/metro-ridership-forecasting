"""Data loading: MTA Subway Hourly Ridership (NY Open Data), Open-Meteo weather, synthetic data.

All series are returned in "long" format with columns:
    station_id, station_name, timestamp, y
on a complete hourly grid (missing hours are filled with 0 riders).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

# MTA Subway Hourly Ridership: Beginning 2025 (Socrata dataset id)
MTA_DATASET_ID = "5wq4-mkjj"
MTA_URL = f"https://data.ny.gov/resource/{MTA_DATASET_ID}.json"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
NYC_LAT, NYC_LON = 40.7128, -74.0060
PAGE = 50_000


def _soql(params: dict, timeout: int = 120) -> list[dict]:
    r = requests.get(MTA_URL, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def top_stations(start: str, end: str, n: int) -> pd.DataFrame:
    """Return the n busiest subway station complexes in [start, end)."""
    rows = _soql({
        "$select": "station_complex_id, station_complex, sum(ridership) AS total",
        "$where": f"transit_mode = 'subway' AND transit_timestamp >= '{start}T00:00:00' "
                  f"AND transit_timestamp < '{end}T00:00:00'",
        "$group": "station_complex_id, station_complex",
        "$order": "total DESC",
        "$limit": n,
    })
    df = pd.DataFrame(rows)
    df["total"] = df["total"].astype(float)
    return df


def download_mta(start: str, end: str, n_stations: int, cache_dir: str | Path = "data") -> pd.DataFrame:
    """Download hourly ridership (summed over payment methods / fare classes) for the busiest stations.

    The aggregation is done server-side with SoQL, so only a few MB are transferred.
    """
    cache = Path(cache_dir) / f"mta_{start}_{end}_top{n_stations}.csv.gz"
    if cache.exists():
        log.info("Loading cached MTA data from %s", cache)
        return _complete_grid(pd.read_csv(cache, parse_dates=["timestamp"]), start, end)

    stations = top_stations(start, end, n_stations)
    ids = ", ".join(f"'{s}'" for s in stations["station_complex_id"])
    log.info("Downloading %d stations: %s", len(stations), ", ".join(stations["station_complex"].head(5)) + ", ...")

    frames, offset = [], 0
    while True:
        rows = _soql({
            "$select": "transit_timestamp, station_complex_id, station_complex, sum(ridership) AS y",
            "$where": f"transit_mode = 'subway' AND station_complex_id IN ({ids}) "
                      f"AND transit_timestamp >= '{start}T00:00:00' AND transit_timestamp < '{end}T00:00:00'",
            "$group": "transit_timestamp, station_complex_id, station_complex",
            "$order": "transit_timestamp, station_complex_id",
            "$limit": PAGE,
            "$offset": offset,
        })
        if not rows:
            break
        frames.append(pd.DataFrame(rows))
        offset += PAGE
        log.info("  fetched %d rows", offset if len(rows) == PAGE else offset - PAGE + len(rows))
        if len(rows) < PAGE:
            break

    df = pd.concat(frames, ignore_index=True).rename(columns={
        "transit_timestamp": "timestamp", "station_complex_id": "station_id", "station_complex": "station_name"})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["y"] = df["y"].astype(float)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return _complete_grid(df, start, end)


def _complete_grid(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Reindex every station onto a full hourly grid; hours with no record mean zero riders."""
    idx = pd.date_range(start, end, freq="h", inclusive="left")
    names = df.groupby("station_id")["station_name"].first()
    out = []
    for sid, g in df.groupby("station_id"):
        g = g.groupby("timestamp")["y"].sum().reindex(idx, fill_value=0.0)
        out.append(pd.DataFrame({"station_id": str(sid), "station_name": names[sid],
                                 "timestamp": idx, "y": g.values}))
    return pd.concat(out, ignore_index=True)


def download_weather(start: str, end: str, cache_dir: str | Path = "data") -> pd.DataFrame:
    """Hourly NYC weather from the free Open-Meteo historical archive (no API key needed)."""
    cache = Path(cache_dir) / f"weather_{start}_{end}.csv.gz"
    if cache.exists():
        w = pd.read_csv(cache, parse_dates=["timestamp"])
    else:
        end_incl = (pd.Timestamp(end) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        r = requests.get(OPEN_METEO_URL, timeout=120, params={
            "latitude": NYC_LAT, "longitude": NYC_LON, "start_date": start, "end_date": end_incl,
            "hourly": "temperature_2m,precipitation,snowfall", "timezone": "America/New_York"})
        r.raise_for_status()
        h = r.json()["hourly"]
        w = pd.DataFrame({"timestamp": pd.to_datetime(h["time"]), "temp": h["temperature_2m"],
                          "precip": h["precipitation"], "snow": h["snowfall"]})
        cache.parent.mkdir(parents=True, exist_ok=True)
        w.to_csv(cache, index=False)
    # local time has a duplicated / missing hour at DST changes
    idx = pd.date_range(start, end, freq="h", inclusive="left")
    w = w.drop_duplicates("timestamp").set_index("timestamp").reindex(idx).ffill().bfill()
    return w.rename_axis("timestamp").reset_index()


def make_synthetic(start: str = "2025-01-01", end: str = "2025-07-01", n_stations: int = 8,
                   seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Realistic-looking synthetic metro ridership + weather, used for tests and offline demos.

    Each station mixes a commuter profile (AM/PM peaks on weekdays) with a leisure profile
    (midday/evening, stronger on weekends). Holidays, rain and snow reduce demand.
    """
    import holidays as hol

    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h", inclusive="left")
    n = len(idx)
    hour, dow, doy = idx.hour.values, idx.dayofweek.values, idx.dayofyear.values

    # weather
    temp = 12 - 10 * np.cos(2 * np.pi * (doy - 15) / 365) + 4 * np.sin(2 * np.pi * (hour - 9) / 24) \
        + rng.normal(0, 2, n)
    rain_event = (rng.random(n // 6 + 1) < 0.08).repeat(6)[:n]
    precip = np.where(rain_event, rng.gamma(1.5, 1.5, n), 0.0)
    snow = np.where((temp < 0) & rain_event, precip * 0.7, 0.0)
    weather = pd.DataFrame({"timestamp": idx, "temp": temp.round(1), "precip": precip.round(2),
                            "snow": snow.round(2)})

    ny_hol = hol.US(state="NY", years=range(idx.year.min(), idx.year.max() + 1))
    is_hol = np.array([d in ny_hol for d in idx.date])
    weekend = (dow >= 5) | is_hol

    def bump(h, mu, sd):
        return np.exp(-0.5 * ((h - mu) / sd) ** 2)

    commuter = np.where(weekend, 0.25, 1.0) * (bump(hour, 8, 1.2) + 0.9 * bump(hour, 17.5, 1.5)) + 0.08
    leisure = np.where(weekend, 1.4, 0.8) * (0.6 * bump(hour, 13, 3) + bump(hour, 19, 2.5)) + 0.05
    night = (hour >= 1) & (hour <= 4)

    frames = []
    for s in range(n_stations):
        size = rng.uniform(300, 3000)
        mix = rng.uniform(0.2, 0.9)
        trend = 1 + rng.uniform(-0.05, 0.1) * np.arange(n) / n
        weather_eff = 1 - 0.06 * precip - 0.08 * snow - 0.006 * np.abs(temp - 18)
        lam = size * (mix * commuter + (1 - mix) * leisure) * trend * np.clip(weather_eff, 0.5, 1.1)
        lam = np.where(night, lam * 0.15, lam) * rng.lognormal(0, 0.05, n)
        frames.append(pd.DataFrame({"station_id": f"S{s:02d}", "station_name": f"Synthetic station {s + 1}",
                                    "timestamp": idx, "y": rng.poisson(lam).astype(float)}))
    return pd.concat(frames, ignore_index=True), weather


def load_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    d = cfg["data"]
    if d["source"] == "synthetic":
        df, weather = make_synthetic(d["start"], d["end"], d["n_stations"], cfg.get("seed", 0))
    else:
        df = download_mta(d["start"], d["end"], d["n_stations"], d.get("cache_dir", "data"))
        weather = download_weather(d["start"], d["end"], d.get("cache_dir", "data")) if cfg.get("weather", True) else None
    return df, weather
