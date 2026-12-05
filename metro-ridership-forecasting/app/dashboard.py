"""Interactive results explorer.

    streamlit run app/dashboard.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1] / "results"
st.set_page_config(page_title="Metro Ridership Forecasting", page_icon="🚇", layout="wide")

runs = sorted(p.parent.name for p in ROOT.glob("*/run_info.json"))
if not runs:
    st.error("No results yet. Run `python -m metroforecast.benchmark --config configs/mta.yaml` first.")
    st.stop()

run = st.sidebar.selectbox("Experiment", runs, index=runs.index("mta") if "mta" in runs else 0)
out = ROOT / run
info = json.loads((out / "run_info.json").read_text())
metrics = pd.read_csv(out / "metrics.csv", index_col=0)
pred = pd.read_csv(out / "predictions.csv.gz", parse_dates=["timestamp"])
models = info["models"]

st.title("🚇 Day-ahead metro ridership forecasting")
st.caption(f"Data: {info['source'].upper()} · {info['stations']} stations · "
           f"test period {info['test_start'][:10]} → {info['end'][:10]} · forecasts issued daily at 00:00 for 24 h")

best = metrics.index[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Best model", best.replace(" (global)", ""))
c2.metric("WAPE", f"{metrics.loc[best, 'WAPE %']:.1f}%")
naive = "Seasonal naive (1 week)"
if naive in metrics.index:
    gain = (1 - metrics.loc[best, "MAE"] / metrics.loc[naive, "MAE"]) * 100
    c3.metric("MAE vs weekly naive", f"-{gain:.0f}%")
c4.metric("Peak-hour WAPE", f"{metrics.loc[best, 'Peak-hour WAPE %']:.1f}%")

st.subheader("Model comparison")
st.dataframe(metrics.style.format("{:.2f}").highlight_min(axis=0, color="#bbf7d0", subset=[c for c in metrics.columns if c != "Runtime (s)"]), use_container_width=True)

st.subheader("Forecast vs actual")
left, right = st.columns([1, 3])
station = left.selectbox("Station", sorted(pred["station_name"].unique()))
chosen = left.multiselect("Models", models, default=list(metrics.index[:3]))
days = sorted(pred["timestamp"].dt.normalize().unique())
rng = left.select_slider("Period", options=days, value=(days[0], days[min(6, len(days) - 1)]),
                         format_func=lambda d: pd.Timestamp(d).strftime("%d %b"))
d = pred[(pred["station_name"] == station) & (pred["timestamp"] >= rng[0])
         & (pred["timestamp"] < pd.Timestamp(rng[1]) + pd.Timedelta(days=1))]
fig = go.Figure()
fig.add_scatter(x=d["timestamp"], y=d["y"], name="Actual", line=dict(color="black", width=2.5))
for m in chosen:
    fig.add_scatter(x=d["timestamp"], y=d[m], name=m, line=dict(dash="dash"))
fig.update_layout(height=420, yaxis_title="Riders / hour", legend=dict(orientation="h", y=-0.2),
                  margin=dict(t=10))
right.plotly_chart(fig, use_container_width=True)

a, b = st.columns(2)
hourly = pd.read_csv(out / "mae_by_hour.csv", index_col=0).rename_axis("Hour")
a.subheader("Error by hour of day")
a.plotly_chart(px.line(hourly, labels={"value": "MAE (riders / hour)", "variable": "Model"}),
               use_container_width=True)
st_wape = pd.read_csv(out / "wape_by_station.csv", index_col=0)
b.subheader("WAPE % by station")
b.plotly_chart(px.imshow(st_wape.rename_axis("Station"), aspect="auto", color_continuous_scale="Blues", text_auto=".1f"),
               use_container_width=True)
