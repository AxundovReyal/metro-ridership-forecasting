<h1 align="center">🚇 Day-Ahead Metro Ridership Forecasting</h1>
<p align="center">
  <b>A reproducible benchmark of statistical, machine-learning, deep-learning and foundation models<br>
  for hourly station-level passenger demand on the New York City Subway</b>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/LightGBM-9ACD32"/>
  <img src="https://img.shields.io/badge/Chronos-foundation%20model-FF9900"/>
  <img src="https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/license-MIT-green"/>
</p>

---

## Abstract

Metro operators plan train frequency, staffing and crowd management around expected demand.
This project asks a practical question: **at midnight, how accurately can we forecast the next
24 hours of ridership at every station, and which family of models is worth the effort?**

Using one year of open hourly ridership data from the MTA (New York City Subway) for the 20
busiest station complexes, plus historical weather and public holidays, I compare:

| Family | Models |
|---|---|
| Statistical baselines | seasonal naive (24 h), seasonal naive (1 week), 4-week same-hour mean |
| Gradient boosting | global LightGBM (with and without weather — an ablation study) |
| Deep learning | global encoder-LSTM with station embeddings (PyTorch) |
| Foundation model | Amazon **Chronos-Bolt**, used **zero-shot** (no training on this data) |

All models are evaluated with the same rolling day-ahead protocol on a held-out test period.
The whole study runs with one command and is fully reproducible.

## Results

<!-- RESULTS:START -->

*20 stations · test period 2025-11-06 → 2025-12-31 · 7 models · generated automatically by `metroforecast.update_readme`*

| model | MAE | RMSE | WAPE % | MASE | Peak-hour WAPE % | Runtime (s) |
|---|---|---|---|---|---|---|
| Chronos-Bolt (zero-shot) | 272.49 | 549.57 | 12.58 | 1.31 | 12.84 | 32.40 |
| LightGBM w/o weather | 315.36 | 667.97 | 14.56 | 1.53 | 16.01 | 3.30 |
| LightGBM (global) | 319.19 | 683.79 | 14.74 | 1.55 | 16.54 | 3.00 |
| LSTM (global) | 330.14 | 760.82 | 15.24 | 1.60 | 18.07 | 545.30 |
| 4-week same-hour mean | 345.57 | 790.37 | 15.95 | 1.68 | 18.66 | 0.00 |
| Seasonal naive (1 week) | 377.19 | 923.68 | 17.41 | 1.83 | 20.36 | 0.00 |
| Seasonal naive (24h) | 517.80 | 1045.19 | 23.91 | 2.48 | 25.42 | 0.00 |

**Key findings**

- **Chronos-Bolt (zero-shot)** is the most accurate model with a WAPE of **12.6%**.
- It reduces MAE by **28%** compared with the weekly seasonal naive baseline.
- Weather ablation: adding weather covariates raises LightGBM MAE by **1.2%**.
- The zero-shot foundation model reaches a WAPE of 12.6% without any training on this data, vs 14.6% for the best trained model (LightGBM w/o weather).

<p align='center'>
  <img src='results/mta/figures/wape_by_model.png' width='48%'/>
  <img src='results/mta/figures/mae_by_hour.png' width='48%'/>
</p>
<p align='center'>
  <img src='results/mta/figures/example_week.png' width='70%'/>
</p>
<p align='center'>
  <img src='results/mta/figures/feature_importance.png' width='55%'/>
</p>

<!-- RESULTS:END -->

## Discussion

**1. A zero-shot foundation model wins.** Chronos-Bolt never saw a single training example
from this dataset, yet it is the most accurate model overall (WAPE 12.6%). Its MAE is about 28%
below the weekly naive baseline and 14% below the best trained model (LightGBM). It is also
the best model at every one of the 20 stations except one. Its advantage is largest where it
matters most for operations: weekday peak-hour WAPE is 12.8%, against 16.0% for LightGBM.
Its RMSE is also 18% lower than LightGBM's, which means it makes fewer very large misses.

**2. The test period is unusually hard, and that explains much of the ranking.** The test set is
the last 8 weeks of 2025 (6 Nov – 31 Dec). It contains Thanksgiving, the Christmas shopping
season and the New Year period. Because the study uses a single year of data, **the trained models
never saw a year-end holiday season during training**. They learn patterns from January–October
and apply them to a period that behaves differently. Chronos, by contrast, conditions on the most
recent ~6 weeks of each station and adapts to the current level. This is also why every model has
a MASE above 1: the test weeks are much harder to predict than the training weeks used as the
scaling reference. This is a hypothesis that the next experiment (below) is designed to test.

**3. Deep learning did not pay off here.** The global LSTM beats the 4-week same-hour average
by only 4.5% in MAE, is less accurate than LightGBM, and needs about 9 minutes of training,
against 3 seconds for LightGBM and about 30 seconds of inference for Chronos. With one year of
hourly data for 20 stations, a well-engineered gradient-boosting model is the better choice
among the trained models.

**4. Weather did not help, even with perfect weather information.** Adding observed weather made
LightGBM about 1% *worse* in MAE. Because the study uses actual weather rather than forecasts,
this is an upper bound on what weather could add. A plausible explanation is that the busiest
Manhattan stations are dominated by commuting and tourism, which is relatively insensitive to
weather, and that the lag features already capture the level of each day. Weather may matter
more at outer stations, at hourly peaks during storms, or with more years of data.

**5. Station-level results show where models break.** At Flushing–Main St the simple
"same hour last week" forecast beats the 4-week average, the LSTM and Chronos. This suggests a
recent change in the level of demand at that station, which models relying on longer history
react to slowly. At 47–50 Sts–Rockefeller Center the 4-week average is also worse than last
week's value, which is consistent with a seasonal surge in the holiday period. Both cases point
to the same need: models that react quickly to changes in level and to special events.

**Next experiments**

* Train on 2022–2025 (combining the MTA hourly datasets) so the models see several holiday
  seasons, and re-test on both a holiday and a non-holiday window.
* Fine-tune Chronos on the training data instead of using it only zero-shot.
* Add event features (holiday shopping season, major events, service changes).
* Evaluate probabilistic forecasts (quantiles) for capacity planning.

An interactive dashboard lets you explore every forecast:

```bash
streamlit run app/dashboard.py
```

## Problem definition

* **Unit:** station complex × hour (riders entering, summed over all fare types).
* **Forecast origin:** every day at 00:00.
* **Horizon:** the next 24 hours (direct multi-step forecasting).
* **Information set:** only data available before the origin. All lag features are ≥ 24 h and
  rolling statistics are computed on the 24 h-shifted series. A unit test
  (`test_no_lookahead_leakage`) changes all future values and checks that no feature changes.

## Data

| Source | Content | Access |
|---|---|---|
| [MTA Subway Hourly Ridership: Beginning 2025](https://data.ny.gov/d/5wq4-mkjj) (NY Open Data) | hourly entries per station complex, fare class and payment method | Socrata API, aggregated server-side |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | hourly temperature, precipitation and snowfall for NYC | free, no key |
| [`holidays`](https://pypi.org/project/holidays/) | US / New York public holidays | Python package |

A cached copy of the data used in this study is included in `data/`, so the benchmark runs without downloading anything. To use a different period or more stations, change `configs/mta.yaml` and the data will be downloaded automatically.

## Method

**Features (LightGBM):** hour, weekday, month, weekend and holiday flags (including the days
before and after a holiday), lags 24/48/168/336 h, 24 h and 1-week rolling means, the 4-week
same-hour mean, and weather. One *global* model is trained across all stations using the station
id as a categorical feature, with a Tweedie objective suited to non-negative count data.

**LSTM:** an encoder LSTM reads one week of scaled ridership and covariates. A decoder MLP
combines the encoder state, a learned station embedding and the known future inputs
(calendar, weather, same hours 1–4 weeks earlier) to output all 24 hours at once. The network
learns a *residual correction* to the 4-week same-hour average, which makes training more stable.
Each station is scaled by its training mean so one network can learn from all stations.

**Chronos-Bolt:** a pretrained time-series transformer receives the last 1,024 hours of each
station and outputs a median forecast. It never sees the training data, so this tests how far
general-purpose foundation models have come for transport demand.

**Validation protocol:** chronological split, so the model never trains on the future.
Training data → validation period (early stopping / tuning) → **test period (8 weeks)**.
LightGBM is refit on training and validation data before testing.

**Metrics:** MAE, RMSE, **WAPE** (Σ|error| / Σ actual; robust to the near-zero night hours that
break MAPE), **MASE** (relative to the weekly naive forecast; < 1 means better than naive), and
WAPE during weekday **peak hours** (07–09 and 16–19), which matter most for operations.

## Quick start

```bash
git clone https://github.com/AxundovReyal/metro-ridership-forecasting.git
cd metro-ridership-forecasting
pip install -r requirements.txt

# full benchmark on real MTA data (~10–30 min on a laptop CPU, faster with a GPU)
python -m metroforecast.benchmark --config configs/mta.yaml
python -m metroforecast.update_readme --run results/mta

# offline demo on realistic synthetic data (no internet needed, ~2 min)
python -m metroforecast.benchmark --config configs/synthetic.yaml

# run a subset of models
python -m metroforecast.benchmark --config configs/mta.yaml --models seasonal_naive_weekly lightgbm

# tests
pytest -q
```

## Repository structure

```
├── configs/               # experiment configs (real data and synthetic demo)
├── metroforecast/
│   ├── data.py            # MTA Socrata download, Open-Meteo weather, synthetic generator
│   ├── features.py        # calendar / lag / rolling / weather features (leakage-safe)
│   ├── models/
│   │   ├── baselines.py   # seasonal naive & 4-week mean
│   │   ├── gbm.py         # global LightGBM (+ weather ablation)
│   │   ├── lstm.py        # global encoder-LSTM (PyTorch)
│   │   └── chronos_model.py  # zero-shot Chronos-Bolt
│   ├── evaluate.py        # MAE, RMSE, WAPE, MASE, peak-hour WAPE
│   ├── benchmark.py       # end-to-end experiment runner
│   ├── plots.py           # figures for the report
│   └── update_readme.py   # writes the results section of this README
├── app/dashboard.py       # Streamlit dashboard
├── tests/                 # leakage, metric, data-parsing and end-to-end tests
└── results/               # metrics, predictions and figures of each run
```

## Limitations

* **Weather is observed, not forecast.** The study uses actual weather for the forecast day,
  which is an upper bound on what weather can add. In production, weather *forecasts* would be used.
* The study covers 20 stations and one year. Special events (concerts, sports, service
  disruptions) are not modelled and are a major source of the largest errors.
* Models are compared on point accuracy. Operational planning would also benefit from
  probabilistic (quantile) forecasts.

## Future work

* Probabilistic forecasts (quantile LightGBM, Chronos quantiles) evaluated with CRPS / pinball loss.
* Temporal Fusion Transformer and fine-tuned (not only zero-shot) foundation models.
* Spatial models (graph neural networks) using the MTA origin-destination dataset.
* Event and service-disruption features from public calendars and MTA alerts.
* Transfer of the pipeline to other metro systems with 15-minute turnstile data.

## Author

**Reyal Akhundov** · Data Analytics Specialist, Baku Metro · BSc Computer Science, Azerbaijan Technical University

Interested in time-series forecasting, efficient LLMs and AI for transportation.

## License

MIT. Ridership data © Metropolitan Transportation Authority, provided through
[NY Open Data](https://data.ny.gov) under its terms of use. Weather data by [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
