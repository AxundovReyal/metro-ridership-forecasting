from .baselines import same_hour_4w_mean, seasonal_naive_daily, seasonal_naive_weekly
from .gbm import lightgbm_model, lightgbm_no_weather

# name -> (function, pretty label). Heavy / optional models are imported lazily.
REGISTRY = {
    "seasonal_naive_daily": (seasonal_naive_daily, "Seasonal naive (24h)"),
    "seasonal_naive_weekly": (seasonal_naive_weekly, "Seasonal naive (1 week)"),
    "same_hour_4w_mean": (same_hour_4w_mean, "4-week same-hour mean"),
    "lightgbm": (lightgbm_model, "LightGBM (global)"),
    "lightgbm_no_weather": (lightgbm_no_weather, "LightGBM w/o weather"),
    "lstm": ("lstm", "LSTM (global)"),
    "chronos": ("chronos", "Chronos-Bolt (zero-shot)"),
}


def get_model(name: str):
    fn, label = REGISTRY[name]
    if fn == "lstm":
        from .lstm import lstm_model as fn
    elif fn == "chronos":
        from .chronos_model import chronos_model as fn
    return fn, label
