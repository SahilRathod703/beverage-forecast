"""Facebook Prophet - additive model with trend, yearly seasonality and
US holiday effects, fit per state. Prophet is strong on this kind of weekly
business series because it models holidays and changepoints explicitly.
"""
import logging
import numpy as np
import pandas as pd
from prophet import Prophet

# Prophet/cmdstanpy are very chatty - silence them for clean pipeline logs.
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)


def _make(series: pd.Series) -> Prophet:
    m = Prophet(
        weekly_seasonality=False,   # data is already weekly buckets
        daily_seasonality=False,
        yearly_seasonality=True,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,
    )
    m.add_country_holidays(country_name="US")
    return m


def fit_predict(train: pd.Series, steps: int, freq: str) -> np.ndarray:
    df = pd.DataFrame({"ds": train.index, "y": train.values})
    try:
        m = _make(train)
        m.fit(df)
        future = m.make_future_dataframe(periods=steps, freq=freq)
        fc = m.predict(future)["yhat"].values[-steps:]
    except Exception:
        fc = np.repeat(train.values[-1], steps)
    return np.clip(np.asarray(fc, dtype=float), 0, None)
