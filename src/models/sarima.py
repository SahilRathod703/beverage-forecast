"""SARIMA - classical statistical baseline, fit per state.

We attempt a seasonal model (weekly data, yearly period = 52) and fall back to a
plain ARIMA if the seasonal fit fails to converge on a short series. Either way
the model captures trend and autocorrelation directly.
"""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

_SEASONAL = (1, 0, 1, 52)
_ORDER = (1, 1, 1)


def _fit(train: pd.Series, seasonal: bool):
    seasonal_order = _SEASONAL if seasonal else (0, 0, 0, 0)
    model = SARIMAX(
        train.values,
        order=_ORDER,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False, maxiter=50, method="lbfgs")


def fit_predict(train: pd.Series, steps: int) -> np.ndarray:
    """Fit on `train` and forecast `steps` weeks ahead."""
    # only attempt seasonal model when we have at least ~1.5 cycles of data
    seasonal = len(train) >= 80
    try:
        res = _fit(train, seasonal=seasonal)
        fc = res.forecast(steps=steps)
    except Exception:
        try:
            res = _fit(train, seasonal=False)
            fc = res.forecast(steps=steps)
        except Exception:
            fc = np.repeat(train.values[-1], steps)
    fc = np.asarray(fc, dtype=float)
    return np.clip(fc, 0, None)
