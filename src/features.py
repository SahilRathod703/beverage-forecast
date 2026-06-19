"""Feature engineering for the ML/DL models.

Every feature is built CAUSALLY - it only ever looks backwards in time - so the
train/validation split carries no leakage. Lags and rolling windows are shifted
by one step before any rolling stat is computed.
"""
import numpy as np
import pandas as pd
import holidays
from . import config as C

_US_HOLIDAYS = holidays.country_holidays(C.HOLIDAY_COUNTRY, years=range(2018, 2027))


def _holiday_week_flag(idx: pd.DatetimeIndex) -> pd.Series:
    """1 if the week (ending on idx) contains a US federal holiday, else 0."""
    flags = []
    for week_end in idx:
        week_start = week_end - pd.Timedelta(days=6)
        days = pd.date_range(week_start, week_end, freq="D")
        flags.append(int(any(d in _US_HOLIDAYS for d in days)))
    return pd.Series(flags, index=idx, dtype=int)


def build_features(weekly: pd.Series, state: str) -> pd.DataFrame:
    """Turn one state's weekly series into a supervised feature table."""
    df = pd.DataFrame({C.TARGET: weekly})
    df["State"] = state

    # lag features (t-1 week, t-2, t-4 ~ month, t-8, t-13 ~ quarter)
    for lag in C.LAGS:
        df[f"lag_{lag}"] = df[C.TARGET].shift(lag)

    # rolling mean / std on the lag-1 series (shifted -> no leakage)
    base = df[C.TARGET].shift(1)
    for w in C.ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = base.rolling(w).mean()
        df[f"roll_std_{w}"] = base.rolling(w).std()

    # calendar features
    idx = df.index
    df["weekofyear"] = idx.isocalendar().week.astype(int).values
    df["month"] = idx.month
    df["quarter"] = idx.quarter
    df["year"] = idx.year
    # cyclical encodings so the model knows week 52 is next to week 1
    df["woy_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0)
    df["woy_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # holiday flag
    df["holiday_week"] = _holiday_week_flag(idx).values

    # linear trend index
    df["t_index"] = np.arange(len(df))
    return df


FEATURE_COLS = (
    [f"lag_{l}" for l in C.LAGS]
    + [f"roll_mean_{w}" for w in C.ROLL_WINDOWS]
    + [f"roll_std_{w}" for w in C.ROLL_WINDOWS]
    + ["weekofyear", "month", "quarter", "woy_sin", "woy_cos",
       "month_sin", "month_cos", "holiday_week", "t_index"]
)


def build_global_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    """Stack every state's feature table and add a numeric state code."""
    frames = [build_features(s, st) for st, s in series_map.items()]
    big = pd.concat(frames)
    big["state_code"] = big["State"].astype("category").cat.codes
    return big
