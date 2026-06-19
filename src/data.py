"""Data loading, cleaning and weekly regularisation.

The raw file is irregularly spaced (mostly weekly, but with real gaps and a
sparse 2019). Forecasting needs a fixed cadence, so we snap every state onto a
continuous weekly grid and impute the holes - this is the "handle missing
dates / missing values" requirement, done explicitly rather than hand-waved.
"""
import pandas as pd
from . import config as C


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(C.DATA_FILE, parse_dates=[C.DATE_COL])
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=[C.DATE_COL, C.TARGET, C.GROUP_COL])
    df = df.sort_values([C.GROUP_COL, C.DATE_COL]).reset_index(drop=True)
    return df


def to_weekly(series: pd.Series) -> pd.Series:
    """Resample one state's series to a continuous weekly grid and impute gaps.

    - multiple raw points inside a week are averaged (robust to the few
      duplicate/near-duplicate dates in the source)
    - internal missing weeks are filled by time interpolation (respects the
      real spacing of observations, not a naive forward-fill)
    - leading/trailing holes are back/forward filled so the series is dense
    """
    s = series.sort_index()
    s = s[~s.index.duplicated(keep="first")]
    weekly = s.resample(C.FREQ).mean()
    weekly = weekly.interpolate(method="time", limit_direction="both")
    weekly = weekly.ffill().bfill()
    weekly.name = C.TARGET
    return weekly


def state_series(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return {state: clean weekly Series} for every state."""
    out = {}
    for state, g in df.groupby(C.GROUP_COL):
        s = g.set_index(C.DATE_COL)[C.TARGET].astype(float)
        out[state] = to_weekly(s)
    return out


def data_quality_report(df: pd.DataFrame, weekly: dict[str, pd.Series]) -> dict:
    raw_dates = df[C.DATE_COL].drop_duplicates().sort_values()
    gaps = raw_dates.diff().dt.days.dropna()
    any_state = next(iter(weekly.values()))
    grid_weeks = len(any_state)
    raw_weeks = df[C.DATE_COL].nunique()
    return {
        "states": df[C.GROUP_COL].nunique(),
        "raw_rows": len(df),
        "raw_unique_dates": int(raw_weeks),
        "date_min": str(df[C.DATE_COL].min().date()),
        "date_max": str(df[C.DATE_COL].max().date()),
        "median_gap_days": float(gaps.median()),
        "weekly_grid_points_per_state": int(grid_weeks),
        "imputed_weeks_per_state": int(grid_weeks - raw_weeks),
        "imputed_pct": round(100 * (grid_weeks - raw_weeks) / grid_weeks, 1),
        "categories": df["Category"].dropna().unique().tolist()
        if "Category" in df.columns else [],
    }
