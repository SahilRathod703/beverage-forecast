"""Central configuration for the forecasting system.

Keeping every tunable in one place makes the pipeline reproducible and easy to
audit - no magic numbers buried inside the model code.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "beverage_sales.csv"
ARTIFACTS = ROOT / "artifacts"
PLOTS = ARTIFACTS / "plots"

# --- forecasting setup -------------------------------------------------------
TARGET = "Total"
DATE_COL = "Date"
GROUP_COL = "State"
FREQ = "W-SUN"          # weekly buckets, week ending Sunday
HORIZON = 8             # forecast the next 8 weeks (the business ask)
HOLIDAY_COUNTRY = "US"  # data is US states -> US federal holidays

# Lags expressed in WEEKS. The brief lists t-1/t-7/t-30 assuming daily data;
# on this weekly series those map cleanly to 1 week / ~1 month / ~1 quarter.
LAGS = [1, 2, 4, 8, 13]
ROLL_WINDOWS = [4, 8, 13]

# Per-state validation = the last HORIZON weeks. We score every model on the
# exact window we ultimately care about, with no peeking into the future.
VAL_WEEKS = HORIZON

# Metric used to crown the per-state winner. sMAPE is scale-free, so a tiny
# state (Wyoming) and a huge one (California) are compared fairly.
SELECTION_METRIC = "sMAPE"

RANDOM_STATE = 42

ARTIFACTS.mkdir(exist_ok=True, parents=True)
PLOTS.mkdir(exist_ok=True, parents=True)
