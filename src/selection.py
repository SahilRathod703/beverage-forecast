"""Per-state model selection.

For each state we pick the model with the lowest validation sMAPE on the held-out
last 8 weeks. This is "automatic best-model selection" done per series, because
no single algorithm wins everywhere - which is exactly what the results show.
"""
import pandas as pd
from . import config as C


def pick_winners(metrics_long: pd.DataFrame) -> pd.DataFrame:
    """metrics_long has columns: State, Model, MAE, RMSE, MAPE, sMAPE.
    Returns one winning row per state."""
    idx = metrics_long.groupby("State")[C.SELECTION_METRIC].idxmin()
    winners = metrics_long.loc[idx].reset_index(drop=True)
    return winners.sort_values("State").reset_index(drop=True)
