"""XGBoost - a single GLOBAL gradient-boosted model trained across every state.

Why global instead of one model per state? It scales to any number of states,
lets the model borrow seasonal structure from data-rich states to help sparse
ones, and is how you'd actually ship this. The state identity is passed as a
feature so the model can still specialise.

Multi-step forecasts are produced RECURSIVELY: predict week t+1, append it, then
recompute lag/rolling features to predict t+2, and so on for the full horizon.
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .. import config as C
from .. import features as F


def train_global(train_table: pd.DataFrame) -> XGBRegressor:
    tbl = train_table.dropna(subset=F.FEATURE_COLS + [C.TARGET])
    X = tbl[F.FEATURE_COLS + ["state_code"]]
    y = tbl[C.TARGET]
    model = XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1.0,
        random_state=C.RANDOM_STATE,
        n_jobs=4,
        objective="reg:squarederror",
    )
    model.fit(X, y)
    return model


def _state_code_map(global_table: pd.DataFrame) -> dict:
    return (global_table[["State", "state_code"]]
            .drop_duplicates().set_index("State")["state_code"].to_dict())


def recursive_forecast(model, history: pd.Series, state: str,
                       state_code: int, steps: int, freq: str) -> np.ndarray:
    """Forecast `steps` weeks past the end of `history` for one state."""
    series = history.copy()
    preds = []
    for _ in range(steps):
        next_idx = series.index[-1] + pd.tseries.frequencies.to_offset(freq)
        extended = pd.concat([series, pd.Series([np.nan], index=[next_idx])])
        feat = F.build_features(extended, state).iloc[[-1]].copy()
        feat["state_code"] = state_code
        X = feat[F.FEATURE_COLS + ["state_code"]]
        yhat = float(model.predict(X)[0])
        yhat = max(yhat, 0.0)
        preds.append(yhat)
        series.loc[next_idx] = yhat   # feed prediction back in
    return np.asarray(preds, dtype=float)
