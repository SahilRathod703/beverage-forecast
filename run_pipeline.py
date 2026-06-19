"""End-to-end training pipeline.

Run:  python run_pipeline.py

Steps:
  1. load + weekly-regularise the data (impute missing weeks)
  2. hold out the last 8 weeks per state as validation
  3. train & score SARIMA, Prophet, XGBoost, LSTM on every state
  4. pick the best model per state (lowest sMAPE)
  5. retrain the winner on the full history and forecast the next 8 weeks
  6. write all artifacts the API serves (forecasts, leaderboard, metrics, plots)
"""
import json
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src import config as C
from src import data as D
from src import features as F
from src import metrics as M
from src import selection as S
from src.models import sarima, prophet_model, xgb, lstm

t0 = time.time()
print("=" * 64)
print("BEVERAGE SALES FORECASTING — TRAINING PIPELINE")
print("=" * 64)

# 1. DATA -------------------------------------------------------------------
raw = D.load_raw()
series_map = D.state_series(raw)
states = sorted(series_map.keys())
dq = D.data_quality_report(raw, series_map)
print(f"[data] {dq['states']} states | {dq['raw_rows']} rows | "
      f"{dq['date_min']} -> {dq['date_max']}")
print(f"[data] weekly grid: {dq['weekly_grid_points_per_state']} wks/state | "
      f"imputed {dq['imputed_pct']}% of weeks")

# 2. SPLIT ------------------------------------------------------------------
train_map = {s: series_map[s].iloc[:-C.VAL_WEEKS] for s in states}
val_map = {s: series_map[s].iloc[-C.VAL_WEEKS:] for s in states}

# 3. TRAIN + VALIDATE -------------------------------------------------------
rows = []

print("\n[1/4] SARIMA (per state)…")
for s in states:
    pred = sarima.fit_predict(train_map[s], C.VAL_WEEKS)
    rows.append({"State": s, "Model": "SARIMA", **M.all_metrics(val_map[s].values, pred)})

print("[2/4] Prophet (per state)…")
for s in states:
    pred = prophet_model.fit_predict(train_map[s], C.VAL_WEEKS, C.FREQ)
    rows.append({"State": s, "Model": "Prophet", **M.all_metrics(val_map[s].values, pred)})

print("[3/4] XGBoost (global, recursive)…")
train_table = F.build_global_table(train_map)
code_map = xgb._state_code_map(train_table)
xgb_val = xgb.train_global(train_table)
for s in states:
    pred = xgb.recursive_forecast(xgb_val, train_map[s], s, code_map[s], C.VAL_WEEKS, C.FREQ)
    rows.append({"State": s, "Model": "XGBoost", **M.all_metrics(val_map[s].values, pred)})

print("[4/4] LSTM (global, recursive)…")
Xtr, ytr, _ = lstm.build_training_set(train_map)
lstm_val = lstm.train_global(Xtr, ytr)
for s in states:
    sc = lstm.StateScaler(train_map[s].values)
    pred = lstm.recursive_forecast(lstm_val, train_map[s], sc, C.VAL_WEEKS)
    rows.append({"State": s, "Model": "LSTM", **M.all_metrics(val_map[s].values, pred)})

metrics_long = pd.DataFrame(rows)
metrics_long.to_csv(C.ARTIFACTS / "metrics_all_models.csv", index=False)

# 4. SELECT -----------------------------------------------------------------
winners = S.pick_winners(metrics_long)
winners.to_csv(C.ARTIFACTS / "leaderboard.csv", index=False)
win_counts = winners["Model"].value_counts().to_dict()
print(f"\n[select] winners by model: {win_counts}")

mean_by_model = metrics_long.groupby("Model")[["MAE", "RMSE", "MAPE", "sMAPE"]].mean().round(2)
print("[select] mean validation metrics across states:")
print(mean_by_model.to_string())

# 5. FINAL FORECAST (retrain winner on full history) ------------------------
print("\n[forecast] retraining global models on full history…")
full_table = F.build_global_table(series_map)
full_code_map = xgb._state_code_map(full_table)
xgb_full = xgb.train_global(full_table)
Xf, yf, _ = lstm.build_training_set(series_map)
lstm_full = lstm.train_global(Xf, yf)

winner_of = dict(zip(winners["State"], winners["Model"]))
future_index = pd.date_range(
    series_map[states[0]].index[-1] + pd.tseries.frequencies.to_offset(C.FREQ),
    periods=C.HORIZON, freq=C.FREQ)

print("[forecast] producing 8-week forecast per state with its winning model…")
forecasts = {}
for s in states:
    mdl = winner_of[s]
    full = series_map[s]
    if mdl == "SARIMA":
        fc = sarima.fit_predict(full, C.HORIZON)
    elif mdl == "Prophet":
        fc = prophet_model.fit_predict(full, C.HORIZON, C.FREQ)
    elif mdl == "XGBoost":
        fc = xgb.recursive_forecast(xgb_full, full, s, full_code_map[s], C.HORIZON, C.FREQ)
    else:
        sc = lstm.StateScaler(full.values)
        fc = lstm.recursive_forecast(lstm_full, full, sc, C.HORIZON)

    wrow = winners[winners.State == s].iloc[0]
    hist_tail = full.iloc[-26:]
    forecasts[s] = {
        "state": s,
        "best_model": mdl,
        "val_sMAPE": round(float(wrow["sMAPE"]), 2),
        "val_MAPE": round(float(wrow["MAPE"]), 2),
        "val_MAE": round(float(wrow["MAE"]), 2),
        "history": [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
                    for d, v in hist_tail.items()],
        "forecast": [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
                     for d, v in zip(future_index, fc)],
    }

# 6. WRITE ARTIFACTS --------------------------------------------------------
payload = {
    "generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    "horizon_weeks": C.HORIZON,
    "frequency": C.FREQ,
    "selection_metric": C.SELECTION_METRIC,
    "data_quality": dq,
    "winner_counts": win_counts,
    "mean_metrics_by_model": mean_by_model.reset_index().to_dict(orient="records"),
    "states": forecasts,
}
with open(C.ARTIFACTS / "forecasts.json", "w") as f:
    json.dump(payload, f, indent=2)

print(f"\n[done] artifacts written to {C.ARTIFACTS}")
print(f"[done] total runtime: {time.time() - t0:.0f}s")
