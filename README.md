# Beverage Sales Forecasting System

An end-to-end, production-shaped forecasting service that predicts the **next 8 weeks
of beverage sales for each U.S. state**. Four model families are trained and compared,
the best one is selected **per state**, and forecasts are served through a REST API
with an interactive dashboard.

![Dashboard](artifacts/dashboard_preview.png)

---

## Headline results

| Model | Mean validation sMAPE | States won (of 43) |
|---|---|---|
| **SARIMA** | **1.28%** | **24** |
| XGBoost (global) | 2.27% | 3 |
| LSTM (global) | 1.69% | 16 |
| Prophet | 3.95% | 0 |

No single model wins everywhere — which is the whole point of selecting per state.
Validation is the held-out **last 8 weeks** of each state's history (the same horizon
we forecast), so the score measures exactly the task that matters.

---

## What it does

- **Cleans messy time** — the raw data is irregularly spaced (mostly weekly, with real
  gaps and a sparse 2019). Every state is snapped onto a continuous weekly grid and
  missing weeks are imputed by time interpolation.
- **Engineers leak-free features** — lags (1/2/4/8/13 weeks), rolling mean & std,
  calendar terms with cyclical encoding, and a **U.S. federal-holiday week flag**.
- **Trains four models** — SARIMA and Prophet per state; XGBoost and an LSTM as global
  models that learn across all states. Multi-step forecasts from the ML/DL models are
  generated recursively.
- **Selects the best per state** by sMAPE, retrains the winner on the full history, and
  forecasts the next 8 weeks.
- **Serves it** — a FastAPI app exposes forecasts and a leaderboard, and ships an
  interactive dashboard at `/`.

---

## Quick start

The repo ships with `artifacts/` already generated, so you can run the server immediately
with a tiny install — no need for TensorFlow/Prophet just to serve.

```bash
# run the API + dashboard (light install)
pip install -r requirements-serve.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000
```

To **retrain everything from scratch** (needs the full model stack):

```bash
pip install -r requirements.txt
python run_pipeline.py        # writes artifacts/
uvicorn app.main:app --reload
```

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Interactive dashboard |
| GET | `/docs` | Swagger UI (auto-generated) |
| GET | `/health` | Liveness probe |
| GET | `/api/meta` | Run metadata + data-quality report |
| GET | `/api/states` | All states with their selected model |
| GET | `/api/leaderboard` | Per-state winners + model comparison |
| GET | `/api/forecast/{state}` | History tail + 8-week forecast for one state |

```bash
curl http://127.0.0.1:8000/api/forecast/California
```

```json
{
  "state": "California",
  "best_model": "XGBoost",
  "val_sMAPE": 2.71,
  "history": [{ "date": "2023-06-11", "value": 852900000.0 }, ...],
  "forecast": [{ "date": "2023-12-10", "value": 884100000.0 }, ...]
}
```

State lookups are case-insensitive (`/api/forecast/california` works).

---

## Project structure

```
beverage-forecast/
├── run_pipeline.py        # orchestrates train → select → forecast → artifacts
├── src/
│   ├── config.py          # every tunable in one place
│   ├── data.py            # load + weekly resample + impute
│   ├── features.py        # lags, rolling stats, calendar, holiday flag
│   ├── metrics.py         # MAE / RMSE / MAPE / sMAPE
│   ├── selection.py       # per-state best-model picker
│   └── models/
│       ├── sarima.py      # per-state SARIMA (seasonal, with fallback)
│       ├── prophet_model.py
│       ├── xgb.py         # global model + recursive forecasting
│       └── lstm.py        # global model + per-state scaling
├── app/
│   ├── main.py            # FastAPI service
│   └── static/index.html  # dashboard (self-contained, vendored Chart.js)
├── artifacts/             # generated forecasts, leaderboard, metrics, plots
├── data/beverage_sales.csv
├── Dockerfile
├── render.yaml
└── requirements.txt
```

---

## Deploy (make it public)

**Render (free tier):** push this repo to GitHub, create a new Web Service from it, and
Render reads `render.yaml` automatically. Artifacts are committed, so it boots without
retraining.

**Docker (anywhere):**

```bash
docker build -t beverage-forecast .
docker run -p 8000:8000 beverage-forecast
```

The Docker image runs the training pipeline at build time so the container is fully
self-contained.

---

## Design notes & honest caveats

- **Why per-state classical + global ML/DL?** SARIMA and Prophet are series-specific by
  nature. XGBoost and the LSTM are trained once across all states with a state identifier
  — this scales, and lets data-rich states inform sparse ones. It's also how you'd
  actually ship this rather than maintaining 43×4 separate models.
- **Validation = forecast horizon.** Scoring on the last 8 weeks (not a random split)
  removes leakage and measures the real deliverable.
- **The metrics are strong partly because the series are smooth.** ~27% of weekly points
  are interpolated, which removes noise and makes the data more predictable than a raw
  daily feed would be. The numbers are honest for this dataset but would loosen on noisier
  data — worth stating rather than overselling.
- **Prophet won zero states** here because the data is already weekly and smooth, so its
  holiday/changepoint machinery adds variance without much signal. It's still implemented
  and compared, as required.

---

*Built by Sahil Rathod.*
