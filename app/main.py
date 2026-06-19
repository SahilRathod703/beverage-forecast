"""FastAPI service for the beverage-sales forecasting system.

The API serves PRE-COMPUTED artifacts produced by run_pipeline.py. Training is
done offline; the service just loads forecasts.json and answers instantly. That
is the production-correct split - heavy model training never happens on the
request path, so the API stays fast and cheap to host.

Endpoints
  GET /                     interactive dashboard
  GET /health              liveness probe
  GET /api/meta            dataset + run metadata, data-quality report
  GET /api/leaderboard     per-state winners + model comparison summary
  GET /api/states          list of states with their best model
  GET /api/forecast/{state}  history tail + 8-week forecast for one state
  GET /docs                auto-generated Swagger UI
"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Beverage Sales Forecasting API",
    description="8-week state-level sales forecasts. Four models "
                "(SARIMA, Prophet, XGBoost, LSTM) are trained and the best "
                "is auto-selected per state.",
    version="1.0.0",
)


def _load() -> dict:
    path = ARTIFACTS / "forecasts.json"
    if not path.exists():
        raise HTTPException(503, "Artifacts not found. Run: python run_pipeline.py")
    with open(path) as f:
        return json.load(f)


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    ok = (ARTIFACTS / "forecasts.json").exists()
    return {"status": "ok" if ok else "no_artifacts"}


@app.get("/api/meta")
def meta():
    d = _load()
    return {
        "generated_at": d["generated_at"],
        "horizon_weeks": d["horizon_weeks"],
        "frequency": d["frequency"],
        "selection_metric": d["selection_metric"],
        "data_quality": d["data_quality"],
    }


@app.get("/api/leaderboard")
def leaderboard():
    d = _load()
    ranked = sorted(
        ({"state": s, "best_model": v["best_model"],
          "val_sMAPE": v["val_sMAPE"], "val_MAPE": v["val_MAPE"],
          "val_MAE": v["val_MAE"]} for s, v in d["states"].items()),
        key=lambda r: r["val_sMAPE"],
    )
    return {
        "winner_counts": d["winner_counts"],
        "mean_metrics_by_model": d["mean_metrics_by_model"],
        "states_ranked": ranked,
    }


@app.get("/api/states")
def states():
    d = _load()
    return [{"state": s, "best_model": v["best_model"], "val_sMAPE": v["val_sMAPE"]}
            for s, v in sorted(d["states"].items())]


@app.get("/api/forecast/{state}")
def forecast(state: str):
    d = _load()
    # case-insensitive lookup so /api/forecast/california works
    match = next((k for k in d["states"] if k.lower() == state.lower()), None)
    if match is None:
        raise HTTPException(404, f"Unknown state '{state}'. See /api/states.")
    return JSONResponse(d["states"][match])


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
