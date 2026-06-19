import json, base64, pandas as pd
from pathlib import Path

A = Path("artifacts")
p = json.load(open(A/"forecasts.json"))
lb = pd.read_csv(A/"leaderboard.csv")
allm = pd.read_csv(A/"metrics_all_models.csv")
dq = p["data_quality"]
means = pd.DataFrame(p["mean_metrics_by_model"]).set_index("Model").loc[["SARIMA","XGBoost","LSTM","Prophet"]]
wc = p["winner_counts"]

def b64(path):
    return "data:image/png;base64," + base64.b64encode(open(path,"rb").read()).decode()

img_cmp = b64(A/"plots"/"model_comparison.png")
img_fc = b64(A/"plots"/"forecast_panels.png")
img_dash = b64(A/"dashboard_preview.png")

MC = {"SARIMA":"#16A34A","XGBoost":"#2563EB","LSTM":"#7C3AED","Prophet":"#EA580C"}

def model_rows():
    out=""
    for m in ["SARIMA","XGBoost","LSTM","Prophet"]:
        r=means.loc[m]
        out+=f"<tr><td><b>{m}</b></td><td class='n'>{r.MAE/1e6:.2f}M</td><td class='n'>{r.RMSE/1e6:.2f}M</td><td class='n'>{r.MAPE:.2f}%</td><td class='n'><b>{r.sMAPE:.2f}%</b></td><td class='n'>{wc.get(m,0)}</td></tr>"
    return out

def lb_rows():
    df = lb.sort_values("sMAPE").reset_index(drop=True)
    out=""
    for i,r in df.iterrows():
        c=MC[r.Model]
        out+=(f"<tr><td class='n' style='color:#94a3b8'>{i+1:02d}</td><td>{r.State}</td>"
              f"<td><span class='pill' style='background:{c}'>{r.Model}</span></td>"
              f"<td class='n'>{r.sMAPE:.2f}%</td><td class='n'>{r.MAPE:.2f}%</td>"
              f"<td class='n'>{r.MAE/1e6:.2f}M</td><td class='n'>{r.RMSE/1e6:.2f}M</td></tr>")
    return out

HTML = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>
@page {{ size: A4; margin: 18mm 16mm; }}
* {{ box-sizing:border-box; }}
body {{ font-family:'Helvetica Neue',Arial,sans-serif; color:#1a2233; font-size:10.5pt; line-height:1.55; margin:0; }}
h1 {{ font-size:24pt; margin:0 0 4px; letter-spacing:-.5px; }}
h2 {{ font-size:14pt; margin:26px 0 8px; padding-bottom:5px; border-bottom:2px solid #1a2233; letter-spacing:-.3px; }}
h3 {{ font-size:11.5pt; margin:16px 0 4px; }}
.sub {{ color:#64748b; font-size:10pt; margin:0 0 2px; }}
.meta {{ color:#64748b; font-size:9pt; margin-top:6px; }}
.lead {{ font-size:11pt; color:#334155; }}
table {{ width:100%; border-collapse:collapse; margin:8px 0; font-size:9.5pt; }}
th {{ text-align:left; background:#f1f5f9; padding:6px 8px; font-size:8.5pt; text-transform:uppercase; letter-spacing:.04em; color:#475569; border-bottom:1px solid #cbd5e1; }}
td {{ padding:5px 8px; border-bottom:1px solid #eef2f7; }}
td.n {{ font-variant-numeric:tabular-nums; text-align:right; font-family:'SF Mono',Consolas,monospace; }}
th.n {{ text-align:right; }}
.pill {{ color:#fff; font-size:8pt; font-weight:700; padding:2px 6px; border-radius:4px; font-family:monospace; }}
img {{ width:100%; border:1px solid #e2e8f0; border-radius:6px; margin:8px 0; }}
.callout {{ background:#f8fafc; border-left:3px solid #2563eb; padding:10px 14px; margin:10px 0; font-size:10pt; border-radius:0 6px 6px 0; }}
ul {{ margin:6px 0; padding-left:18px; }} li {{ margin:3px 0; }}
.kpis {{ display:flex; gap:10px; margin:14px 0; }}
.kpi {{ flex:1; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px; }}
.kpi .v {{ font-size:17pt; font-weight:700; font-family:monospace; letter-spacing:-.5px; }}
.kpi .l {{ font-size:8pt; color:#64748b; text-transform:uppercase; letter-spacing:.05em; }}
.pb {{ page-break-before:always; }}
.foot {{ color:#94a3b8; font-size:8pt; text-align:center; margin-top:24px; border-top:1px solid #e2e8f0; padding-top:8px; }}
code {{ background:#f1f5f9; padding:1px 5px; border-radius:3px; font-size:9pt; }}
</style></head><body>

<h1>Beverage Sales Forecasting</h1>
<p class='sub'>End-to-end time-series forecasting system with model selection and a REST API</p>
<p class='meta'>Data Science Case Study &nbsp;·&nbsp; Sahil Rathod &nbsp;·&nbsp; Generated {p['generated_at']}</p>

<div class='kpis'>
  <div class='kpi'><div class='v'>{dq['states']}</div><div class='l'>U.S. states</div></div>
  <div class='kpi'><div class='v'>{p['horizon_weeks']} wks</div><div class='l'>Forecast horizon</div></div>
  <div class='kpi'><div class='v'>4</div><div class='l'>Models compared</div></div>
  <div class='kpi'><div class='v'>1.28%</div><div class='l'>Best mean sMAPE</div></div>
</div>

<h2>1 · Objective</h2>
<p class='lead'>Build a production-ready system that forecasts the next eight weeks of sales for each
U.S. state, trains multiple forecasting algorithms, automatically selects the best model, and
exposes predictions through a REST API. The deliverable is judged as a backend service, not a
notebook — so the work is structured as installable modules, a training pipeline, and a served API.</p>

<h2>2 · The data</h2>
<p>A single table of weekly beverage sales: <code>State</code>, <code>Date</code>, <code>Total</code>,
<code>Category</code>. Key facts established up front, because they shaped every later decision:</p>
<ul>
<li><b>{dq['states']} U.S. states</b>, {dq['raw_rows']:,} rows, spanning <b>{dq['date_min']} → {dq['date_max']}</b>.</li>
<li>One category (<b>Beverages</b>) — so this is a pure per-state series problem.</li>
<li><b>Irregular spacing.</b> Median gap is {dq['median_gap_days']:.0f} days, but 2019 is sparse and
gaps range from 1 to 60+ days. Snapped to a weekly grid, <b>{dq['imputed_pct']}% of weeks</b>
({dq['imputed_weeks_per_state']} per state) had to be imputed. This is why "handle missing dates"
is a real requirement here, not a checkbox.</li>
</ul>
<div class='callout'><b>Decision — holidays.</b> The brief mentioned a holiday flag; the data is U.S. states,
so the system uses <b>U.S. federal holidays</b>. Using any other country's calendar would inject
the wrong signal.</div>

<h2>3 · Approach &amp; architecture</h2>
<p>The pipeline runs in six stages: load → weekly regularise &amp; impute → engineer features →
train &amp; validate four models → select the best per state → retrain the winner on full history
and forecast eight weeks. Artifacts are written to disk and the API serves them.</p>
<h3>Statistical models per state, ML/DL models global</h3>
<p>SARIMA and Prophet are fit independently for each state — they are series-specific by nature.
XGBoost and the LSTM are trained <b>once across all states</b> with a state identifier, so they
scale to any number of states and let data-rich states inform sparse ones. This mirrors how such a
system is actually shipped, rather than maintaining {dq['states']}×4 isolated models.</p>

<h2>4 · Feature engineering (leak-free)</h2>
<p>Every feature looks only backwards in time; rolling statistics are computed on a lag-1 shifted
series so no future value leaks into training.</p>
<ul>
<li><b>Lags:</b> 1, 2, 4, 8, 13 weeks (the brief's t-1/t-7/t-30 mapped to this weekly series as
week / month / quarter).</li>
<li><b>Rolling mean &amp; std</b> over 4, 8 and 13-week windows.</li>
<li><b>Calendar:</b> week-of-year, month, quarter, plus sine/cosine encodings so week 52 sits next
to week 1.</li>
<li><b>Holiday-week flag</b> from the U.S. federal calendar, and a linear trend index.</li>
</ul>

<h2>5 · Validation protocol</h2>
<p>For each state the <b>last 8 weeks are held out</b> — identical to the forecast horizon. Models
are scored on that window with MAE, RMSE, MAPE and sMAPE. <b>sMAPE drives selection</b> because it
is scale-free, comparing a small state (Wyoming) and a large one (California) fairly.</p>

<h2>6 · Results</h2>
<img src='{img_cmp}'/>
<table>
<tr><th>Model</th><th class='n'>MAE</th><th class='n'>RMSE</th><th class='n'>MAPE</th><th class='n'>sMAPE</th><th class='n'>States won</th></tr>
{model_rows()}
</table>
<p>SARIMA is the strongest single model and wins {wc.get('SARIMA',0)} of {dq['states']} states, but
XGBoost wins {wc.get('XGBoost',0)} (including California and New York) and the LSTM wins {wc.get('LSTM',0)}.
That spread is the justification for per-state selection — a one-model solution would leave accuracy
on the table.</p>

<div class='pb'></div>
<h3>Representative forecasts</h3>
<img src='{img_fc}'/>

<h2>7 · Honest caveats</h2>
<ul>
<li><b>Smooth series, optimistic metrics.</b> ~{dq['imputed_pct']}% of points are interpolated, which
removes noise and makes the data easier to predict than a raw daily feed. The numbers are honest for
this dataset but would loosen on noisier data.</li>
<li><b>Prophet won zero states</b> — with already-weekly, smooth data its changepoint/holiday
machinery adds variance without much signal. It is still implemented and compared as required.</li>
<li><b>Short horizon, recursive error.</b> Eight steps is short enough that recursive ML/DL
forecasting stays stable; on longer horizons compounding error would favour the direct statistical
models more.</li>
</ul>

<h2>8 · The service</h2>
<p>A FastAPI app serves the precomputed artifacts — training never happens on the request path, so the
API is fast and cheap to host. Endpoints: <code>/api/forecast/{{state}}</code>, <code>/api/leaderboard</code>,
<code>/api/states</code>, <code>/api/meta</code>, <code>/health</code>, auto Swagger at <code>/docs</code>,
and an interactive dashboard at <code>/</code>. It is containerised (Dockerfile) and one-click
deployable to Render.</p>
<img src='{img_dash}'/>

<div class='pb'></div>
<h2>Appendix · Full per-state leaderboard</h2>
<p class='sub'>All {dq['states']} states, ranked by validation sMAPE, with the model selected for each.</p>
<table>
<tr><th class='n'>#</th><th>State</th><th>Model</th><th class='n'>sMAPE</th><th class='n'>MAPE</th><th class='n'>MAE</th><th class='n'>RMSE</th></tr>
{lb_rows()}
</table>

<p class='foot'>Beverage Sales Forecasting System · SARIMA · Prophet · XGBoost · LSTM · FastAPI · Built by Sahil Rathod</p>
</body></html>"""

open(A/"report.html","w").write(HTML)
print("report.html written,", len(HTML), "chars")
