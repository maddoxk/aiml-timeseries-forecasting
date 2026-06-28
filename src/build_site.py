"""Render the static dashboard (site/index.html) from real results.json.

Keeps the published numbers in lock-step with the committed backtest output —
no hand-typed metrics. Uses relative asset paths + .nojekyll so it serves
correctly at https://maddoxk.github.io/aiml-timeseries-forecasting/.
"""
from __future__ import annotations

import json

MODELS = ["SeasonalNaive", "ETS", "LSTM", "GRU", "N-BEATS"]
REPO = "aiml-timeseries-forecasting"


def _rows(res):
    r = res["results"]
    best_mae = min(r[m]["MAE"] for m in MODELS)
    out = []
    for m in MODELS:
        d = r[m]
        hl = ' class="best"' if d["MAE"] == best_mae else ""
        out.append(
            f"<tr{hl}><td>{m}</td>"
            f"<td>{d['MAE']:.1f}</td><td>{d['RMSE']:.1f}</td>"
            f"<td>{d['MAPE']:.2f}%</td><td>{d['sMAPE']:.2f}%</td>"
            f"<td>{d['PI_coverage']:.2f}</td><td>{d['PI_width']:.0f}</td></tr>"
        )
    return "\n".join(out)


def build():
    with open("data/results.json") as f:
        res = json.load(f)
    meta = res["meta"]
    r = res["results"]
    best = min(MODELS, key=lambda m: r[m]["MAE"])

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Energy Load Forecasting Dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {{ --bg:#0f1419; --card:#1a2129; --fg:#e6edf3; --muted:#9aa7b4;
           --accent:#58a6ff; --good:#3fb950; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
          background:var(--bg); color:var(--fg); line-height:1.55; }}
  header {{ padding:2.2rem 1.5rem 1.4rem; border-bottom:1px solid #222c36;
            background:linear-gradient(180deg,#11202e,#0f1419); }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:0 1.2rem; }}
  h1 {{ margin:0 0 .3rem; font-size:1.9rem; }}
  h2 {{ margin:2.2rem 0 .8rem; font-size:1.3rem; border-left:3px solid var(--accent);
        padding-left:.6rem; }}
  .sub {{ color:var(--muted); }}
  .links a {{ color:var(--accent); margin-right:1.2rem; text-decoration:none; font-weight:600; }}
  .cards {{ display:flex; flex-wrap:wrap; gap:1rem; margin:1.4rem 0; }}
  .kpi {{ background:var(--card); border:1px solid #222c36; border-radius:10px;
          padding:1rem 1.2rem; flex:1; min-width:150px; }}
  .kpi .v {{ font-size:1.7rem; font-weight:700; color:var(--good); }}
  .kpi .l {{ color:var(--muted); font-size:.85rem; }}
  img {{ width:100%; border-radius:10px; border:1px solid #222c36; background:#fff; }}
  figure {{ margin:1.2rem 0; }} figcaption {{ color:var(--muted); font-size:.88rem; margin-top:.4rem; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card);
           border-radius:10px; overflow:hidden; font-variant-numeric:tabular-nums; }}
  th,td {{ padding:.6rem .7rem; text-align:right; border-bottom:1px solid #222c36; }}
  th:first-child,td:first-child {{ text-align:left; }}
  th {{ background:#222c36; color:var(--fg); font-size:.85rem; }}
  tr.best td {{ color:var(--good); font-weight:700; }}
  footer {{ color:var(--muted); padding:2rem 0; text-align:center; font-size:.85rem; }}
  code {{ background:#222c36; padding:.1rem .35rem; border-radius:4px; }}
</style></head><body>
<header><div class="wrap">
  <h1>Energy Load Forecasting Dashboard</h1>
  <p class="sub">Rolling-origin backtest of classical vs. deep-learning forecasters on
     hourly electricity load. {meta['n_origins']} origins &middot; {meta['horizon']}h
     horizon &middot; {meta['lookback']}h lookback &middot; CPU-trained PyTorch nets.</p>
  <p class="links">
    <a href="https://github.com/maddoxk/{REPO}">GitHub repo</a>
    <a href="report.pdf">Research report (PDF)</a>
  </p>
</div></header>
<div class="wrap">

  <div class="cards">
    <div class="kpi"><div class="v">{r[best]['MAE']:.0f} MW</div>
      <div class="l">Best MAE ({best})</div></div>
    <div class="kpi"><div class="v">{r[best]['MAPE']:.2f}%</div>
      <div class="l">Best MAPE ({best})</div></div>
    <div class="kpi"><div class="v">{r[best]['RMSE']:.0f} MW</div>
      <div class="l">Best RMSE ({best})</div></div>
    <div class="kpi"><div class="v">{r[best]['PI_coverage']*100:.0f}%</div>
      <div class="l">90% PI coverage ({best})</div></div>
  </div>

  <h2>Model comparison</h2>
  <table>
    <thead><tr><th>Model</th><th>MAE (MW)</th><th>RMSE (MW)</th><th>MAPE</th>
      <th>sMAPE</th><th>PI cov.</th><th>PI width (MW)</th></tr></thead>
    <tbody>
{_rows(res)}
    </tbody>
  </table>
  <p class="sub">Lower is better for MAE/RMSE/MAPE/sMAPE and PI width; PI coverage
     should sit near the nominal {int(meta['pi_level']*100)}%. Best MAE row highlighted.</p>
  <figure><img src="figures/model_comparison.png" alt="Model comparison bars">
    <figcaption>Point-error comparison across all five models.</figcaption></figure>

  <h2>Predicted vs. actual</h2>
  <figure><img src="figures/pred_vs_actual.png" alt="Predicted vs actual with PI">
    <figcaption>{best} (best neural model) forecasts vs. actual load over five
      rolling-origin days, with the {int(meta['pi_level']*100)}% prediction interval.</figcaption></figure>

  <h2>Error analysis</h2>
  <figure><img src="figures/error_by_horizon.png" alt="Error by horizon">
    <figcaption>MAE grows with the forecast lead time; neural nets degrade more
      gracefully than the seasonal-naive baseline.</figcaption></figure>

  <h2>Prediction-interval calibration</h2>
  <figure><img src="figures/calibration.png" alt="PI calibration">
    <figcaption>Empirical coverage of each model's {int(meta['pi_level']*100)}% interval
      vs. the nominal target (dashed line).</figcaption></figure>

  <h2>Dataset</h2>
  <figure><img src="figures/series_overview.png" alt="Series overview">
    <figcaption>First 30 days of the reproducible hourly load series, showing daily
      and weekly seasonality. Regenerate with <code>python -m src.data</code>.</figcaption></figure>

</div>
<footer>
  Built by Maddox Krape &middot; MIT License &middot; backtest runtime
  {meta['runtime_sec']:.0f}s on CPU &middot;
  <a href="https://github.com/maddoxk/{REPO}" style="color:var(--accent)">source</a>
</footer>
</body></html>
"""
    with open("site/index.html", "w") as f:
        f.write(html)
    print(f"wrote site/index.html  (best={best}, MAE={r[best]['MAE']:.1f})")


if __name__ == "__main__":
    build()
