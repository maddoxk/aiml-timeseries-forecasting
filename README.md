# aiml-timeseries-forecasting

Deep-learning **time-series forecasting** for hourly electricity load, with a
rigorous rolling-origin backtest comparing classical baselines against PyTorch
neural networks — plus prediction-interval calibration, a research report, and a
static forecast dashboard deployed to GitHub Pages.

**Live dashboard:** https://maddoxk.github.io/aiml-timeseries-forecasting/
**Research report (PDF):** [report/report.pdf](report/report.pdf)

![Predicted vs actual](site/figures/pred_vs_actual.png)

## Results (real CPU run, 30 rolling origins, 24h horizon)

| Model | MAE (MW) | RMSE (MW) | MAPE | sMAPE | 90% PI cov. | PI width (MW) |
|-------|---------:|----------:|-----:|------:|------------:|--------------:|
| SeasonalNaive | 810.0 | 1033.9 | 9.68% | 9.64% | 0.89 | 3399 |
| ETS (Holt-Winters) | 637.6 | 800.1 | 7.69% | 7.59% | 0.92 | 2632 |
| LSTM | 628.0 | 788.4 | 7.45% | 7.45% | 0.83 | 2132 |
| **GRU** | **624.4** | **783.7** | **7.40%** | **7.41%** | **0.83** | **2133** |
| N-BEATS | 629.1 | 794.9 | 7.44% | 7.48% | 0.81 | 2062 |

The best neural model (**GRU**) reaches **MAE 624.4 MW / MAPE 7.40%**, a **22.9%**
MAE reduction over the seasonal-naive baseline and an edge over a tuned ETS model.
All three neural nets are small and CPU-trained; the full experiment (train +
backtest) runs in **~340 s on CPU**.

> Calibration note (truthful finding): the simple Gaussian residual-based 90%
> intervals are slightly **under-covered** for the neural nets (0.81–0.83 vs. the
> 0.90 target), while ETS sits near nominal (0.92). Conformal intervals are listed
> as future work in the report.

![Model comparison](site/figures/model_comparison.png)
![Error by horizon](site/figures/error_by_horizon.png)
![Calibration](site/figures/calibration.png)

## What's inside

- **Reproducible data** (`src/data.py`): a fully-seeded, self-contained hourly
  energy-load series (2 years = 17,520 points; daily/weekly/annual seasonality,
  temperature-driven demand, AR(1) noise). Regenerate the exact CSV with
  `python -m src.data`.
- **Models** (`src/models.py`):
  - `SeasonalNaive` and **ETS** (statsmodels Holt-Winters) — classical references
  - **LSTM** and **GRU** sequence-to-one forecasters (PyTorch, hidden=32, CPU)
  - a lightweight **N-BEATS**-style residual MLP stack (PyTorch, 3 blocks)
- **Rolling-origin backtest** (`src/backtest.py`): expanding-window evaluation
  (30 origins, 168h lookback, 24h horizon), MAE / RMSE / MAPE / sMAPE, and 90%
  prediction-interval coverage + width. Inputs standardized using train-pool
  statistics only (no look-ahead leakage).
- **Figures** (`src/plots.py`) and **dashboard** (`src/build_site.py`): matplotlib
  PNGs and a static HTML dashboard, both driven directly from `data/results.json`.
- **Report** (`report/build_report.py` → `report/report.tex` → `report/report.pdf`):
  a research write-up compiled with tectonic; all metrics injected from the real
  results file (no hand-typed numbers).
- **Tests** (`tests/`): pytest covering data reproducibility, metrics, windowing
  and model train/predict shapes.

## Architecture

```
data.py ──▶ data/energy_load.csv          (seeded, reproducible)
   │
backtest.py ─▶ trains LSTM/GRU/N-BEATS once on the pre-backtest pool
   │           ─▶ rolling-origin eval of all 5 models (24h horizon)
   │           ─▶ data/results.json + data/predictions.npz
   ├─▶ plots.py       ─▶ site/figures/*.png
   ├─▶ build_site.py  ─▶ site/index.html  (deployed to GitHub Pages)
   └─▶ build_report.py ─▶ report/report.tex ─▶ (tectonic) report/report.pdf
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data          # write data/energy_load.csv
python -m src.backtest      # rolling-origin backtest -> data/results.json (~340s CPU)
python -m src.plots         # render figures into site/figures/
python -m src.build_site    # render the dashboard from results.json
python report/build_report.py && tectonic -X compile report/report.tex --outdir report
pytest -q
```

## Tech stack

Python 3.12 · PyTorch (CPU) · statsmodels · NumPy · pandas · scikit-learn ·
matplotlib · pytest · LaTeX (tectonic) · GitHub Actions → GitHub Pages.

## License

MIT © 2026 Maddox Krape
