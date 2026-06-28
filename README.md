# aiml-timeseries-forecasting

Deep-learning **time-series forecasting** for hourly electricity load, with a
rigorous rolling-origin backtest comparing classical baselines against PyTorch
neural networks — plus prediction-interval calibration, a research report, and a
static forecast dashboard deployed to GitHub Pages.

**Live dashboard:** https://maddoxk.github.io/aiml-timeseries-forecasting/
**Research report (PDF):** [report/report.pdf](report/report.pdf)

> Status: build in progress — metrics and figures are committed from real CPU runs.

## What's inside

- **Reproducible data** (`src/data.py`): a fully-seeded, self-contained hourly
  energy-load series (2 years, daily/weekly/annual seasonality, temperature-driven
  demand, AR(1) noise). Regenerate the exact CSV with `python -m src.data`.
- **Models** (`src/models.py`):
  - `SeasonalNaive` and **ETS** (statsmodels) — classical references
  - **LSTM** and **GRU** sequence-to-one forecasters (PyTorch, small, CPU)
  - a lightweight **N-BEATS**-style residual MLP stack (PyTorch)
- **Rolling-origin backtest** (`src/backtest.py`): expanding-window evaluation,
  MAE / RMSE / MAPE / sMAPE, and 90% prediction-interval coverage + width.
- **Figures** (`src/plots.py`): matplotlib PNGs embedded in the dashboard, README
  and report.
- **Tests** (`tests/`): pytest covering data reproducibility, metrics, windowing
  and model train/predict shapes.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data          # write data/energy_load.csv
python -m src.backtest      # run rolling-origin backtest -> data/results.json
python -m src.plots         # render figures into site/figures/
pytest -q
```

## License

MIT © 2026 Maddox Krape
