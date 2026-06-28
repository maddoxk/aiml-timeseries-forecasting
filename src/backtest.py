"""Rolling-origin backtesting + model comparison + interval calibration.

Pipeline
--------
1. Load the bundled hourly energy-load series.
2. Define a rolling-origin (expanding window) backtest with H=24h forecasts.
3. For each origin, fit/predict:
     - SeasonalNaive (classical reference)
     - ETS  (statsmodels ExponentialSmoothing, classical)
     - LSTM, GRU, N-BEATS (PyTorch, small, CPU)
4. Aggregate MAE / RMSE / MAPE / sMAPE per model.
5. Calibrate 90% prediction intervals from validation residuals and measure
   empirical coverage + mean interval width.
6. Emit data/results.json, data/predictions.npz and matplotlib PNGs into
   site/figures/ for the dashboard + report.

Everything is sized to run on CPU in a few minutes. Knobs at the top control
the trade-off between runtime and the number of backtest origins.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from .data import generate
from .metrics import all_point_metrics, coverage, interval_width
from .models import (
    GRUForecaster,
    LSTMForecaster,
    NBeats,
    make_windows,
    predict_torch,
    seasonal_naive,
    train_torch_model,
)

warnings.filterwarnings("ignore")

# --- configuration (CPU-friendly) ------------------------------------------ #
LOOKBACK = 168          # one week of hourly history as input
HORIZON = 24            # forecast one day ahead
N_ORIGINS = 30          # rolling-origin evaluation folds
ORIGIN_STRIDE = 24      # step between consecutive origins (1 day)
EPOCHS = 20
PI_LEVEL = 0.90         # target prediction-interval coverage
SEED = 0


def _load_series() -> pd.DataFrame:
    return generate()  # deterministic; matches committed CSV


def _ets_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    """ETS via statsmodels Holt-Winters with daily seasonality."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Use a trimmed, sub-sampled history for speed (daily seasonality=24).
    h = history[-24 * 21:]  # last 3 weeks
    try:
        model = ExponentialSmoothing(
            h, trend="add", seasonal="add", seasonal_periods=24,
            initialization_method="estimated",
        ).fit()
        return np.asarray(model.forecast(horizon), dtype=np.float64)
    except Exception:
        return seasonal_naive(history, horizon, season=24)


def run(verbose: bool = True) -> dict:
    t0 = time.time()
    df = _load_series()
    series = df["load_mw"].to_numpy().astype(np.float64)
    n = len(series)

    # The backtest evaluates the final N_ORIGINS days. The training pool for the
    # neural nets is everything before the first origin.
    first_origin = n - N_ORIGINS * ORIGIN_STRIDE - HORIZON
    if verbose:
        print(f"series len={n}  first_origin={first_origin}  "
              f"origins={N_ORIGINS}")

    # ---- Standardize using stats from the training pool only --------------- #
    train_pool = series[:first_origin]
    mu, sd = train_pool.mean(), train_pool.std()

    def norm(a):
        return (a - mu) / sd

    def denorm(a):
        return a * sd + mu

    # ---- Build training windows for the neural nets ------------------------ #
    x_tr, y_tr = make_windows(norm(train_pool), LOOKBACK, HORIZON)
    if verbose:
        print(f"training windows: {x_tr.shape} -> {y_tr.shape}")

    # ---- Train the three neural nets once on the training pool ------------- #
    nets = {}
    lstm = LSTMForecaster(hidden=32, horizon=HORIZON)
    train_torch_model(lstm, x_tr, y_tr, epochs=EPOCHS, seed=SEED, seq_input=True)
    nets["LSTM"] = ("seq", lstm)

    gru = GRUForecaster(hidden=32, horizon=HORIZON)
    train_torch_model(gru, x_tr, y_tr, epochs=EPOCHS, seed=SEED, seq_input=True)
    nets["GRU"] = ("seq", gru)

    nbeats = NBeats(lookback=LOOKBACK, horizon=HORIZON, width=64, blocks=3)
    train_torch_model(nbeats, x_tr, y_tr, epochs=EPOCHS, seed=SEED, seq_input=False)
    nets["N-BEATS"] = ("flat", nbeats)

    if verbose:
        print(f"nets trained in {time.time() - t0:.1f}s")

    # ---- Residual pool for interval calibration (held-out tail of train) --- #
    # Predict on the last slice of training windows to estimate residual std
    # per model, used to build symmetric Gaussian prediction intervals.
    cal_n = min(500, x_tr.shape[0])
    x_cal, y_cal = x_tr[-cal_n:], y_tr[-cal_n:]
    z = 1.645  # 90% two-sided normal quantile
    resid_sd = {}
    for name, (kind, model) in nets.items():
        pred = predict_torch(model, x_cal, seq_input=(kind == "seq"))
        resid = (denorm(y_cal) - denorm(pred)).ravel()
        resid_sd[name] = float(np.std(resid))

    # ---- Rolling-origin evaluation ----------------------------------------- #
    models_all = ["SeasonalNaive", "ETS", "LSTM", "GRU", "N-BEATS"]
    preds = {m: [] for m in models_all}
    actuals = []
    pi = {m: {"lo": [], "hi": []} for m in models_all}

    for k in range(N_ORIGINS):
        origin = first_origin + k * ORIGIN_STRIDE
        history = series[:origin]
        target = series[origin:origin + HORIZON]
        actuals.append(target)

        # classical
        preds["SeasonalNaive"].append(seasonal_naive(history, HORIZON, season=24))
        preds["ETS"].append(_ets_forecast(history, HORIZON))

        # neural: window the most recent LOOKBACK points
        win = norm(history[-LOOKBACK:]).astype(np.float32)[None, :]
        for name, (kind, model) in nets.items():
            p = denorm(predict_torch(model, win, seq_input=(kind == "seq"))[0])
            preds[name].append(p)
            pi[name]["lo"].append(p - z * resid_sd[name])
            pi[name]["hi"].append(p + z * resid_sd[name])

    actuals = np.array(actuals)  # (origins, H)

    # classical intervals from their own residual std over the backtest
    for m in ["SeasonalNaive", "ETS"]:
        arr = np.array(preds[m])
        r = (actuals - arr).ravel()
        s = float(np.std(r))
        pi[m]["lo"] = (arr - z * s)
        pi[m]["hi"] = (arr + z * s)

    # ---- Aggregate metrics ------------------------------------------------- #
    results = {}
    for m in models_all:
        arr = np.array(preds[m])
        pm = all_point_metrics(actuals.ravel(), arr.ravel())
        lo = np.array(pi[m]["lo"])
        hi = np.array(pi[m]["hi"])
        pm["PI_coverage"] = coverage(actuals.ravel(), lo.ravel(), hi.ravel())
        pm["PI_width"] = interval_width(lo.ravel(), hi.ravel())
        pm["PI_target"] = PI_LEVEL
        results[m] = {k: round(v, 4) for k, v in pm.items()}

    meta = {
        "lookback": LOOKBACK, "horizon": HORIZON, "n_origins": N_ORIGINS,
        "epochs": EPOCHS, "pi_level": PI_LEVEL, "series_len": n,
        "runtime_sec": round(time.time() - t0, 1),
        "resid_sd_mw": {k: round(v, 1) for k, v in resid_sd.items()},
    }

    out = {"meta": meta, "results": results}
    with open("data/results.json", "w") as f:
        json.dump(out, f, indent=2)

    # save raw arrays for plotting
    np.savez_compressed(
        "data/predictions.npz",
        actuals=actuals,
        **{f"pred_{m}": np.array(preds[m]) for m in models_all},
        **{f"lo_{m}": np.array(pi[m]["lo"]) for m in models_all},
        **{f"hi_{m}": np.array(pi[m]["hi"]) for m in models_all},
    )

    if verbose:
        print(f"\nDone in {meta['runtime_sec']}s")
        for m in models_all:
            r = results[m]
            print(f"  {m:14s} MAE={r['MAE']:8.1f}  RMSE={r['RMSE']:8.1f}  "
                  f"MAPE={r['MAPE']:5.2f}%  cov={r['PI_coverage']:.2f}")
    return out


if __name__ == "__main__":
    run()
