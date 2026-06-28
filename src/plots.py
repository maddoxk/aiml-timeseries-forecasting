"""Generate matplotlib figures for the dashboard + report.

Reads data/results.json and data/predictions.npz and writes PNGs to
site/figures/ (also referenced by the README and the LaTeX report).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG_DIR = "site/figures"
MODELS = ["SeasonalNaive", "ETS", "LSTM", "GRU", "N-BEATS"]
COLORS = {
    "SeasonalNaive": "#9e9e9e",
    "ETS": "#ff7f0e",
    "LSTM": "#1f77b4",
    "GRU": "#2ca02c",
    "N-BEATS": "#d62728",
}


def _load():
    with open("data/results.json") as f:
        res = json.load(f)
    npz = np.load("data/predictions.npz")
    return res, npz


def plot_pred_vs_actual(res, npz):
    """Best neural model vs actual over a few concatenated origins + PI band."""
    # pick best model by MAE among neural nets
    neural = ["LSTM", "GRU", "N-BEATS"]
    best = min(neural, key=lambda m: res["results"][m]["MAE"])

    actuals = npz["actuals"]
    pred = npz[f"pred_{best}"]
    lo = npz[f"lo_{best}"]
    hi = npz[f"hi_{best}"]

    show = min(5, actuals.shape[0])  # show 5 days
    a = actuals[:show].ravel()
    p = pred[:show].ravel()
    l = lo[:show].ravel()
    h = hi[:show].ravel()
    x = np.arange(len(a))

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.fill_between(x, l, h, color=COLORS[best], alpha=0.18,
                    label=f"{int(res['meta']['pi_level']*100)}% PI")
    ax.plot(x, a, color="#222", lw=1.6, label="Actual")
    ax.plot(x, p, color=COLORS[best], lw=1.6, ls="--", label=f"{best} forecast")
    for d in range(1, show):
        ax.axvline(d * 24, color="#ddd", lw=0.8)
    ax.set_title(f"Predicted vs Actual — {best} (best neural model), "
                 f"{show} rolling-origin days")
    ax.set_xlabel("Hours into evaluation window")
    ax.set_ylabel("Load (MW)")
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    ax.margins(x=0.01)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/pred_vs_actual.png", dpi=130)
    plt.close(fig)
    return best


def plot_model_comparison(res):
    """Grouped bar chart of MAE / RMSE / MAPE per model."""
    r = res["results"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric in zip(axes, ["MAE", "RMSE", "MAPE"]):
        vals = [r[m][metric] for m in MODELS]
        bars = ax.bar(range(len(MODELS)), vals,
                      color=[COLORS[m] for m in MODELS])
        ax.set_title(metric + (" (%)" if metric == "MAPE" else " (MW)"))
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS, rotation=30, ha="right", fontsize=8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7)
    fig.suptitle("Model comparison (rolling-origin backtest)")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/model_comparison.png", dpi=130)
    plt.close(fig)


def plot_error_by_horizon(res, npz):
    """MAE as a function of forecast horizon step (1..H) per model."""
    actuals = npz["actuals"]
    H = actuals.shape[1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for m in MODELS:
        pred = npz[f"pred_{m}"]
        mae_h = np.mean(np.abs(actuals - pred), axis=0)
        ax.plot(np.arange(1, H + 1), mae_h, marker="o", ms=3,
                color=COLORS[m], label=m)
    ax.set_title("Error growth by forecast horizon")
    ax.set_xlabel("Horizon step (hours ahead)")
    ax.set_ylabel("MAE (MW)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/error_by_horizon.png", dpi=130)
    plt.close(fig)


def plot_calibration(res):
    """Empirical PI coverage vs nominal target."""
    r = res["results"]
    target = res["meta"]["pi_level"]
    cov = [r[m]["PI_coverage"] for m in MODELS]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(range(len(MODELS)), cov, color=[COLORS[m] for m in MODELS])
    ax.axhline(target, color="k", ls="--", lw=1.2,
               label=f"nominal {int(target*100)}%")
    for b, v in zip(bars, cov):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Empirical coverage")
    ax.set_ylim(0, 1.05)
    ax.set_title("Prediction-interval calibration")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/calibration.png", dpi=130)
    plt.close(fig)


def plot_series_overview():
    """Snapshot of the raw series (one month) to show seasonality."""
    from .data import generate

    df = generate().iloc[: 24 * 30]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(df["timestamp"], df["load_mw"], color="#1f77b4", lw=0.9)
    ax.set_title("Energy load — first 30 days (daily + weekly seasonality)")
    ax.set_ylabel("Load (MW)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/series_overview.png", dpi=130)
    plt.close(fig)


def main():
    res, npz = _load()
    plot_series_overview()
    best = plot_pred_vs_actual(res, npz)
    plot_model_comparison(res)
    plot_error_by_horizon(res, npz)
    plot_calibration(res)
    print(f"figures written to {FIG_DIR}/ (best neural model: {best})")


if __name__ == "__main__":
    main()
