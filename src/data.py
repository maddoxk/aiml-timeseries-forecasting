"""Reproducible energy-load time series.

We synthesize a realistic hourly electricity-load series (in MW) with:
- daily + weekly seasonality,
- an annual trend,
- temperature-driven demand (heating/cooling), and
- autocorrelated noise.

The generator is fully seeded so the bundled CSV (data/energy_load.csv) is
byte-reproducible: anyone can regenerate the exact same data with
`python -m src.data`. This keeps the repo self-contained (no external download).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 1234
N_HOURS = 24 * 365 * 2  # two years of hourly data


def generate(seed: int = SEED, n_hours: int = N_HOURS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n_hours, freq="h")
    t = np.arange(n_hours)

    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy()

    # Daily double-peak load shape (morning + evening).
    daily = (
        0.6 * np.sin(2 * np.pi * (hour - 8) / 24)
        + 0.4 * np.sin(2 * np.pi * (hour - 19) / 12)
    )
    # Weekday vs weekend.
    weekly = np.where(dow < 5, 0.0, -0.25)
    # Annual heating/cooling: high in winter & summer, low in spring/autumn.
    annual = 0.5 * np.cos(2 * np.pi * (doy - 15) / 365)
    cooling = 0.35 * np.cos(2 * np.pi * (doy - 200) / 365)
    # Slow growth trend.
    trend = 0.00002 * t

    # Synthetic temperature (deg C) drives an additional demand component.
    temp = (
        12
        - 12 * np.cos(2 * np.pi * (doy - 15) / 365)
        + 4 * np.sin(2 * np.pi * (hour - 15) / 24)
        + rng.normal(0, 1.5, n_hours)
    )
    # U-shaped demand response to temperature around ~18C comfort point.
    temp_demand = 0.015 * (temp - 18) ** 2

    base = 4.0
    signal = base + daily + weekly + annual + cooling + trend + temp_demand

    # AR(1) autocorrelated noise.
    noise = np.zeros(n_hours)
    eps = rng.normal(0, 0.08, n_hours)
    for i in range(1, n_hours):
        noise[i] = 0.7 * noise[i - 1] + eps[i]

    load = (signal + noise) * 1000.0  # scale to MW-ish magnitude
    load = np.clip(load, 500, None)

    return pd.DataFrame({"timestamp": idx, "load_mw": load, "temp_c": temp})


def main() -> None:
    df = generate()
    df.to_csv("data/energy_load.csv", index=False)
    print(
        f"wrote data/energy_load.csv  rows={len(df)}  "
        f"mean={df.load_mw.mean():.1f}MW  "
        f"range=[{df.load_mw.min():.0f},{df.load_mw.max():.0f}]"
    )


if __name__ == "__main__":
    main()
