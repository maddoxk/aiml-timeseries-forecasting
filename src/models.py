"""Forecasting models.

Three families are compared:

1. Classical baselines (statsmodels): seasonal naive and ETS / SARIMA-style.
2. RNNs in PyTorch: an LSTM and a GRU sequence-to-one forecaster.
3. A lightweight N-BEATS-style fully-connected residual stack.

All nets are deliberately SMALL so a full rolling-origin backtest finishes on
CPU in a couple of minutes.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# PyTorch neural forecasters
# --------------------------------------------------------------------------- #
class LSTMForecaster(nn.Module):
    """Sequence-to-one LSTM. Predicts the next `horizon` steps."""

    def __init__(self, input_size: int = 1, hidden: int = 32,
                 layers: int = 1, horizon: int = 24):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, F)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])  # (B, horizon)


class GRUForecaster(nn.Module):
    """Sequence-to-one GRU."""

    def __init__(self, input_size: int = 1, hidden: int = 32,
                 layers: int = 1, horizon: int = 24):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class _NBeatsBlock(nn.Module):
    """One N-BEATS block: shared FC stack producing backcast + forecast."""

    def __init__(self, lookback: int, horizon: int, width: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(lookback, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
        )
        self.backcast = nn.Linear(width, lookback)
        self.forecast = nn.Linear(width, horizon)

    def forward(self, x: torch.Tensor):
        h = self.body(x)
        return self.backcast(h), self.forecast(h)


class NBeats(nn.Module):
    """Lightweight N-BEATS-style residual stack (generic basis)."""

    def __init__(self, lookback: int, horizon: int = 24,
                 width: int = 64, blocks: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_NBeatsBlock(lookback, horizon, width) for _ in range(blocks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, lookback)
        if x.dim() == 3:  # (B, L, 1) -> (B, L)
            x = x[..., 0]
        residual = x
        forecast = torch.zeros(x.size(0), self.blocks[0].forecast.out_features,
                               device=x.device)
        for block in self.blocks:
            back, fore = block(residual)
            residual = residual - back
            forecast = forecast + fore
        return forecast


# --------------------------------------------------------------------------- #
# Windowing helpers
# --------------------------------------------------------------------------- #
def make_windows(series: np.ndarray, lookback: int, horizon: int):
    """Build (N, lookback) inputs and (N, horizon) targets."""
    xs, ys = [], []
    n = len(series)
    for i in range(n - lookback - horizon + 1):
        xs.append(series[i:i + lookback])
        ys.append(series[i + lookback:i + lookback + horizon])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_torch_model(model: nn.Module, x: np.ndarray, y: np.ndarray,
                      epochs: int = 25, lr: float = 1e-3, batch: int = 128,
                      seed: int = 0, seq_input: bool = True) -> nn.Module:
    """Train a torch forecaster on windowed data (CPU)."""
    torch.manual_seed(seed)
    model.train()
    xt = torch.from_numpy(x)
    if seq_input and xt.dim() == 2:
        xt = xt.unsqueeze(-1)  # (N, L, 1)
    yt = torch.from_numpy(y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()  # MAE-style training, robust to peaks
    n = xt.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            pred = model(xt[idx])
            loss = loss_fn(pred, yt[idx])
            loss.backward()
            opt.step()
    return model


def predict_torch(model: nn.Module, x: np.ndarray, seq_input: bool = True) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(x.astype(np.float32))
    if seq_input and xt.dim() == 2:
        xt = xt.unsqueeze(-1)
    with torch.no_grad():
        return model(xt).numpy()


# --------------------------------------------------------------------------- #
# Classical baseline: seasonal naive (used as a simple, strong reference)
# --------------------------------------------------------------------------- #
def seasonal_naive(history: np.ndarray, horizon: int, season: int = 24) -> np.ndarray:
    """Forecast = value from one season ago, tiled across the horizon."""
    out = np.empty(horizon, dtype=np.float64)
    for h in range(horizon):
        out[h] = history[-season + (h % season)]
    return out
