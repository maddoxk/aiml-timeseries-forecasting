"""Unit tests for data, metrics, models and windowing."""
import numpy as np
import pytest

from src import metrics
from src.data import generate
from src.models import (
    GRUForecaster,
    LSTMForecaster,
    NBeats,
    make_windows,
    predict_torch,
    seasonal_naive,
    train_torch_model,
)


def test_data_is_reproducible():
    a = generate(n_hours=24 * 30)
    b = generate(n_hours=24 * 30)
    assert np.allclose(a["load_mw"].to_numpy(), b["load_mw"].to_numpy())
    assert (a["load_mw"] > 0).all()
    assert {"timestamp", "load_mw", "temp_c"} <= set(a.columns)


def test_metrics_zero_error():
    y = np.array([100.0, 200.0, 300.0])
    assert metrics.mae(y, y) == 0.0
    assert metrics.rmse(y, y) == 0.0
    assert metrics.mape(y, y) == pytest.approx(0.0)


def test_metrics_known_values():
    y = np.array([10.0, 20.0])
    p = np.array([12.0, 18.0])
    assert metrics.mae(y, p) == pytest.approx(2.0)
    assert metrics.rmse(y, p) == pytest.approx(2.0)
    assert metrics.mape(y, p) == pytest.approx(((0.2 + 0.1) / 2) * 100)


def test_coverage_full_and_empty():
    y = np.array([1.0, 2.0, 3.0])
    assert metrics.coverage(y, y - 1, y + 1) == 1.0
    assert metrics.coverage(y, y + 5, y + 6) == 0.0


def test_make_windows_shapes():
    s = np.arange(100, dtype=np.float32)
    x, y = make_windows(s, lookback=10, horizon=5)
    assert x.shape == (86, 10)
    assert y.shape == (86, 5)
    # window content correctness
    assert np.array_equal(x[0], s[0:10])
    assert np.array_equal(y[0], s[10:15])


def test_seasonal_naive_repeats_last_season():
    hist = np.concatenate([np.zeros(24), np.arange(24, dtype=float)])
    out = seasonal_naive(hist, horizon=24, season=24)
    assert np.array_equal(out, np.arange(24, dtype=float))


@pytest.mark.parametrize("ctor,seq", [
    (lambda: LSTMForecaster(hidden=8, horizon=4), True),
    (lambda: GRUForecaster(hidden=8, horizon=4), True),
    (lambda: NBeats(lookback=12, horizon=4, width=16, blocks=2), False),
])
def test_torch_model_trains_and_predicts(ctor, seq):
    s = np.sin(np.linspace(0, 20, 400)).astype(np.float32)
    x, y = make_windows(s, lookback=12, horizon=4)
    model = ctor()
    train_torch_model(model, x, y, epochs=2, seed=0, seq_input=seq)
    pred = predict_torch(model, x[:5], seq_input=seq)
    assert pred.shape == (5, 4)
    assert np.isfinite(pred).all()
