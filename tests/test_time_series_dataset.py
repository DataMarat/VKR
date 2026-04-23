import numpy as np
import pandas as pd
import pytest

from app.dataset_time_series import TimeSeriesScaler, create_windows, time_split


def test_create_windows_shapes():
    s = pd.Series([1, 2, 3, 4, 5, 6, 7])
    X, y = create_windows(s, window_size=3, horizon=2)
    # n_samples = 7 - (3+2) + 1 = 3
    assert X.shape == (3, 3)
    assert y.shape == (3, 2)
    assert np.allclose(X[0], [1, 2, 3])
    assert np.allclose(y[0], [4, 5])


def test_time_split_strict_order():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    df = pd.DataFrame({"close": np.arange(10)}, index=idx)
    train, val, test = time_split(df, train_ratio=0.6, val_ratio=0.2)

    assert len(train) == 6
    assert len(val) == 2
    assert len(test) == 2

    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()


def test_scaler_fit_on_train_only_no_leakage_signal():
    """
    Construct a series where test has a very different mean.
    If scaler were fit on full data, mean would shift.
    """
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    close = np.array([1, 1, 1, 1, 1, 1, 100, 100, 100, 100], dtype=float)
    df = pd.DataFrame({"close": close}, index=idx)

    train, val, test = time_split(df, train_ratio=0.6, val_ratio=0.2)

    scaler = TimeSeriesScaler().fit(train["close"])
    # train mean should be 1
    assert abs(scaler.mean_ - 1.0) < 1e-9

    # transform test: if mean=1, z-scores should be very large positive
    z_test = scaler.transform(test["close"]).to_numpy(dtype=float)
    assert np.all(z_test > 10.0)


def test_no_leakage_windows_respect_horizon():
    """
    Ensure windows do not include future target values in X.
    """
    s = pd.Series(np.arange(1, 21, dtype=float))  # 1..20
    window_size = 5
    horizon = 3
    X, y = create_windows(s, window_size=window_size, horizon=horizon)

    # For sample 0:
    # X = 1..5, y = 6..8
    assert np.allclose(X[0], [1, 2, 3, 4, 5])
    assert np.allclose(y[0], [6, 7, 8])

    # Check that last element of X is immediately before first element of y
    assert np.allclose(X[:, -1] + 1.0, y[:, 0])
