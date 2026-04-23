"""
Utilities for leakage-safe time-series dataset preparation.

Includes:
- create_windows(series, window_size, horizon)
- time_split(df, train_ratio, val_ratio)
- TimeSeriesScaler fit on train only
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


class DatasetError(RuntimeError):
    """Controlled dataset building error (invalid inputs / insufficient data)."""


def split_indices(
    n_rows: int,
    *,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, int]:
    """
    Return canonical split boundaries for ordered holdout splitting.

    The project uses round(...) instead of plain int(...) so that boundaries stay
    stable in the presence of floating-point artifacts such as
    int(24.999999999) -> 24.

    Returned values:
    - train_end: exclusive upper bound for train
    - val_end: exclusive upper bound for validation
    """
    if n_rows <= 0:
        raise DatasetError("n_rows must be > 0")
    if not 0.0 < train_ratio < 1.0:
        raise DatasetError("train_ratio must be in (0, 1)")
    if not 0.0 <= val_ratio < 1.0:
        raise DatasetError("val_ratio must be in [0, 1)")
    if train_ratio + val_ratio >= 1.0:
        raise DatasetError("train_ratio + val_ratio must be < 1")

    train_end = int(round(n_rows * train_ratio))
    val_end = int(round(n_rows * (train_ratio + val_ratio)))

    if train_end < 1:
        raise DatasetError("train split too small")
    if val_end >= n_rows:
        raise DatasetError("test split too small")

    return train_end, val_end


def create_windows(
    series: pd.Series,
    *,
    window_size: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build supervised windows from a univariate time series.

    X shape: (n_samples, window_size)
    y shape: (n_samples, horizon)

    No leakage: for each sample i,
      X uses [i : i+window_size)
      y uses [i+window_size : i+window_size+horizon)
    """
    if window_size <= 0:
        raise DatasetError("window_size must be > 0")
    if horizon <= 0:
        raise DatasetError("horizon must be > 0")

    if not isinstance(series, pd.Series):
        raise DatasetError("series must be pandas.Series")

    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[~np.isnan(values)]

    needed = window_size + horizon
    if values.size < needed:
        raise DatasetError(
            f"Insufficient data for windows: need >= {needed}, got {values.size}"
        )

    n_samples = values.size - needed + 1
    X = np.empty((n_samples, window_size), dtype=float)
    y = np.empty((n_samples, horizon), dtype=float)

    for i in range(n_samples):
        X[i, :] = values[i : i + window_size]
        y[i, :] = values[i + window_size : i + window_size + horizon]

    return X, y


def time_split(
    df: pd.DataFrame,
    *,
    train_ratio: float,
    val_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by time order: train | val | test.
    Expects df already time-ordered. Will enforce sorting by index.

    Ratios:
      train = train_ratio
      val   = val_ratio
      test  = remainder
    """
    if df is None or df.empty:
        raise DatasetError("df is empty")

    df2 = df.sort_index()

    train_end, val_end = split_indices(
        len(df2),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    train_df = df2.iloc[:train_end].copy()
    val_df = df2.iloc[train_end:val_end].copy()
    test_df = df2.iloc[val_end:].copy()

    return train_df, val_df, test_df


@dataclass
class TimeSeriesScaler:
    """
    Simple standard scaler for a single column.
    Fit must be called on train only to avoid leakage.
    """

    mean_: float | None = None
    std_: float | None = None

    def fit(self, series: pd.Series) -> "TimeSeriesScaler":
        x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
        if x.size == 0:
            raise DatasetError("cannot fit scaler on empty series")
        mean = float(np.mean(x))
        std = float(np.std(x))
        if std == 0.0:
            std = 1.0
        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, series: pd.Series) -> pd.Series:
        if self.mean_ is None or self.std_ is None:
            raise DatasetError("scaler is not fitted")
        x = pd.to_numeric(series, errors="coerce")
        return (x - self.mean_) / self.std_

    def fit_transform(self, series: pd.Series) -> pd.Series:
        return self.fit(series).transform(series)