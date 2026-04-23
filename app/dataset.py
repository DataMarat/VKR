"""
Dataset preparation utilities.

Responsibilities:
- Fetch candles via the Marketdata service.
- Build supervised dataset using sliding windows.
- Save dataset to a local file (CSV).
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from app.marketdata_client import fetch_candles_1d

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SupervisedDataset:
    """A simple container for supervised learning dataset."""

    x: list[list[float]]
    y: list[list[float]]


def fetch_candle_closes(
    ticker: str,
    date_from: date,
    date_to: date,
    *,
    asset_type: str = "stocks",
    exchange: str = "moex",
    currency: str = "RUB",
) -> list[float]:
    """
    Fetch candles from Marketdata and extract close prices as floats.

    Args:
        ticker: Asset ticker.
        date_from: Start date (inclusive).
        date_to: End date (inclusive).

    Returns:
        Close prices in chronological order.
    """
    candles = fetch_candles_1d(
        ticker=ticker,
        asset_type=asset_type,
        exchange=exchange,
        currency=currency,
        date_from=date_from,
        date_to=date_to,
        order="asc",
        response_format="arrays",
    )

    closes: list[float] = []
    for c in candles:
        if "close" not in c or c["close"] is None:
            continue
        closes.append(float(c["close"]))

    logger.info(
        "dataset_candles_fetched",
        extra={
            "ticker": ticker,
            "asset_type": asset_type,
            "exchange": exchange,
            "currency": currency,
            "count": len(closes),
            "from": str(date_from),
            "to": str(date_to),
        },
    )
    return closes


def build_windows(
    values: list[float],
    window_size: int,
    horizon: int,
) -> SupervisedDataset:
    """
    Build supervised dataset using sliding window.

    For each i:
      X_i = values[i : i+window_size]
      Y_i = values[i+window_size : i+window_size+horizon]

    Constraints:
      - window_size >= 1
      - horizon >= 1
      - len(values) must be >= window_size + horizon

    Args:
        values: Time series values in chronological order.
        window_size: Number of past observations in each feature window.
        horizon: Number of future steps to predict.

    Returns:
        SupervisedDataset with x and y lists.

    Raises:
        ValueError: if inputs are invalid or not enough data.
    """
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    required_min = window_size + horizon
    if len(values) < required_min:
        raise ValueError(
            f"Not enough values to build windows: count={len(values)} required_min={required_min}"
        )

    x: list[list[float]] = []
    y: list[list[float]] = []

    max_i = len(values) - (window_size + horizon) + 1
    for i in range(max_i):
        x.append(values[i : i + window_size])
        y.append(values[i + window_size : i + window_size + horizon])

    logger.info(
        "dataset_windows_built",
        extra={
            "values_count": len(values),
            "window_size": window_size,
            "horizon": horizon,
            "samples": len(x),
        },
    )
    return SupervisedDataset(x=x, y=y)


def save_dataset_csv(
    dataset: SupervisedDataset,
    out_path: Path,
) -> None:
    """
    Save supervised dataset into CSV file.

    Columns:
      x_0..x_{window-1}, y_0..y_{horizon-1}

    Args:
        dataset: Supervised dataset.
        out_path: Output CSV file path.

    Raises:
        ValueError: if dataset is empty or inconsistent.
    """
    if not dataset.x or not dataset.y:
        raise ValueError("Dataset is empty")

    if len(dataset.x) != len(dataset.y):
        raise ValueError("Dataset x and y have different lengths")

    window_size = len(dataset.x[0])
    horizon = len(dataset.y[0])

    header = [f"x_{i}" for i in range(window_size)] + [f"y_{i}" for i in range(horizon)]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for row_x, row_y in zip(dataset.x, dataset.y):
            writer.writerow(list(row_x) + list(row_y))

    logger.info(
        "dataset_saved",
        extra={"path": str(out_path), "samples": len(dataset.x), "window_size": window_size, "horizon": horizon},
    )


def iter_rows(dataset: SupervisedDataset) -> Iterable[list[float]]:
    """Yield dataset rows (x followed by y)."""
    for row_x, row_y in zip(dataset.x, dataset.y):
        yield list(row_x) + list(row_y)
