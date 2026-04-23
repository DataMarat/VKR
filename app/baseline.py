"""
Baseline forecasting methods (model layer).

This module is intentionally I/O-free:
- it does not fetch market data,
- it does not know about HTTP, FastAPI, or external services.

Its responsibility is pure forecasting logic on an in-memory time series.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from statistics import mean
from typing import Optional, Sequence
from app.metrics import compute_metrics
from app.schemas import BaselineMethod, BaselinePredictResponse

logger = logging.getLogger(__name__)


BASELINE_MODEL_VERSION = "baseline-v1"


@dataclass(frozen=True)
class BaselineInsufficientDataError(Exception):
    """Raised when there is not enough input data to build a baseline forecast."""

    candles_count: int
    required_min: int
    message: str

    def __str__(self) -> str:
        return self.message


def naive_forecast(series: Sequence[float], horizon: int) -> list[float]:
    """Naive persistence: repeat last observed value across the whole horizon."""
    last_value = float(series[-1])
    return [last_value for _ in range(horizon)]


def moving_average_forecast(series: Sequence[float], horizon: int, window: int = 5) -> list[float]:
    """Moving average: constant forecast equal to the mean of the last `window` values."""
    window = min(window, len(series))
    avg = float(mean(series[-window:]))
    return [avg for _ in range(horizon)]


def calculate_errors(y_true: Sequence[float], y_pred: Sequence[float]) -> tuple[float, float]:
    """Compute MAE and MSE for aligned sequences."""
    errors = [float(yt) - float(yp) for yt, yp in zip(y_true, y_pred)]
    mae = float(mean(abs(e) for e in errors))
    mse = float(mean(e**2 for e in errors))
    return mae, mse


def _resolve_method(request_method: Optional[str]) -> BaselineMethod:
    """Resolve baseline method from request or env default."""
    if request_method in ("naive", "moving_average"):
        return request_method  # type: ignore[return-value]

    env_method = os.getenv("BASELINE_METHOD", "naive").strip().lower()
    if env_method == "moving_average":
        return "moving_average"
    return "naive"


def _resolve_ma_window(request_window: Optional[int]) -> int:
    """
    Resolve MA window from request param or env.
    Must be integer >= 2.
    """
    if request_window is not None:
        return max(int(request_window), 2)

    raw = os.getenv("BASELINE_MA_WINDOW", "5").strip()
    try:
        v = int(raw)
    except Exception:
        v = 5
    return max(v, 2)


def _predict(
        method: BaselineMethod,
        series: Sequence[float],
        horizon: int,
        *,
        ma_window: int
    ) -> list[float]:
    """Dispatch prediction by selected baseline method."""
    if method == "moving_average":
        return moving_average_forecast(series, horizon, window=ma_window)
    return naive_forecast(series, horizon)


def run_baseline_on_series(
    *,
    series: Sequence[float],
    horizon: int,
    method: Optional[str] = None,
    ma_window: Optional[int] = None,
) -> BaselinePredictResponse:
    """
    Run baseline forecast on the provided time series.

    Metrics are computed via a simple in-period backtest when possible:
    - y_true = last `horizon` values
    - train = series[:-horizon]
    - y_pred = forecast(train, horizon)
    """
    closes = [float(x) for x in series if x is not None]

    if len(closes) < 2:
        msg = f"Not enough data for baseline forecast: candles_count={len(closes)} required_min=2"
        raise BaselineInsufficientDataError(
            candles_count=len(closes),
            required_min=2,
            message=msg,
        )

    resolved_method: BaselineMethod = _resolve_method(method)
    resolved_ma_window = _resolve_ma_window(ma_window)

    # Forecast values for output (based on full series up to the anchor date).
    values = _predict(resolved_method, closes, horizon, ma_window=resolved_ma_window)

    # Backtest-style metrics (optional)
    required_min_train = 2
    metrics_available = False
    metrics_reason: Optional[str] = None

    mae = mse = None  # legacy
    rmse = mape = directional_accuracy = None
    mape_policy: Optional[str] = None
    directional_accuracy_def: Optional[str] = None

    train_count: int = max(len(closes) - horizon, 0)

    if len(closes) >= horizon + required_min_train:
        train = closes[:-horizon]
        y_true = closes[-horizon:]
        train_count = len(train)

        if len(train) >= required_min_train:
            y_pred = _predict(resolved_method, train, horizon, ma_window=resolved_ma_window)

            # legacy
            mae, mse = calculate_errors(y_true, y_pred)

            # extended metrics
            y_prev = [train[-1]] + list(y_true[:-1])
            r = compute_metrics(y_true=y_true, y_pred=y_pred, y_prev=y_prev)

            rmse = r.rmse
            mape = r.mape
            directional_accuracy = r.directional_accuracy
            mape_policy = r.mape_policy
            directional_accuracy_def = r.directional_accuracy_def

            metrics_available = True
        else:
            metrics_reason = "not_enough_history_for_metrics"
    else:
        metrics_reason = "not_enough_candles_for_train_and_horizon"

    logger.info(
        "baseline_forecast_completed",
        extra={
            "event": "baseline_forecast_completed",
            "context": {
                "method": resolved_method,
                "horizon": horizon,
                "ma_window": resolved_ma_window if resolved_method == "moving_average" else None,
                "candles_count": len(closes),
                "metrics_available": metrics_available,
                "metrics_reason": metrics_reason,
                "train_count": train_count,
                "required_min_train": required_min_train,
            },
        },
    )

    return BaselinePredictResponse(
        values=values,
        method=resolved_method,
        mae=mae,
        mse=mse,
        rmse=rmse,
        mape=mape,
        directional_accuracy=directional_accuracy,
        mape_policy=mape_policy,
        directional_accuracy_def=directional_accuracy_def,
        ma_window=resolved_ma_window if resolved_method == "moving_average" else None,
        metrics_available=metrics_available,
        metrics_reason=metrics_reason,
        train_count=train_count,
        required_min_train=required_min_train,
    )