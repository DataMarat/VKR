"""Mock forecast generator.

This module provides:
- small internal domain models (AssetKey, ForecastRun, ForecastPoint)
- a simple mock/baseline forecast generator that works from candle arrays
  (no direct DB access).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any
import math
import os
from statistics import mean, stdev
from app.utils.rounding import round_price


@dataclass(frozen=True)
class AssetKey:
    asset_type: str
    exchange: str
    asset_name: str
    currency: str


@dataclass(frozen=True)
class ForecastPoint:
    target_date: date
    y: float
    y_low: float
    y_high: float


@dataclass(frozen=True)
class ForecastRun:
    issued_at: datetime
    ml_model_version: str

    candles_count: int
    cold_start: bool

    # optional metadata
    selected_model_name: str = "baseline"
    selected_model_version: str | None = None


class InsufficientDataError(Exception):
    """Raised when not enough candle data for forecast."""
    pass


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _extract_close_series(candles: list[dict[str, Any]]) -> list[float]:
    """Try to extract close prices from different possible candle formats."""
    closes: list[float] = []
    for row in candles:
        # most common
        if "close" in row:
            closes.append(float(row["close"]))
            continue
        # sometimes arrays or other naming
        if "c" in row:
            closes.append(float(row["c"]))
            continue
    return closes


def generate_mock_forecast(
    *,
    candles: list[dict[str, Any]],
    date_from: date,
    horizon_days: int,
) -> tuple[ForecastRun, list[ForecastPoint], dict[str, Any]]:
    """Generate a simple baseline forecast from candles.

    Returns: (run, points, diagnostics)
    """
    closes = _extract_close_series(candles)
    if len(closes) < 6:
        raise InsufficientDataError(f"Need >= 6 candles, got {len(closes)}")

    # Configurable lookback for drift/vol estimation
    lookback = int(os.getenv("BASELINE_DRIFT_WINDOW", "20"))
    lookback = max(5, min(lookback, len(closes) - 1))

    tail = closes[-(lookback + 1) :]
    # log-returns: ln(Pt / Pt-1)
    log_returns: list[float] = []
    for i in range(1, len(tail)):
        p0 = float(tail[i - 1])
        p1 = float(tail[i])
        if p0 <= 0.0 or p1 <= 0.0:
            continue
        log_returns.append(math.log(p1 / p0))

    if len(log_returns) < 2:
        # fallback to constant if something is off (should be rare)
        mu = 0.0
        sigma = 0.0
    else:
        mu = mean(log_returns)
        sigma = stdev(log_returns)

    last_close = float(closes[-1])
    last_log_price = math.log(last_close) if last_close > 0.0 else 0.0

    issued_at = _now_utc()
    run = ForecastRun(
        issued_at=issued_at,
        ml_model_version="baseline-drift-v1",
        candles_count=len(closes),
        cold_start=False,
        selected_model_name="baseline",
        selected_model_version="drift-v1",
    )

    # 95% interval by default
    z = float(os.getenv("BASELINE_Z", "1.96"))

    points: list[ForecastPoint] = []
    for i in range(horizon_days):
        target_date = date_from + timedelta(days=i)
        t = i + 1  # "steps ahead" for uncertainty scaling
        log_y = last_log_price + mu * t
        y = math.exp(log_y)

        band = z * sigma * math.sqrt(t)
        y_low = math.exp(log_y - band)
        y_high = math.exp(log_y + band)

        points.append(
            ForecastPoint(target_date=target_date,
                          y=round_price(float(y)),
                          y_low=round_price(float(y_low)),
                          y_high=round_price(float(y_high))
                          )
        )

    diagnostics = {
        "source": "mock",
        "method": "baseline_drift",
        "candles_count": len(closes),
        "last_close": last_close,
        "lookback": lookback,
        "mu_log_return": mu,
        "sigma_log_return": sigma,
        "z": z,
        "from": date_from.isoformat(),
        "to": target_date.isoformat(),
        "horizon_days": horizon_days,
    }

    return run, points, diagnostics
