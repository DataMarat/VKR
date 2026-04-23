"""
HTTP client for Engine service.

Engine Market Data API (per MarketDataController):
- GET /api/v1/assets/{ticker}/candles
- from/to are ISO-8601 date-time (Instant), e.g. 2023-01-01T00:00:00Z
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, time, timezone
from typing import Any

import httpx

from app.logging_setup import get_request_id

logger = logging.getLogger(__name__)

ENGINE_BASE_URL = os.getenv("ENGINE_BASE_URL", "http://engine:8080")
TIMEOUT_S = float(os.getenv("ENGINE_TIMEOUT_S", "5"))


def _date_to_utc_instant_start(d: date) -> str:
    """Convert date to UTC start-of-day ISO-8601 instant string."""
    dt = datetime.combine(d, time.min, tzinfo=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _date_to_utc_instant_end(d: date) -> str:
    """Convert date to UTC end-of-day ISO-8601 instant string (23:59:59Z)."""
    dt = datetime.combine(d, time(23, 59, 59), tzinfo=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def fetch_candles(
    ticker: str,
    date_from: date,
    date_to: date,
) -> list[dict[str, Any]]:
    """
    Fetch OHLC candles from Engine and return list of candle dicts.

    Returns:
        List of candle objects (each with at least 'close' field).
    """
    url = f"{ENGINE_BASE_URL}/api/v1/assets/{ticker}/candles"
    params = {
        "from": _date_to_utc_instant_start(date_from),
        "to": _date_to_utc_instant_end(date_to),
    }
    headers = {"X-Request-Id": get_request_id()}

    with httpx.Client(timeout=TIMEOUT_S) as client:
        response = client.get(url, params=params, headers=headers)

    logger.info(
        "engine_request_completed",
        extra={
            "method": "GET",
            "url": str(response.request.url),
            "status_code": response.status_code,
        },
    )

    response.raise_for_status()
    payload = response.json()

    # Engine returns CandleSeriesDto: {"ticker": "...", "from": "...", "to": "...", "candles": [...]}
    candles = payload.get("candles", [])
    if not isinstance(candles, list):
        raise ValueError("Engine response: 'candles' is not a list")

    logger.debug(
        "engine_candles_fetched",
        extra={"ticker": ticker, "count": len(candles)},
    )
    return candles
