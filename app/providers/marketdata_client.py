"""
Marketdata provider client (read API).

Read-side marketdata contract:
- Fetch candles via HTTP only (no direct DB access).
- Convert response into pandas.DataFrame with validated time index.
- Controlled errors: 404 (no data), 400 (bad request), 5xx/timeout (upstream failure).
- Retry: up to 2 retries (total 3 attempts) on timeouts and 5xx.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping

import httpx
import pandas as pd

logger = logging.getLogger(__name__)


class MarketDataError(RuntimeError):
    """Base error for marketdata provider failures."""


class MarketDataNotFoundError(MarketDataError):
    """404 / no candles."""


class MarketDataBadRequestError(MarketDataError):
    """400 / invalid params or contract mismatch."""


class MarketDataUpstreamError(MarketDataError):
    """5xx / timeout / transport errors."""


@dataclass(frozen=True)
class MarketDataClient:
    """HTTP client for marketdata read API."""

    base_url: str
    timeout_seconds: int = 20
    transport: httpx.AsyncBaseTransport | None = None

    async def get_candles_1d_df(
        self,
        *,
        ticker: str,
        asset_type: str,
        exchange: str,
        currency: str,
        date_from: date | None = None,
        date_to: date | None = None,
        limit: int | None = None,
        order: str = "asc",
        response_format: str = "arrays",
    ) -> pd.DataFrame:
        """
        Returns DataFrame with at least: ['ts','close'] and DateTimeIndex by 'ts'.

        Expected marketdata response:
          - format=arrays: {"columns":[...], "data":[[...], ...]}
          - format=objects: {"data":[{...}, ...]}
        """
        url = self.base_url.rstrip("/") + f"/api/v1/candles/1d/{ticker.strip().upper()}"

        params: dict[str, str] = {
            "asset_type": asset_type,
            "exchange": exchange,
            "currency": currency,
            "order": order,
            "format": response_format,
        }
        if date_from is not None:
            params["from"] = date_from.isoformat()
        if date_to is not None:
            params["to"] = date_to.isoformat()
        if limit is not None:
            params["limit"] = str(limit)

        timeout = httpx.Timeout(self.timeout_seconds)

        last_exc: Exception | None = None
        for attempt in range(1, 4):  # 3 attempts total => 2 retries
            try:
                async with httpx.AsyncClient(timeout=timeout, transport=self.transport) as client:
                    resp = await client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                logger.warning(
                    "marketdata_transport_error",
                    extra={
                        "context": {
                            "component": "provider.marketdata",
                            "attempt": attempt,
                            "url": url,
                            "params": params,
                            "error.type": type(exc).__name__,
                            "error.message": str(exc),
                        }
                    },
                )
                if attempt < 3:
                    await asyncio.sleep(0.2 * attempt)
                    continue
                raise MarketDataUpstreamError(f"Marketdata transport error: {exc}") from exc

            if resp.status_code == 404:
                raise MarketDataNotFoundError("No candles found for ticker/range")
            if resp.status_code == 400:
                raise MarketDataBadRequestError(f"Marketdata bad request: {resp.text}")
            if 500 <= resp.status_code <= 599:
                last_exc = MarketDataUpstreamError(f"Marketdata 5xx: {resp.status_code}")
                logger.warning(
                    "marketdata_upstream_5xx",
                    extra={
                        "context": {
                            "component": "provider.marketdata",
                            "attempt": attempt,
                            "status_code": resp.status_code,
                            "url": url,
                            "params": params,
                            "body": resp.text[:500],
                        }
                    },
                )
                if attempt < 3:
                    await asyncio.sleep(0.2 * attempt)
                    continue
                raise MarketDataUpstreamError(
                    f"Marketdata upstream error: status={resp.status_code}"
                )

            if resp.status_code != 200:
                raise MarketDataUpstreamError(f"Unexpected status {resp.status_code}: {resp.text}")

            payload = resp.json()
            rows = _normalize_candles_payload(payload)
            df = pd.DataFrame.from_records(rows)

            return _validate_and_prepare_candles_df(
                df=df,
                date_from=date_from,
                date_to=date_to,
            )

        raise MarketDataUpstreamError(f"Marketdata failed after retries: {last_exc}")


def _normalize_candles_payload(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    # arrays format
    if "columns" in payload and "data" in payload:
        cols = payload.get("columns")
        data = payload.get("data")
        if not isinstance(cols, list) or not isinstance(data, list):
            raise MarketDataBadRequestError("Invalid arrays payload shape")
        out: list[dict[str, Any]] = []
        for row in data:
            if not isinstance(row, list):
                continue
            out.append({str(cols[i]): row[i] for i in range(min(len(cols), len(row)))})
        return out

    # objects format
    if "data" in payload and isinstance(payload["data"], list):
        out2: list[dict[str, Any]] = []
        for item in payload["data"]:
            if isinstance(item, dict):
                out2.append(item)
        return out2

    raise MarketDataBadRequestError("Unsupported marketdata payload format")


def _validate_and_prepare_candles_df(
    *,
    df: pd.DataFrame,
    date_from: date | None,
    date_to: date | None,
) -> pd.DataFrame:
    if df.empty:
        raise MarketDataNotFoundError("No candles found for ticker/range")

    if "ts" not in df.columns:
        raise MarketDataBadRequestError("Missing 'ts' in candles payload")
    if "close" not in df.columns:
        raise MarketDataBadRequestError("Missing 'close' in candles payload")

    df = df.copy()

    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=False)
    if df["ts"].isna().any():
        raise MarketDataBadRequestError("Failed to parse some 'ts' values")

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    if df.empty:
        raise MarketDataNotFoundError("No valid candles after filtering close")

    df = df.sort_values("ts")
    df = df.drop_duplicates(subset=["ts"], keep="last")
    df = df.set_index("ts")

    if not df.index.is_monotonic_increasing:
        raise MarketDataBadRequestError("Candles index is not monotonic increasing")

    # Optional range sanity checks (warnings only)
    if date_from is not None and df.index.min().date() < date_from:
        logger.warning(
            "candles_outside_range_from",
            extra={"context": {"min_ts": str(df.index.min()), "date_from": date_from.isoformat()}},
        )
    if date_to is not None and df.index.max().date() > date_to:
        logger.warning(
            "candles_outside_range_to",
            extra={"context": {"max_ts": str(df.index.max()), "date_to": date_to.isoformat()}},
        )

    return df