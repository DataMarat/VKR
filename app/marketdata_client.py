"""app.marketdata_client

HTTP client for the Marketdata service (candles read API).

Endpoints (public):
- GET /api/v1/candles/1d/{ticker}

The Marketdata API requires query parameters:
- asset_type
- exchange
- currency

The response format may be either:
- format=arrays: {"columns": [...], "data": [[...], ...]}
- format=objects: {"data": [{...}, ...]}

This module normalizes both into a list of dicts with keys matching column names.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import date
from typing import Any, Iterable

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


try:
    from app.logging_setup import get_request_id  # type: ignore
except Exception:  # pragma: no cover
    get_request_id = None  # type: ignore[assignment]


def _get_request_id() -> str | None:
    if get_request_id is None:
        return None
    try:
        rid = get_request_id()  # type: ignore[misc]
        return rid if rid and rid != "-" else None
    except Exception:
        return None


async def fetch_candles_1d(
    *,
    ticker: str,
    asset_type: str,
    exchange: str,
    currency: str,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int | None = None,
    order: str = "asc",
    response_format: str = "objects",
    request_id: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch 1d candles from marketdata and return a normalized list of dicts.

    Args:
        ticker: Asset ticker/symbol.
        asset_type: Asset class (e.g. stocks, cryptos).
        exchange: Exchange code (e.g. moex, binance).
        currency: ISO 4217 currency code.
        date_from: Start date (inclusive).
        date_to: End date (inclusive).
        limit: API limit.
        order: asc|desc.
        response_format: objects|arrays. We request objects by default.
        request_id: Optional request-id for log correlation.

    Returns:
        List of candle dicts with at least: ts, close (if present).
    """

    base = settings.marketdata_base_url.rstrip("/")
    url_path = f"/api/v1/candles/1d/{ticker}"
    full_url = f"{base}{url_path}"

    params: dict[str, str] = {
        "asset_type": asset_type,
        "exchange": exchange,
        "currency": currency,
        "order": order,
        "format": response_format,
    }
    if date_from is not None:
        params["from"] = str(date_from)
    if date_to is not None:
        params["to"] = str(date_to)
    if limit is not None:
        params["limit"] = str(limit)

    headers: dict[str, str] = {}
    rid = _get_request_id()
    if rid:
        headers[settings.request_id_header] = rid

    # Note: keep timeout object for potential later use / debugging.
    timeout = httpx.Timeout(settings.marketdata_timeout_seconds)

    started = time.perf_counter()
    logger.info(
        "upstream_http_call",
        extra={
            "event": "upstream_http_call",
            "context": {
                "component": "connector.marketdata",
                "http.method": "GET",
                "http.path": full_url,
                "ticker": ticker,
                "asset_type": asset_type,
                "exchange": exchange,
                "currency": currency,
                "date_from": str(date_from) if date_from else None,
                "date_to": str(date_to) if date_to else None,
                "limit": limit,
                "order": order,
                "format": response_format,
            },
        },
    )

    try:
        # NOTE: This is a synchronous client inside an async function. Kept as-is per request.
        with httpx.Client(timeout=httpx.Timeout(settings.marketdata_timeout_seconds)) as client:
            resp = client.get(full_url, params=params, headers=headers)
    except Exception as exc:
        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.exception(
            "upstream_http_call_transport_failed",
            extra={
                "event": "upstream_http_call_transport_failed",
                "context": {
                    "component": "connector.marketdata",
                    "http.method": "GET",
                    "http.path": full_url,
                    "duration_ms": duration_ms,
                    "ticker": ticker,
                    "asset_type": asset_type,
                    "exchange": exchange,
                    "currency": currency,
                    "error.type": type(exc).__name__,
                    "error.message": str(exc),
                },
            },
        )
        raise

    duration_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "upstream_http_call_completed",
        extra={
            "event": "upstream_http_call_completed",
            "context": {
                "component": "connector.marketdata",
                "http.method": "GET",
                "http.path": full_url,
                "http.status": resp.status_code,
                "duration_ms": duration_ms,
                "ticker": ticker,
                "asset_type": asset_type,
                "exchange": exchange,
                "currency": currency,
            },
        },
    )

    # Log upstream error body (and a few headers) to make 4xx/5xx diagnosable from logs.
    if resp.status_code >= 400:
        body_preview = (resp.text or "")[:2000]
        # Avoid dumping all headers; keep only useful ones.
        content_type = resp.headers.get("content-type")
        request_id_upstream = resp.headers.get(settings.request_id_header.lower()) or resp.headers.get(
            settings.request_id_header
        )

        logger.warning(
            "upstream_http_call_failed",
            extra={
                "event": "upstream_http_call_failed",
                "context": {
                    "component": "connector.marketdata",
                    "http.method": "GET",
                    "http.path": full_url,
                    "http.status": resp.status_code,
                    "duration_ms": duration_ms,
                    "ticker": ticker,
                    "asset_type": asset_type,
                    "exchange": exchange,
                    "currency": currency,
                    "response.content_type": content_type,
                    "response.request_id": request_id_upstream,
                    "body_preview": body_preview,
                },
            },
        )

    resp.raise_for_status()

    try:
        payload = resp.json()
    except Exception as exc:
        body_preview = (resp.text or "")[:2000]
        logger.exception(
            "upstream_http_invalid_json",
            extra={
                "event": "upstream_http_invalid_json",
                "context": {
                    "component": "connector.marketdata",
                    "http.method": "GET",
                    "http.path": full_url,
                    "http.status": resp.status_code,
                    "duration_ms": duration_ms,
                    "ticker": ticker,
                    "asset_type": asset_type,
                    "exchange": exchange,
                    "currency": currency,
                    "error.type": type(exc).__name__,
                    "error.message": str(exc),
                    "body_preview": body_preview,
                },
            },
        )
        raise

    candles: list[dict[str, Any]] = []

    # marketdata supports both formats; normalize to list[dict]
    if payload.get("data") is None:
        logger.warning(
            "upstream_empty_payload",
            extra={
                "context": {
                    "event": "upstream_http_empty_data",
                    "component": "connector.marketdata",
                    "http.method": "GET",
                    "http.path": full_url,
                    "http.status": resp.status_code,
                    "duration_ms": duration_ms,
                    "ticker": ticker,
                    "asset_type": asset_type,
                    "exchange": exchange,
                    "currency": currency,
                    "payload.keys": list(payload.keys())[:50],
                }
            },
        )
        return candles

    # arrays format
    if response_format == "arrays" and payload.get("columns") and isinstance(payload.get("data"), list):
        cols = [str(c) for c in payload["columns"]]
        for row in payload["data"]:
            if not isinstance(row, list):
                continue
            candles.append({cols[i]: row[i] for i in range(min(len(cols), len(row)))})
        return candles

    # objects format
    if isinstance(payload.get("data"), list):
        for item in payload["data"]:
            if isinstance(item, dict):
                candles.append(item)

    return candles


def ingest_predictions_1d(
    *,
    asset_type: str,
    items: Iterable[dict[str, Any]],
) -> int:
    """Persist forecast points via marketdata internal ingest API.

    The exact storage schema is owned by marketdata. ML sends normalized items
    with identifiers and forecast values.

    Returns:
        Number of rows written (as reported by marketdata).
    """

    base = settings.marketdata_base_url.rstrip("/")
    url_path = "/api/v1/ingest/predictions/1d"
    full_url = f"{base}{url_path}"

    headers = {
        "X-API-Key": settings.marketdata_ingest_api_key,
        "Content-Type": "application/json",
    }
    rid = _get_request_id()
    if rid:
        headers[settings.request_id_header] = rid

    body = {"asset_type": asset_type, "items": list(items)}

    started = time.perf_counter()
    logger.info(
        "upstream_http_call",
        extra={
            "event": "upstream_http_call",
            "context": {
                "component": "connector.marketdata",
                "http.method": "POST",
                "http.path": full_url,
                "asset_type": asset_type,
                "items_count": len(body["items"]),
            },
        },
    )

    with httpx.Client(timeout=httpx.Timeout(settings.marketdata_timeout_seconds)) as client:
        resp = client.post(full_url, headers=headers, json=body)

    duration_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "upstream_http_call_completed",
        extra={
            "event": "upstream_http_call_completed",
            "context": {
                "component": "connector.marketdata",
                "http.method": "POST",
                "http.path": full_url,
                "http.status": resp.status_code,
                "duration_ms": duration_ms,
                "asset_type": asset_type,
                "items_count": len(body["items"]),
            },
        },
    )
    if resp.status_code >= 400:
        body_preview = resp.text
        if len(body_preview) > 2000:
            body_preview = body_preview[:2000] + "...<truncated>"

        logger.error(
            "upstream_http_call_failed",
            extra={
                "event": "upstream_http_call_failed",
                "context": {
                    "component": "connector.marketdata",
                    "http.method": "POST",
                    "http.path": full_url,
                    "http.status": resp.status_code,
                    "asset_type": asset_type,
                    "items_count": len(body["items"]),
                    "response_body": body_preview,
                },
            },
        )

    resp.raise_for_status()
    payload = resp.json()
    written = payload.get("written")
    return int(written) if written is not None else 0
