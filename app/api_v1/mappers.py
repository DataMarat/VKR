"""API mappers (DTO builders).

Convert internal forecast objects into payloads expected by external services,
such as marketdata ingest API.
"""

from __future__ import annotations

from typing import Any

from app.forecast_mock import AssetKey, ForecastPoint, ForecastRun


def build_predictions_items(
    *,
    asset: AssetKey,
    base_date: date,
    model: str,
    run_id: str,
    run: ForecastRun,
    points: list[ForecastPoint],
) -> list[dict[str, Any]]:
    """Convert generated forecast into marketdata ingest items.

    NOTE:
    - We keep external key name `model_version` for storage/contract stability.
    - Internal field name remains `ml_model_version` (avoid Pydantic v2 'model_' warnings).
    """
    issued_at = run.issued_at.isoformat()

    items: list[dict[str, Any]] = []
    for point in points:
        horizon_days = (point.target_date - base_date).days + 1
        items.append(
            {
                # Asset identity
                "exchange": asset.exchange,
                "asset_name": asset.asset_name,
                "currency": asset.currency,

                # Point identity
                "ts": point.target_date.isoformat(),
                "horizon_days": horizon_days,
                "model": model,
                "issued_at": issued_at,
                "run_id": run_id,

                # IMPORTANT: keep external key
                "model_version": run.ml_model_version,

                # Values
                "y": float(point.y),
                "y_low": float(point.y_low),
                "y_high": float(point.y_high),
            }
        )

    return items
