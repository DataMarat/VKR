"""API schemas (Pydantic v2).

External JSON keys:
- model_version

Request contract:
- date_from is required
- date_to is optional if horizon_days is provided
- if horizon_days is not provided, date_to is required
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ApiModel(BaseModel):
    """Base API model with consistent config for Pydantic v2."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
    )


class AssetRef(ApiModel):
    asset_type: str = Field(default="stocks", min_length=1)
    exchange: str = Field(..., min_length=1)
    asset_name: str = Field(..., min_length=1)
    currency: str = Field(default="RUB", min_length=1)


class PredictRequest(ApiModel):
    # Forecast starts from this date (can be past/today/future).
    date_from: date

    # Optional alternative to horizon_days. If provided, horizon_days will be derived.
    date_to: Optional[date] = None

    asset: AssetRef

    # Forecast length in days starting from date_from INCLUSIVELY.
    horizon_days: Optional[int] = Field(default=None, ge=1, le=3650)

    model: str = Field(default="baseline", min_length=1)

    @model_validator(mode="after")
    def _fill_date_to(self) -> "PredictRequest":
        # If date_to is omitted, derive it from horizon_days
        if self.date_to is None:
            self.date_to = self.date_from + timedelta(days=self.horizon_days - 1)
            return self

        # If both provided, enforce consistency (fail fast)
        expected = self.date_from + timedelta(days=self.horizon_days - 1)
        if self.date_to != expected:
            raise ValueError(
                f"date_to must equal date_from + horizon_days - 1; got date_to={self.date_to}, expected={expected}"
            )
        return self


class PredictPoint(ApiModel):
    ts: date
    y: float
    y_low: float
    y_high: float


class PredictResponse(ApiModel):
    # External key: model_version
    # Internal: ml_model_version
    ml_model_version: str = Field(..., alias="model_version")

    model: str
    asset: AssetRef
    date_from: date
    date_to: date
    issued_at: datetime

    points: list[PredictPoint]
    diagnostics: Optional[dict] = None

    horizon_days: int | None = None
    written: int | None = None
    run_id: str | None = None
