"""
Pydantic schemas for ML service API.
"""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


BaselineMethod = Literal["naive", "moving_average"]


class BaselinePredictRequest(BaseModel):
    """Request schema for baseline forecast."""

    ticker: str = Field(..., json_schema_extra={"examples": ["SBER"]})
    date_from: date = Field(..., alias="from")
    date_to: date = Field(..., alias="to")
    horizon: int = Field(..., ge=1, le=30)
    method: Optional[BaselineMethod] = None

    model_config = ConfigDict(populate_by_name=True)


class BaselinePredictResponse(BaseModel):
    """Response schema for baseline forecast."""

    values: list[float]
    method: BaselineMethod

    # Legacy fields kept for backward compatibility with older internal clients.
    mae: Optional[float] = None
    mse: Optional[float] = None

    # Extended evaluation metrics.
    rmse: Optional[float] = None
    mape: Optional[float] = None
    directional_accuracy: Optional[float] = None

    # documentation for reproducibility
    mape_policy: Optional[str] = None
    directional_accuracy_def: Optional[str] = None

    # moving average params (only when method == moving_average)
    ma_window: Optional[int] = None

    # diagnostics
    metrics_available: bool = False
    metrics_reason: Optional[str] = None
    train_count: Optional[int] = None
    required_min_train: Optional[int] = None


class NnPredictRequest(BaseModel):
    """Request schema for NN (GRU) forecast."""

    ticker: str = Field(..., json_schema_extra={"examples": ["SBER"]})
    date_from: date = Field(..., alias="from")
    date_to: date = Field(..., alias="to")
    horizon: int = Field(..., ge=1, le=30)

    model_config = ConfigDict(populate_by_name=True)


class NnPredictResponse(BaseModel):
    """Response schema for NN (GRU) forecast."""

    values: list[float]
    ml_model_type: Literal["gru"]

    mae: Optional[float] = None
    mse: Optional[float] = None

    metrics_available: bool = False
    metrics_reason: Optional[str] = None
    train_count: Optional[int] = None
    required_min_train: Optional[int] = None

    artifact_window_size: int
    artifact_horizon: int


class ModelMetrics(BaseModel):
    """Standardized metrics block."""

    mae: Optional[float] = None
    mse: Optional[float] = None
    metrics_available: bool = False
    metrics_reason: Optional[str] = None
    train_count: Optional[int] = None
    required_min_train: Optional[int] = None


class CompareResponse(BaseModel):
    """Baseline vs NN comparison for the same request window."""

    ticker: str
    date_from: date = Field(..., alias="from")
    date_to: date = Field(..., alias="to")
    horizon: int

    baseline: ModelMetrics
    nn: ModelMetrics

    summary: str

    model_config = ConfigDict(populate_by_name=True)
