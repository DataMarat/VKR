from datetime import date
from typing import Optional

from pydantic import BaseModel, Field


class TimeSeriesDatasetRequest(BaseModel):
    ticker: str = Field(..., examples=["SBER"])

    asset_type: str = "stocks"
    exchange: str = "MOEX"
    currency: str = "RUB"

    window_size: int = 30
    horizon: int = 5

    train_ratio: float = 0.7
    val_ratio: float = 0.15

    date_from: Optional[date] = None
    date_to: Optional[date] = None
    limit: Optional[int] = None


class TimeSeriesDatasetResponse(BaseModel):
    ticker: str

    window_size: int
    horizon: int

    train_samples: int
    val_samples: int
    test_samples: int

    X_shape: list[int]
    y_shape: list[int]

    scaler_mean: float
    scaler_std: float

    n_rows_total: int