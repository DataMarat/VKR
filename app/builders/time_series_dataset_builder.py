"""
Dataset builder (additive).

Builds windows for train/val/test from marketdata candles:
- fetch close series via MarketDataClient (provider)
- strict time split
- fit scaler on train only, transform all splits
- create windows on each split separately (no cross-split leakage)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from app.dataset_time_series import DatasetError, TimeSeriesScaler, create_windows, time_split
from app.providers.marketdata_client import MarketDataClient


@dataclass(frozen=True)
class DatasetBuildConfig:
    """
    Configuration for building a leakage-safe time-series dataset.

    The builder fetches daily candles from marketdata, performs a strict
    chronological split into train/validation/test segments, fits the scaler
    on the train split only, and creates supervised windows separately inside
    each split to avoid cross-split leakage.
    """
    ticker: str
    asset_type: str = "stock"
    exchange: str = "MOEX"
    currency: str = "RUB"

    window_size: int = 30
    horizon: int = 5

    train_ratio: float = 0.7
    val_ratio: float = 0.15

    date_from: date | None = None
    date_to: date | None = None
    limit: int | None = None


@dataclass(frozen=True)
class BuiltDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler_mean: float
    scaler_std: float
    n_rows_total: int


async def build_time_series_dataset(
    *,
    client: MarketDataClient,
    cfg: DatasetBuildConfig,
) -> BuiltDataset:
    df = await client.get_candles_1d_df(
        ticker=cfg.ticker,
        asset_type=cfg.asset_type,
        exchange=cfg.exchange,
        currency=cfg.currency,
        date_from=cfg.date_from,
        date_to=cfg.date_to,
        limit=cfg.limit,
        order="asc",
        response_format="arrays",
    )

    if "close" not in df.columns:
        raise DatasetError("marketdata df missing close")

    # Keep only close as series (index is ts already)
    close = df["close"].astype(float)
    df_close = pd.DataFrame({"close": close})

    train_df, val_df, test_df = time_split(df_close, train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)

    scaler = TimeSeriesScaler().fit(train_df["close"])

    train_scaled = scaler.transform(train_df["close"])
    val_scaled = scaler.transform(val_df["close"])
    test_scaled = scaler.transform(test_df["close"])

    # Windows built inside each split separately => no cross-split leakage
    X_train, y_train = create_windows(train_scaled, window_size=cfg.window_size, horizon=cfg.horizon)
    X_val, y_val = create_windows(val_scaled, window_size=cfg.window_size, horizon=cfg.horizon)
    X_test, y_test = create_windows(test_scaled, window_size=cfg.window_size, horizon=cfg.horizon)

    return BuiltDataset(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler_mean=float(scaler.mean_),
        scaler_std=float(scaler.std_),
        n_rows_total=int(len(df_close)),
    )