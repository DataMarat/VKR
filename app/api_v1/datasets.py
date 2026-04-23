from fastapi import APIRouter, HTTPException

from app.builders.time_series_dataset_builder import (
    TimeSeriesDatasetConfig,
    build_time_series_dataset,
)
from app.config import settings
from app.dataset_time_series import DatasetError
from app.providers.marketdata_client import (
    MarketDataClient,
    MarketDataNotFoundError,
    MarketDataUpstreamError,
)
from app.api_v1.schemas_time_series_dataset import (
    TimeSeriesDatasetRequest,
    TimeSeriesDatasetResponse,
)

router = APIRouter(prefix="/api/v1/datasets", tags=["datasets"])


@router.post("/time-series", response_model=TimeSeriesDatasetResponse)
async def build_time_series_dataset_endpoint(
    req: TimeSeriesDatasetRequest,
) -> TimeSeriesDatasetResponse:
    client = MarketDataClient(
        base_url=settings.marketdata_base_url,
        timeout_seconds=settings.marketdata_timeout_seconds,
    )

    cfg = DatasetBuildConfig(
        ticker=req.ticker,
        asset_type=req.asset_type,
        exchange=req.exchange,
        currency=req.currency,
        window_size=req.window_size,
        horizon=req.horizon,
        train_ratio=req.train_ratio,
        val_ratio=req.val_ratio,
        date_from=req.date_from,
        date_to=req.date_to,
        limit=req.limit,
    )

    try:
        ds = await build_time_series_dataset(client=client, cfg=cfg)
    except MarketDataNotFoundError:
        raise HTTPException(status_code=422, detail="Ticker not found or insufficient data")
    except DatasetError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except MarketDataUpstreamError:
        raise HTTPException(status_code=503, detail="Marketdata upstream error")

    return DatasetSprint1Response(
        ticker=req.ticker.upper(),
        window_size=req.window_size,
        horizon=req.horizon,
        train_samples=int(ds.X_train.shape[0]),
        val_samples=int(ds.X_val.shape[0]),
        test_samples=int(ds.X_test.shape[0]),
        X_shape=[int(x) for x in ds.X_train.shape],
        y_shape=[int(y) for y in ds.y_train.shape],
        scaler_mean=ds.scaler_mean,
        scaler_std=ds.scaler_std,
        n_rows_total=ds.n_rows_total,
    )