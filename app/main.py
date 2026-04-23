"""
ML service HTTP API.

Public:
- POST /api/v1/predict (production)

Internal / premium (disabled by default):
- POST /baseline/predict
- POST /nn/predict
- POST /compare/predict

Best-practice:
- Do not register internal endpoints unless explicitly enabled.
- If enabled, still require an internal token and keep them out of OpenAPI schema.
"""

from __future__ import annotations

import logging
import os

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from app.config import settings
from app.utils.random import set_global_seed
from app.api_v1.predict import router as predict_router
from app.baseline import BaselineInsufficientDataError, run_baseline_on_series
from app.logging_setup import LoggingConfig, configure_logging
from app.middleware import RequestContextMiddleware
from app.nn import ModelNotAvailableError, NnInsufficientDataError, run_nn_forecast
from app.schemas import (
    BaselinePredictRequest,
    BaselinePredictResponse,
    CompareResponse,
    ModelMetrics,
    NnPredictRequest,
    NnPredictResponse,
)
from app.security.internal_key import require_internal_key

configure_logging(LoggingConfig.from_env(default_service="ml"))
logger = logging.getLogger(__name__)

# Initialize reproducibility early (before any model/data code executes).
set_global_seed(settings.global_seed)

app = FastAPI(
    title="Forecast ML API",
    version="0.1.0",
    description=(
        "Service endpoint for generating daily forecasts and persisting them to TimescaleDB.\n\n"
        "Public API: POST /api/v1/predict"
    ),
)
app.add_middleware(RequestContextMiddleware)

# Public production router
app.include_router(predict_router, prefix="/api/v1")


@app.get("/health", include_in_schema=False)
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


def _is_internal_enabled() -> bool:
    """Check feature flag enabling internal endpoints."""
    return os.getenv("ENABLE_INTERNAL_API", "false").strip().lower() == "true"


# Internal / premium endpoints:
# - not registered by default
# - require X-Internal-Token when enabled
# - not included in OpenAPI schema
if _is_internal_enabled():
    @app.post(
        "/baseline/predict",
        response_model=BaselinePredictResponse,
        include_in_schema=False,
        dependencies=[Depends(require_internal_key)],
    )
    def baseline_predict(
        request: Request,
        payload: BaselinePredictRequest,
    ) -> BaselinePredictResponse:
        """
        Run baseline forecast for given asset and period.
        """
        result = run_baseline_on_series(
            ticker=payload.ticker,
            date_from=payload.date_from,
            date_to=payload.date_to,
            horizon=payload.horizon,
            method=payload.method,
        )
        return result


    @app.post(
        "/nn/predict",
        response_model=NnPredictResponse,
        include_in_schema=False,
        dependencies=[Depends(require_internal_key)],
    )
    def nn_predict(
        request: Request,
        payload: NnPredictRequest,
    ) -> NnPredictResponse:
        """Run NN (GRU) forecast for given asset and period."""
        result = run_nn_forecast(
            ticker=payload.ticker,
            date_from=payload.date_from,
            date_to=payload.date_to,
            horizon=payload.horizon,
        )
        return NnPredictResponse(**result)


    @app.post(
        "/compare/predict",
        response_model=CompareResponse,
        include_in_schema=False,
        dependencies=[Depends(require_internal_key)],
    )
    def compare_predict(
        request: Request,
        payload: NnPredictRequest,
    ) -> CompareResponse:
        """Compare baseline and NN (GRU) for the same request window."""
        # 1) Baseline: force the same horizon and period
        baseline_result_obj = run_baseline_on_series(
            ticker=payload.ticker,
            date_from=payload.date_from,
            date_to=payload.date_to,
            horizon=payload.horizon,
        )

        # 2) NN
        nn_result_obj = run_nn_forecast(
            ticker=payload.ticker,
            date_from=payload.date_from,
            date_to=payload.date_to,
            horizon=payload.horizon,
        )

        baseline_result = _as_dict(baseline_result_obj)
        nn_result = _as_dict(nn_result_obj)

        baseline_metrics = ModelMetrics(
            mae=baseline_result.get("mae"),
            mse=baseline_result.get("mse"),
            metrics_available=bool(baseline_result.get("metrics_available", False)),
            metrics_reason=baseline_result.get("metrics_reason"),
            train_count=baseline_result.get("train_count"),
            required_min_train=baseline_result.get("required_min_train"),
        )

        nn_metrics = ModelMetrics(
            mae=nn_result.get("mae"),
            mse=nn_result.get("mse"),
            metrics_available=bool(nn_result.get("metrics_available", False)),
            metrics_reason=nn_result.get("metrics_reason"),
            train_count=nn_result.get("train_count"),
            required_min_train=nn_result.get("required_min_train"),
        )

        # Text summary: keep it short and explainable (no charts)
        summary = _build_compare_summary(baseline_metrics=baseline_metrics, nn_metrics=nn_metrics)

        logger.info(
            "event=compare_completed component=ml_api ticker=%s horizon=%s baseline_mae=%s baseline_mse=%s nn_mae=%s nn_mse=%s",
            payload.ticker,
            payload.horizon,
            str(baseline_metrics.mae),
            str(baseline_metrics.mse),
            str(nn_metrics.mae),
            str(nn_metrics.mse),
        )

        return CompareResponse(
            ticker=payload.ticker,
            **{"from": payload.date_from, "to": payload.date_to},
            horizon=payload.horizon,
            baseline=baseline_metrics,
            nn=nn_metrics,
            summary=summary,
        )


@app.exception_handler(BaselineInsufficientDataError)
def insufficient_data_handler(
    request: Request,
    exc: BaselineInsufficientDataError,
) -> JSONResponse:
    """Convert insufficient data errors into 422 response."""
    logger.info(
        "request_rejected_insufficient_data",
        extra={
            "ticker": exc.ticker,
            "candles_count": exc.candles_count,
            "required_min": exc.required_min,
        },
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "insufficient_data",
            "message": exc.message,
            "ticker": exc.ticker,
            "candles_count": exc.candles_count,
            "required_min": exc.required_min,
        },
    )


@app.exception_handler(Exception)
def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Fallback exception handler."""
    logger.exception("unhandled_exception")
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "message": str(exc)},
    )


@app.exception_handler(NnInsufficientDataError)
def nn_insufficient_data_handler(
    request: Request,
    exc: NnInsufficientDataError,
) -> JSONResponse:
    """Convert NN insufficient data errors into 422 response."""
    logger.info(
        "event=nn_request_rejected_insufficient_data component=ml_api ticker=%s candles_count=%s required_min=%s",
        exc.ticker,
        exc.candles_count,
        exc.required_min,
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "insufficient_data",
            "message": exc.message,
            "ticker": exc.ticker,
            "candles_count": exc.candles_count,
            "required_min": exc.required_min,
        },
    )


@app.exception_handler(ModelNotAvailableError)
def nn_model_not_available_handler(
    request: Request,
    exc: ModelNotAvailableError,
) -> JSONResponse:
    """Convert missing/unloadable model artifact into 503 response."""
    logger.error(
        "event=nn_model_not_available component=ml_api message=%s",
        str(exc),
    )
    return JSONResponse(
        status_code=503,
        content={
            "error": "model_not_available",
            "message": str(exc),
        },
    )


def _as_dict(obj: object) -> dict:
    """Convert Pydantic model or dict-like object to a plain dict."""
    if isinstance(obj, dict):
        return obj

    # Pydantic v2
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        return model_dump()

    # Pydantic v1
    to_dict = getattr(obj, "dict", None)
    if callable(to_dict):
        return to_dict()

    raise TypeError(f"Unsupported response type for conversion to dict: {type(obj)!r}")


def _build_compare_summary(*, baseline_metrics: ModelMetrics, nn_metrics: ModelMetrics) -> str:
    """Build human-readable comparison summary (no charts)."""
    if not baseline_metrics.metrics_available or not nn_metrics.metrics_available:
        return (
            "Metrics are not available for one or both models for this period. "
            "Try increasing the date range to provide enough candles for a meaningful backtest."
        )

    assert baseline_metrics.mae is not None
    assert nn_metrics.mae is not None

    delta = nn_metrics.mae - baseline_metrics.mae
    if abs(delta) < 1e-9:
        return "MAE is equal for baseline and NN on this period."
    if delta < 0:
        return f"NN MAE is lower than baseline by {abs(delta):.6f} on this period."
    return f"NN MAE is higher than baseline by {abs(delta):.6f} on this period."

