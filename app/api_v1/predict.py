from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.baseline import run_baseline_on_series
from app.config import ARTIFACTS_DIR
from app.models.rnn_artifact import load_artifact

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

router = APIRouter()


class PredictRequest(BaseModel):
    model_type: str = Field(..., description="baseline | nn")
    model_name: str = Field(..., description="For baseline: naive | moving_average")
    ticker: str
    horizon_days: int = Field(..., ge=1, le=30)
    window_size: int = Field(default=60, ge=5, le=365)
    closes: list[float] = Field(..., min_length=5)
    model_version: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    ticker: str
    model_type: str
    model_name: str
    horizon_days: int
    predicted_prices: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


def _ensure_torch() -> None:
    """Raise a clear runtime error when PyTorch is unavailable."""
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")


def _resolve_artifact_dir(ticker: str, model_version: str) -> Path:
    return ARTIFACTS_DIR / "models" / ticker.upper() / model_version


def _make_inference_window(*, closes: list[float], window_size: int) -> np.ndarray:
    """Build a single inference window from the latest close prices."""
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if len(closes) < window_size:
        raise ValueError(
            f"insufficient closes for inference window: need >= {window_size}, got {len(closes)}"
        )

    window = np.asarray(closes[-window_size:], dtype=np.float32).reshape(1, window_size, 1)
    return window


def _predict_with_nn(request: PredictRequest) -> tuple[list[float], dict[str, Any]]:
    """Generate a neural-network forecast from a persisted price-based artifact.

    This helper validates the request, loads the saved NN artifact, reconstructs
    the inference window from the latest close prices, applies the artifact's
    train-time scaling parameters, runs the model in inference mode, and converts
    the predicted values back to the original price scale.

    The function expects the artifact to be trained in the ``price`` target space.
    It returns both the predicted price path and auxiliary metadata required for
    traceability and downstream inspection.
    """

    _ensure_torch()

    if not request.model_version:
        raise HTTPException(status_code=400, detail="model_version is required for nn predictions")

    artifact_dir = _resolve_artifact_dir(request.ticker, request.model_version)
    if not artifact_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=f"artifact not found for ticker={request.ticker} model_version={request.model_version}",
        )

    model, meta = load_artifact(art_dir=artifact_dir)

    target_space = str(meta.get("target_space", "")).lower()
    if target_space != "price":
        raise HTTPException(
            status_code=400,
            detail=f"unsupported target_space={target_space!r}; expected 'price'",
        )

    artifact_window_size = int(meta["window_size"])
    artifact_horizon_days = int(meta["horizon_days"])
    feature_mean = float(meta["feature_mean"])
    feature_std = float(meta["feature_std"])

    if request.window_size != artifact_window_size:
        raise HTTPException(
            status_code=400,
            detail=(
                f"window_size mismatch: request={request.window_size}, "
                f"artifact={artifact_window_size}"
            ),
        )
    if request.horizon_days != artifact_horizon_days:
        raise HTTPException(
            status_code=400,
            detail=(
                f"horizon_days mismatch: request={request.horizon_days}, "
                f"artifact={artifact_horizon_days}"
            ),
        )
    if feature_std <= 1e-12:
        raise HTTPException(status_code=500, detail="artifact feature_std is too small")

    try:
        x_window = _make_inference_window(
            closes=request.closes,
            window_size=artifact_window_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    x_scaled = ((x_window - feature_mean) / feature_std).astype(np.float32)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(x_tensor).cpu().numpy()[0]

    predicted_prices = (y_pred_scaled * feature_std + feature_mean).astype(np.float64).tolist()

    metadata = {
        "model_version": str(meta["model_version"]),
        "target_space": target_space,
        "window_size": artifact_window_size,
        "horizon_days": artifact_horizon_days,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
    }
    return predicted_prices, metadata


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    model_type = request.model_type.strip().lower()
    model_name = request.model_name.strip().lower()

    if model_type == "baseline":
        try:
            result = run_baseline_on_series(
                series=request.closes,
                horizon=request.horizon_days,
                method=model_name,
                ma_window=request.params.get("ma_window"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        metadata: dict[str, Any] = {
            "method": result.method,
            "metrics_available": result.metrics_available,
            "metrics_reason": result.metrics_reason,
            "train_count": result.train_count,
            "required_min_train": result.required_min_train,
        }

        if result.ma_window is not None:
            metadata["ma_window"] = result.ma_window

        return PredictResponse(
            ticker=request.ticker,
            model_type=model_type,
            model_name=model_name,
            horizon_days=request.horizon_days,
            predicted_prices=result.values,
            metadata={},
        )

    if model_type == "nn":
        predicted_prices, metadata = _predict_with_nn(request)
        return PredictResponse(
            ticker=request.ticker,
            model_type=model_type,
            model_name=model_name,
            horizon_days=request.horizon_days,
            predicted_prices=predicted_prices,
            metadata=metadata,
        )

    raise HTTPException(status_code=400, detail="model_type must be one of: baseline, nn")
