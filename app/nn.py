"""
Neural network inference module for the ML service.

This module is responsible for *serving* a trained recurrent neural network model
(GRU/LSTM) for price forecasting. It is deliberately focused on inference-time
concerns and keeps training concerns in separate pipeline modules.

What this module does:
- Locates the latest available NN artifact for a given ticker (or uses an explicit
  artifact directory provided via environment variable).
- Loads the model and its metadata from the artifact (meta.json + model.pt).
- Fetches candle closes for a requested date range and runs a forward pass.
- Computes lightweight in-period backtest diagnostics (MAE/MSE) when enough data
  is available, using a simple "predict last horizon from history" scheme.

Artifact contract:
- The model is stored under: artifacts/models/<TICKER>/<MODEL_VERSION>/
- Each artifact directory must contain:
  - model.pt  (PyTorch state_dict)
  - meta.json (metadata describing architecture, window_size, horizon_days, etc.)

Operational notes:
- This module is import-safe even when PyTorch is not installed; runtime calls
  that require PyTorch raise ModelNotAvailableError with an explicit message.
- Model loading is cached to reduce latency; cache key is the ticker symbol.
- If a new artifact is deployed, restart the service to clear the in-process cache.

Environment variables:
- NN_ARTIFACT_PATH: optional absolute/relative path to a specific artifact directory
  containing model.pt and meta.json. If set, it takes precedence over ticker lookup.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from app.dataset import fetch_candle_closes
from app.models.rnn import RNNRegressor
from app.models.rnn_artifact import find_latest_artifact_dir, load_artifact

logger = logging.getLogger(__name__)

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


@dataclass(frozen=True)
class ModelNotAvailableError(Exception):
    """Raised when the NN model artifact cannot be found, validated, or loaded."""

    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True)
class NnInsufficientDataError(Exception):
    """Raised when there is not enough data to run NN inference for a request."""

    ticker: str
    candles_count: int
    required_min: int
    message: str

    def __str__(self) -> str:
        return self.message


def _require_torch() -> None:
    """Ensure PyTorch is available for inference."""
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise ModelNotAvailableError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")


def _calculate_errors(y_true: Sequence[float], y_pred: Sequence[float]) -> Tuple[float, float]:
    """Calculate MAE and MSE for two same-length sequences."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred have different lengths")
    n = len(y_true)
    if n == 0:
        raise ValueError("Empty y_true")

    abs_sum = 0.0
    sq_sum = 0.0
    for yt, yp in zip(y_true, y_pred):
        err = float(yt) - float(yp)
        abs_sum += abs(err)
        sq_sum += err * err

    mae = abs_sum / n
    mse = sq_sum / n
    return mae, mse


def _resolve_artifact_dir(*, ticker: str) -> Path:
    """
    Resolve an artifact directory for a ticker.

    Priority:
    1) NN_ARTIFACT_PATH (explicit artifact directory)
    2) latest directory in artifacts/models/<TICKER>/
    """
    env_path = os.getenv("NN_ARTIFACT_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        if not p.exists() or not p.is_dir():
            raise ModelNotAvailableError(
                f"NN_ARTIFACT_PATH must point to an existing artifact directory: path={str(p)}"
            )
        return p

    art = find_latest_artifact_dir(ticker=ticker)
    if art is None:
        raise ModelNotAvailableError(
            f"NN artifact not found for ticker={ticker}. Expected artifacts under artifacts/models/{ticker.upper()}/"
        )
    return art


def _validate_meta(meta: dict[str, Any]) -> None:
    """Validate minimal meta.json contract required for inference."""
    model_type = str(meta.get("model_type", "")).strip().lower()
    if model_type != "nn":
        raise ModelNotAvailableError(f"Unsupported model_type in meta.json: {meta.get('model_type')!r}")

    architecture = str(meta.get("architecture", "")).strip().lower()
    if architecture not in ("gru", "lstm"):
        raise ModelNotAvailableError(f"Unsupported architecture in meta.json: {architecture!r}")

    for key in ("window_size", "horizon_days", "hidden_size"):
        try:
            v = int(meta.get(key, 0))
        except Exception as exc:
            raise ModelNotAvailableError(f"Invalid meta.json field {key}: {meta.get(key)!r}") from exc
        if v < 1:
            raise ModelNotAvailableError(f"Invalid meta.json field {key}: {v} (must be >= 1)")


@lru_cache(maxsize=32)
def _load_model_cached(ticker: str) -> tuple[RNNRegressor, dict[str, Any], Path]:
    """
    Load model + meta from artifact directory and cache by ticker.

    Returns:
        (model, meta, artifact_dir)
    """
    _require_torch()

    art_dir = _resolve_artifact_dir(ticker=ticker)
    model, meta = load_artifact(art_dir=art_dir)

    if not isinstance(meta, dict):
        raise ModelNotAvailableError("meta.json payload is not a dict")

    _validate_meta(meta)

    logger.info(
        "event=nn_artifact_loaded component=ml_infer ticker=%s dir=%s architecture=%s window_size=%s horizon_days=%s hidden_size=%s",
        ticker,
        str(art_dir),
        str(meta.get("architecture")),
        str(meta.get("window_size")),
        str(meta.get("horizon_days")),
        str(meta.get("hidden_size")),
    )

    return model, meta, art_dir


def _predict_with_model(*, model: RNNRegressor, window: Sequence[float]) -> list[float]:
    """Run inference for a single input window (close-only)."""
    _require_torch()
    x = torch.tensor([list(window)], dtype=torch.float32).unsqueeze(-1)  # (1, window, 1)
    with torch.no_grad():
        out = model(x)  # (1, horizon)
    values = out.squeeze(0).tolist()
    return [float(v) for v in values]


def run_nn_forecast(
    *,
    ticker: str,
    date_from: date,
    date_to: date,
    horizon: int,
) -> dict[str, Any]:
    """
    Fetch candles, run NN inference and compute lightweight diagnostics when possible.

    Diagnostics logic (in-period backtest):
    - y_true = last `horizon` closes within the requested period
    - history = closes[:-horizon]
    - y_pred(metrics) = model(history[-window_size:])
    """
    model, meta, art_dir = _load_model_cached(ticker=ticker)

    window_size = int(meta["window_size"])
    artifact_horizon = int(meta["horizon_days"])
    architecture = str(meta.get("architecture", "gru")).strip().lower()

    if horizon != artifact_horizon:
        raise ModelNotAvailableError(
            f"Requested horizon does not match artifact horizon: requested={horizon} artifact={artifact_horizon}"
        )

    closes = fetch_candle_closes(ticker=ticker, date_from=date_from, date_to=date_to)

    required_min_for_display = window_size
    if len(closes) < required_min_for_display:
        msg = (
            f"Not enough data for NN forecast: ticker={ticker} candles_count={len(closes)} "
            f"required_min={required_min_for_display}"
        )
        logger.warning(
            "event=nn_insufficient_data component=ml_infer ticker=%s candles_count=%s required_min=%s from=%s to=%s",
            ticker,
            len(closes),
            required_min_for_display,
            str(date_from),
            str(date_to),
        )
        raise NnInsufficientDataError(
            ticker=ticker,
            candles_count=len(closes),
            required_min=required_min_for_display,
            message=msg,
        )

    last_window = closes[-window_size:]
    values = _predict_with_model(model=model, window=last_window)

    metrics_available = False
    metrics_reason: Optional[str] = None
    mae: Optional[float] = None
    mse: Optional[float] = None

    train_count = max(len(closes) - horizon, 0)
    required_min_train = window_size

    if len(closes) >= window_size + horizon:
        history = closes[:-horizon]
        y_true = closes[-horizon:]
        train_count = len(history)

        if len(history) >= window_size:
            hist_window = history[-window_size:]
            y_pred = _predict_with_model(model=model, window=hist_window)
            mae, mse = _calculate_errors(y_true, y_pred)
            metrics_available = True
        else:
            metrics_reason = "not_enough_history_for_metrics"
    else:
        metrics_reason = "not_enough_candles_for_window_and_horizon"

    logger.info(
        "event=nn_forecast_completed component=ml_infer ticker=%s architecture=%s horizon=%s candles_count=%s window_size=%s mae=%s mse=%s metrics_available=%s metrics_reason=%s artifact_dir=%s",
        ticker,
        architecture,
        horizon,
        len(closes),
        window_size,
        str(mae),
        str(mse),
        str(metrics_available),
        str(metrics_reason),
        str(art_dir),
    )

    return {
        "values": values,
        "ml_model_type": architecture,
        "mae": mae,
        "mse": mse,
        "metrics_available": metrics_available,
        "metrics_reason": metrics_reason,
        "train_count": train_count,
        "required_min_train": required_min_train,
        "artifact_window_size": window_size,
        "artifact_horizon": artifact_horizon,
        "artifact_model_version": str(meta.get("model_version")),
    }