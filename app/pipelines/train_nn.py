"""
Neural network training pipeline for time-series forecasting.

This module implements the neural-network training layer used by the ML
service. It supports two complementary execution modes:

1. In-memory training
   - prepares the transformed dataset
   - trains the neural model
   - returns the trained model and inference metadata without writing artifacts

2. Artifact training
   - runs the same training flow
   - persists the trained model and metadata to the artifact storage
   - returns the artifact location for downstream evaluation

Design intent
-------------
The separation between in-memory training and artifact persistence is
intentional and supports two distinct workflows:

- offline model training and evaluation
- walk-forward validation, where the model must be retrained on each fold
  without unnecessary disk I/O

The training target space is based on standardized close-price levels rather
than log-returns. This keeps the implementation aligned with the study design,
where the primary target variable is the future stock price at a given forecast
horizon.

This module operates strictly on the ML layer and does not implement trading
logic or financial backtesting.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from app.config import settings
from app.marketdata_client import fetch_candles_1d
from app.metrics import compute_metrics
from app.models.rnn import RNNRegressor, eval_epoch, set_global_seed, train_epoch
from app.models.rnn_artifact import artifact_dir, build_meta, save_artifact

logger = logging.getLogger(__name__)

try:
    import torch
    from torch import nn
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


@dataclass(frozen=True)
class TrainResult:
    """
    Result of artifact-based neural network training.

    Attributes
    ----------
    model_version:
        Version identifier written into the persisted artifact metadata.
    out_dir:
        Filesystem directory where the artifact was saved.
    best_val_loss:
        Best validation loss achieved in the transformed target space.
    best_epoch:
        Epoch index corresponding to the best validation loss.
    meta:
        Persisted model metadata.
    """

    model_version: str
    out_dir: Path
    best_val_loss: float
    best_epoch: int
    meta: dict[str, Any]


@dataclass(frozen=True)
class TrainNNResult:
    """
    Result of in-memory neural network training.

    Attributes
    ----------
    model:
        Trained PyTorch forecasting model.
    meta:
        Inference metadata required for evaluation and deployment.
    metrics:
        Validation metrics reconstructed in the original price space.
    best_val_loss:
        Best validation loss achieved in the transformed target space.
    best_epoch:
        Epoch index corresponding to the best validation loss.
    """

    model: Any
    meta: dict[str, Any]
    metrics: dict[str, float]
    best_val_loss: float
    best_epoch: int


def _ensure_torch() -> None:
    """Raise a clear runtime error when PyTorch is unavailable."""
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")


def build_windows(values: list[float], window_size: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a univariate time series into supervised learning windows.

    Parameters
    ----------
    values:
        Input series values.
    window_size:
        Number of historical observations per input window.
    horizon:
        Number of future observations to predict.
    """
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if len(values) < window_size + horizon:
        raise ValueError("insufficient data for windows")

    xs: list[list[float]] = []
    ys: list[list[float]] = []
    for i in range(0, len(values) - window_size - horizon + 1):
        xs.append(values[i : i + window_size])
        ys.append(values[i + window_size : i + window_size + horizon])

    x = np.asarray(xs, dtype=np.float32)[:, :, None]  # (n, window, 1)
    y = np.asarray(ys, dtype=np.float32)  # (n, horizon)
    return x, y


def _time_split_xy(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split supervised windows into chronological train and validation parts."""
    n = int(x.shape[0])
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return x[:n_train], y[:n_train], x[n_train : n_train + n_val], y[n_train : n_train + n_val]


def _build_model_version(
    *,
    ticker: str,
    date_from: str,
    date_to: str,
    horizon_days: int,
    rnn_type: str,
    hidden_size: int,
    window_size: int,
) -> str:
    """Build a unique model version identifier for persisted artifacts."""
    return (
        f"{ticker.lower()}-"
        f"{rnn_type.lower()}-"
        f"h{horizon_days}-"
        f"w{window_size}-"
        f"hs{hidden_size}-"
        f"{date_from}-"
        f"{date_to}-"
        f"{uuid4()}"
    )


def fit_nn_model(
    closes: list[float],
    *,
    ticker: str,
    date_from: str,
    date_to: str,
    horizon_days: int,
    window_size: int,
    rnn_type: str,
    hidden_size: int,
    dropout: float,
    max_epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
    model_version: str | None = None,
) -> TrainNNResult:
    """
    Train a neural forecasting model fully in memory.

    The function transforms raw close prices into standardized close-price
    windows, trains the recurrent model, and evaluates it on the validation
    split directly in the original price space.

    No artifacts are written to disk.
    """
    _ensure_torch()
    set_global_seed(seed)

    x_raw, y_raw = build_windows(closes, window_size=window_size, horizon=horizon_days)
    x_train_raw, y_train_raw, x_val_raw, y_val_raw = _time_split_xy(x_raw, y_raw)

    feature_mean = float(np.mean(x_train_raw))
    feature_std = float(np.std(x_train_raw))
    if feature_std <= 1e-12:
        raise ValueError("feature_std is too small for stable standardization")

    # Train and validation windows are standardized using train-only statistics.
    # This avoids temporal leakage and keeps inference consistent with training.
    x_train = ((x_train_raw - feature_mean) / feature_std).astype(np.float32)
    y_train = ((y_train_raw - feature_mean) / feature_std).astype(np.float32)
    x_val = ((x_val_raw - feature_mean) / feature_std).astype(np.float32)
    y_val = ((y_val_raw - feature_mean) / feature_std).astype(np.float32)

    x_train_t = torch.tensor(x_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    x_val_t = torch.tensor(x_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    model = RNNRegressor(
        input_size=1,
        hidden_size=hidden_size,
        horizon=horizon_days,
        rnn_type=rnn_type,
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, Any] | None = None
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            x=x_train_t,
            y=y_train_t,
            batch_size=batch_size,
        )
        val_loss = eval_epoch(
            model=model,
            loss_fn=loss_fn,
            x=x_val_t,
            y=y_val_t,
            batch_size=batch_size,
        )

        logger.info(
            "event=nn_epoch epoch=%s train_loss=%s val_loss=%s",
            epoch,
            round(train_loss, 8),
            round(val_loss, 8),
        )

        if val_loss < best_val_loss - 1e-12:
            best_val_loss = float(val_loss)
            best_epoch = int(epoch)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info(
                    "event=nn_early_stopping epoch=%s best_epoch=%s best_val_loss=%s",
                    epoch,
                    best_epoch,
                    best_val_loss,
                )
                break

    if best_state is None:
        raise RuntimeError("training failed to produce a best_state")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        y_pred_scaled = model(x_val_t).cpu().numpy()
        y_true_scaled = y_val_t.cpu().numpy()

    y_pred_prices_full = y_pred_scaled * feature_std + feature_mean
    y_true_prices_full = y_true_scaled * feature_std + feature_mean

    n_train = x_train_raw.shape[0]

    y_true_prices: list[float] = []
    y_pred_prices: list[float] = []
    y_prev_prices: list[float] = []

    # Report validation quality on the first forecast step. This is aligned
    # with the rest of the current ML evaluation contract in the service.
    for local_idx in range(y_true_prices_full.shape[0]):
        global_window_idx = n_train + local_idx
        last_close_idx = global_window_idx + window_size - 1
        last_known_close = float(closes[last_close_idx])

        y_pred_prices.append(float(y_pred_prices_full[local_idx][0]))
        y_true_prices.append(float(y_true_prices_full[local_idx][0]))
        y_prev_prices.append(last_known_close)

    metrics_result = compute_metrics(
        y_true=y_true_prices,
        y_pred=y_pred_prices,
        y_prev=y_prev_prices,
    )

    resolved_model_version = model_version or _build_model_version(
        ticker=ticker,
        date_from=date_from,
        date_to=date_to,
        horizon_days=horizon_days,
        rnn_type=rnn_type,
        hidden_size=hidden_size,
        window_size=window_size,
    )

    meta = build_meta(
        model_version=resolved_model_version,
        architecture=str(rnn_type).lower(),
        hidden_size=hidden_size,
        horizon_days=horizon_days,
        window_size=window_size,
        dropout=dropout,
        date_from=date_from,
        date_to=date_to,
        target_space="price",
        feature_mean=feature_mean,
        feature_std=feature_std,
        metrics={
            "mae": metrics_result.mae,
            "rmse": metrics_result.rmse,
            "mape": metrics_result.mape,
            "directional_accuracy": metrics_result.directional_accuracy,
        },
    )

    return TrainNNResult(
        model=model,
        meta=meta,
        metrics=meta["metrics"],
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
    )


def train_nn_offline(
    *,
    closes: list[float],
    ticker: str,
    date_from: str,
    date_to: str,
    horizon_days: int,
    window_size: int,
    rnn_type: str,
    hidden_size: int,
    dropout: float,
    max_epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
    project_root: Path | None = None,
    model_version: str | None = None,
) -> TrainResult:
    """
    Train the neural model and persist the resulting artifact.

    This is a thin wrapper over :func:`fit_nn_model`. It exists for offline
    training and artifact-producing CLI workflows.
    """
    train_result = fit_nn_model(
        closes=closes,
        ticker=ticker,
        date_from=date_from,
        date_to=date_to,
        horizon_days=horizon_days,
        window_size=window_size,
        rnn_type=rnn_type,
        hidden_size=hidden_size,
        dropout=dropout,
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        seed=seed,
        model_version=model_version,
    )

    out_dir = artifact_dir(
        ticker=ticker,
        model_version=str(train_result.meta["model_version"]),
        project_root=project_root,
    )
    save_artifact(out_dir=out_dir, model=train_result.model, meta=train_result.meta)

    return TrainResult(
        model_version=str(train_result.meta["model_version"]),
        out_dir=out_dir,
        best_val_loss=float(train_result.best_val_loss),
        best_epoch=int(train_result.best_epoch),
        meta=train_result.meta,
    )


def main() -> int:
    """CLI entry point for offline NN artifact training."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--exchange", default="moex")
    ap.add_argument("--asset-type", default="stocks")
    ap.add_argument("--currency", default="RUB")
    ap.add_argument("--date-from", required=True)
    ap.add_argument("--date-to", required=True)
    ap.add_argument("--horizon-days", type=int, required=True)

    ap.add_argument("--window-size", type=int, default=60)
    ap.add_argument("--rnn-type", choices=["gru", "lstm"], default="gru")
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0)

    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-version", required=False)
    args = ap.parse_args()

    set_global_seed(settings.global_seed)

    candles = fetch_candles_1d(
        ticker=args.ticker,
        asset_type=args.asset_type,
        exchange=args.exchange,
        currency=args.currency,
        date_from=args.date_from,
        date_to=args.date_to,
        request_id="cli",
    )
    if inspect.isawaitable(candles):
        candles = asyncio.run(candles)

    closes = [float(c["close"]) for c in candles]

    result = train_nn_offline(
        closes=closes,
        ticker=args.ticker,
        date_from=args.date_from,
        date_to=args.date_to,
        horizon_days=args.horizon_days,
        window_size=args.window_size,
        rnn_type=args.rnn_type,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        project_root=None,
        model_version=args.model_version,
    )

    print(f"[OK] saved nn artifact: {result.out_dir} (model_version={result.model_version})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
