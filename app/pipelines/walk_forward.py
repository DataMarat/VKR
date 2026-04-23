"""
Walk-forward validation pipeline for baseline and neural forecasting models.

This module executes leakage-safe temporal validation over a sequence of folds.
It supports both baseline models and recurrent neural networks and aggregates
per-fold metrics into a reproducible experiment report.

The neural-network branch operates in the standardized close-price space rather
than log-returns. Predictions are inverse-transformed back into the original
price scale before metric computation. This keeps walk-forward validation
aligned with the study design, where the primary target variable is the future
stock price at a given forecast horizon.

This module operates strictly on the ML layer and does not implement trading
logic or financial backtesting.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.marketdata_client import fetch_candles_1d
from app.metrics import compute_metrics
from app.baseline import run_baseline_on_series
from app.pipelines.train_nn import fit_nn_model

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


@dataclass(frozen=True)
class FoldMetrics:
    """
    Metrics computed for a single walk-forward fold.

    Attributes
    ----------
    fold:
        Fold index starting from 1.
    train_start:
        Inclusive start index of the training range inside the close-price series.
    train_end:
        Exclusive end index of the training range inside the close-price series.
    test_start:
        Inclusive start index of the test range inside the close-price series.
    test_end:
        Exclusive end index of the test range inside the close-price series.
    mae:
        Mean absolute error in price space.
    rmse:
        Root mean squared error in price space.
    mape:
        Mean absolute percentage error in price space.
    directional_accuracy:
        Fraction of correct movement-direction predictions.
    """

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    mae: float
    rmse: float
    mape: float
    directional_accuracy: float


def _ensure_torch() -> None:
    """Raise a clear runtime error when PyTorch is unavailable."""
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")


def _build_fold_ranges(
    *,
    n_points: int,
    folds: int,
    min_train_size: int,
    test_size: int,
) -> list[tuple[int, int, int, int]]:
    """
    Build chronological expanding-window fold ranges.

    Each range is returned as:
    (train_start, train_end, test_start, test_end)
    """
    if folds < 1:
        raise ValueError("folds must be >= 1")
    if min_train_size < 1:
        raise ValueError("min_train_size must be >= 1")
    if test_size < 1:
        raise ValueError("test_size must be >= 1")

    required = min_train_size + folds * test_size
    if n_points < required:
        raise ValueError(
            f"insufficient data for walk-forward: n_points={n_points}, "
            f"required={required}"
        )

    ranges: list[tuple[int, int, int, int]] = []
    train_start = 0
    train_end = min_train_size

    for _fold in range(folds):
        test_start = train_end
        test_end = test_start + test_size
        ranges.append((train_start, train_end, test_start, test_end))
        train_end = test_end

    return ranges


def _resolve_test_size(
    *,
    n_points: int,
    folds: int,
    min_train_size: int,
    requested_test_size: int | None,
) -> int:
    """
    Resolve a walk-forward test size that fits the available history.

    Rules:
    - if the user explicitly passed --test-size, use it as-is;
    - otherwise choose the largest feasible test size for the given
      n_points / folds / min_train_size configuration;
    - fail with a clear message if even one point per fold does not fit.
    """
    if requested_test_size is not None:
        if requested_test_size < 1:
            raise ValueError("test_size must be >= 1")
        return requested_test_size

    available_for_tests = n_points - min_train_size
    if available_for_tests < folds:
        raise ValueError(
            "insufficient data for walk-forward even with adaptive test_size: "
            f"n_points={n_points}, min_train_size={min_train_size}, folds={folds}"
        )

    resolved = available_for_tests // folds
    if resolved < 1:
        raise ValueError(
            "adaptive test_size resolved to < 1, which is invalid: "
            f"n_points={n_points}, min_train_size={min_train_size}, folds={folds}"
        )

    return resolved


def _resolve_min_train_size(
    *,
    n_points: int,
    requested_min_train_size: int | None,
    floor: int = 120,
) -> int:
    """
    Resolve a reasonable minimum training size for walk-forward.

    Rules:
    - if the user explicitly passed --min-train-size, use it as-is;
    - otherwise use a conservative fraction of the available series,
      but never less than the configured floor and never so large that
      walk-forward becomes impossible on medium-sized research intervals.
    """
    if requested_min_train_size is not None:
        if requested_min_train_size < 1:
            raise ValueError("min_train_size must be >= 1")
        return requested_min_train_size

    resolved = max(floor, int(n_points * 0.6))
    if resolved >= n_points:
        raise ValueError(
            "insufficient data for walk-forward after resolving min_train_size: "
            f"n_points={n_points}, resolved_min_train_size={resolved}"
        )

    return resolved


def _aggregate_fold_metrics(folds: list[FoldMetrics]) -> dict[str, float]:
    """Aggregate fold metrics into mean and standard deviation values."""
    mae = np.asarray([f.mae for f in folds], dtype=np.float64)
    rmse = np.asarray([f.rmse for f in folds], dtype=np.float64)
    mape = np.asarray([f.mape for f in folds], dtype=np.float64)
    directional_accuracy = np.asarray([f.directional_accuracy for f in folds], dtype=np.float64)

    return {
        "mae_mean": float(np.mean(mae)),
        "mae_std": float(np.std(mae)),
        "rmse_mean": float(np.mean(rmse)),
        "rmse_std": float(np.std(rmse)),
        "mape_mean": float(np.mean(mape)),
        "mape_std": float(np.std(mape)),
        "directional_accuracy_mean": float(np.mean(directional_accuracy)),
        "directional_accuracy_std": float(np.std(directional_accuracy)),
    }


def _evaluate_baseline_fold(
    *,
    closes: list[float],
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
    horizon_days: int,
    baseline_method: str,
    ma_window: int,
) -> FoldMetrics:
    """
    Evaluate one walk-forward fold for a baseline model.

    The baseline predicts the first forecast step for each test point using the
    closes available strictly before that point.
    """
    y_true: list[float] = []
    y_pred: list[float] = []
    y_prev: list[float] = []

    for target_idx in range(test_start, test_end):
        history = closes[train_start:target_idx]
        if len(history) < horizon_days:
            raise ValueError("insufficient history for baseline prediction")

        baseline_result = run_baseline_on_series(
            series=history,
            horizon=horizon_days,
            method=baseline_method,
            ma_window=ma_window,
        )
        y_pred.append(float(baseline_result.values[0]))
        y_true.append(float(closes[target_idx]))
        y_prev.append(float(closes[target_idx - 1]))

    metrics_result = compute_metrics(y_true=y_true, y_pred=y_pred, y_prev=y_prev)

    return FoldMetrics(
        fold=0,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        mae=metrics_result.mae,
        rmse=metrics_result.rmse,
        mape=metrics_result.mape,
        directional_accuracy=metrics_result.directional_accuracy,
    )


def _evaluate_nn_fold(
    *,
    closes: list[float],
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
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
) -> FoldMetrics:
    """
    Evaluate one walk-forward fold for a neural model.

    The model is retrained on each fold using only the training segment and then
    used to predict the first forecast step for each test point in price space.
    """
    _ensure_torch()

    train_closes = closes[train_start:train_end]
    train_result = fit_nn_model(
        closes=train_closes,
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
    )

    model = train_result.model
    meta = train_result.meta

    feature_mean = float(meta["feature_mean"])
    feature_std = float(meta["feature_std"])
    if feature_std <= 1e-12:
        raise ValueError("feature_std is too small for stable standardization")

    y_true: list[float] = []
    y_pred: list[float] = []
    y_prev: list[float] = []

    model.eval()
    with torch.no_grad():
        for target_idx in range(test_start, test_end):
            history_start = target_idx - window_size
            history_end = target_idx
            if history_start < train_start:
                raise ValueError("insufficient history for NN prediction window")

            window_values = closes[history_start:history_end]
            x_raw = np.asarray(window_values, dtype=np.float32).reshape(1, window_size, 1)
            x_scaled = ((x_raw - feature_mean) / feature_std).astype(np.float32)
            x_t = torch.tensor(x_scaled, dtype=torch.float32)

            predicted_scaled = model(x_t).cpu().numpy()[0]
            predicted_prices = predicted_scaled * feature_std + feature_mean

            y_pred.append(float(predicted_prices[0]))
            y_true.append(float(closes[target_idx]))
            y_prev.append(float(closes[target_idx - 1]))

    metrics_result = compute_metrics(y_true=y_true, y_pred=y_pred, y_prev=y_prev)

    return FoldMetrics(
        fold=0,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        mae=metrics_result.mae,
        rmse=metrics_result.rmse,
        mape=metrics_result.mape,
        directional_accuracy=metrics_result.directional_accuracy,
    )


def run_walk_forward(
    *,
    closes: list[float],
    ticker: str,
    date_from: str,
    date_to: str,
    horizon_days: int,
    folds: int,
    model: str,
    min_train_size: int,
    test_size: int,
    baseline_method: str,
    ma_window: int,
    window_size: int,
    rnn_type: str,
    hidden_size: int,
    dropout: float,
    max_epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
) -> dict[str, Any]:
    """
    Execute walk-forward validation and return a reproducible aggregate report.
    """
    ranges = _build_fold_ranges(
        n_points=len(closes),
        folds=folds,
        min_train_size=min_train_size,
        test_size=test_size,
    )

    fold_results: list[FoldMetrics] = []

    for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(ranges, start=1):
        if model == "baseline":
            fold_result = _evaluate_baseline_fold(
                closes=closes,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                horizon_days=horizon_days,
                baseline_method=baseline_method,
                ma_window=ma_window,
            )
        elif model == "nn":
            fold_result = _evaluate_nn_fold(
                closes=closes,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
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
                seed=seed + fold_idx - 1,
            )
        else:
            raise ValueError(f"unsupported model={model!r}")

        fold_results.append(
            FoldMetrics(
                fold=fold_idx,
                train_start=fold_result.train_start,
                train_end=fold_result.train_end,
                test_start=fold_result.test_start,
                test_end=fold_result.test_end,
                mae=fold_result.mae,
                rmse=fold_result.rmse,
                mape=fold_result.mape,
                directional_accuracy=fold_result.directional_accuracy,
            )
        )

    aggregated = _aggregate_fold_metrics(fold_results)

    return {
        "ticker": ticker,
        "date_from": date_from,
        "date_to": date_to,
        "model": model,
        "target_space": "price",
        "horizon_days": horizon_days,
        "folds": folds,
        "min_train_size": min_train_size,
        "test_size": test_size,
        "baseline_method": baseline_method if model == "baseline" else None,
        "ma_window": ma_window if model == "baseline" else None,
        "rnn_type": rnn_type if model == "nn" else None,
        "hidden_size": hidden_size if model == "nn" else None,
        "window_size": window_size if model == "nn" else None,
        "fold_metrics": [asdict(item) for item in fold_results],
        "aggregate_metrics": aggregated,
    }


def _default_report_path(ticker: str, model: str) -> Path:
    """Build the default output path for the walk-forward report."""
    return Path("artifacts") / "reports" / f"walk_forward_{model}_{ticker.lower()}.json"


def main() -> int:
    """CLI entry point for walk-forward validation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--exchange", default="moex")
    ap.add_argument("--asset-type", default="stocks")
    ap.add_argument("--currency", default="RUB")
    ap.add_argument("--date-from", required=True)
    ap.add_argument("--date-to", required=True)
    ap.add_argument("--horizon-days", type=int, required=True)

    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--model", choices=["baseline", "nn"], default="baseline")
    ap.add_argument("--min-train-size", type=int, default=None)
    ap.add_argument("--test-size", type=int, default=None)

    ap.add_argument("--baseline-method", choices=["naive_last", "moving_average"], default="naive_last")
    ap.add_argument("--ma-window", type=int, default=5)

    ap.add_argument("--window-size", type=int, default=60)
    ap.add_argument("--rnn-type", choices=["gru", "lstm"], default="gru")
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    candles = fetch_candles_1d(
        ticker=args.ticker,
        asset_type=args.asset_type,
        exchange=args.exchange,
        currency=args.currency,
        date_from=args.date_from,
        date_to=args.date_to,
        request_id="cli-walk-forward",
    )
    if inspect.isawaitable(candles):
        candles = asyncio.run(candles)

    closes = [float(c["close"]) for c in candles]

    resolved_min_train_size = _resolve_min_train_size(
        n_points=len(closes),
        requested_min_train_size=args.min_train_size,
    )
    resolved_test_size = _resolve_test_size(
        n_points=len(closes),
        folds=args.folds,
        min_train_size=resolved_min_train_size,
        requested_test_size=args.test_size,
    )

    report = run_walk_forward(
        closes=closes,
        ticker=args.ticker,
        date_from=args.date_from,
        date_to=args.date_to,
        horizon_days=args.horizon_days,
        folds=args.folds,
        model=args.model,
        min_train_size=resolved_min_train_size,
        test_size=resolved_test_size,
        baseline_method=args.baseline_method,
        ma_window=args.ma_window,
        window_size=args.window_size,
        rnn_type=args.rnn_type,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
    )

    output_path = Path(args.output) if args.output else _default_report_path(args.ticker, args.model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] saved walk-forward report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
