"""
Offline evaluation pipeline for persisted neural-network artifacts.

This module loads a previously trained neural-network artifact, reconstructs the
exact preprocessing required for inference, generates price forecasts, and
computes evaluation metrics in the original price space.

The evaluation target space is based on standardized close-price levels rather
than log-returns. This keeps the evaluation layer aligned with the study design,
where the primary target variable is the future stock price at a given forecast
horizon.

This module operates strictly on the ML layer and does not implement trading
logic or financial backtesting.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from app.config import REPORTS_DIR
from app.marketdata_client import fetch_candles_1d
from app.metrics import compute_metrics
from app.models.rnn_artifact import load_artifact
from app.reports.writer import ReportEnvelope, write_report_json


try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def _ensure_torch() -> None:
    """Raise a clear runtime error when PyTorch is unavailable."""
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")


def _build_windows(values: list[float], window_size: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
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


def evaluate_nn_artifact(
    *,
    artifact_dir_path: Path,
    closes: list[float],
) -> dict[str, Any]:
    """
    Evaluate a persisted NN artifact on the provided close-price history.

    The artifact is expected to have been trained in the standardized price
    space. Predictions are inverse-transformed back into the original close
    price scale before metric computation.
    """
    _ensure_torch()

    model, meta = load_artifact(art_dir=artifact_dir_path)

    target_space = str(meta.get("target_space", "")).lower()
    if target_space != "price":
        raise ValueError(
            f"unsupported target_space={target_space!r}; expected 'price'"
        )

    window_size = int(meta["window_size"])
    horizon_days = int(meta["horizon_days"])
    feature_mean = float(meta["feature_mean"])
    feature_std = float(meta["feature_std"])

    if feature_std <= 1e-12:
        raise ValueError("feature_std is too small for stable standardization")

    x_raw, y_raw = _build_windows(closes, window_size=window_size, horizon=horizon_days)

    x_scaled = ((x_raw - feature_mean) / feature_std).astype(np.float32)
    x_t = torch.tensor(x_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(x_t).cpu().numpy()

    y_pred_prices_full = y_pred_scaled * feature_std + feature_mean
    y_true_prices_full = y_raw.astype(np.float32)

    y_true_prices: list[float] = []
    y_pred_prices: list[float] = []
    y_prev_prices: list[float] = []
    prediction_rows: list[dict[str, float | int]] = []

    # Report evaluation quality on the first forecast step to stay aligned with
    # the current service-level metrics contract.
    for window_idx in range(y_true_prices_full.shape[0]):
        last_close_idx = window_idx + window_size - 1
        last_known_close = float(closes[last_close_idx])

        y_pred_value = float(y_pred_prices_full[window_idx][0])
        y_true_value = float(y_true_prices_full[window_idx][0])

        y_pred_prices.append(y_pred_value)
        y_true_prices.append(y_true_value)
        y_prev_prices.append(last_known_close)

        prediction_rows.append(
            {
                "step": window_idx + 1,
                "window_idx": window_idx,
                "y_prev": last_known_close,
                "y_true": y_true_value,
                "y_pred": y_pred_value,
                "abs_error": abs(y_true_value - y_pred_value),
                "signed_error": y_pred_value - y_true_value,
            }
        )

    metrics_result = compute_metrics(
        y_true=y_true_prices,
        y_pred=y_pred_prices,
        y_prev=y_prev_prices,
    )

    return {
        "model_version": str(meta["model_version"]),
        "target_space": target_space,
        "metrics": {
            "mae": metrics_result.mae,
            "rmse": metrics_result.rmse,
            "mape": metrics_result.mape,
            "directional_accuracy": metrics_result.directional_accuracy,
        },
        "window_size": window_size,
        "horizon_days": horizon_days,
        "n_samples": int(y_true_prices_full.shape[0]),
        "predictions": prediction_rows,
    }


def main() -> int:
    """CLI entry point for offline NN artifact evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--exchange", default="moex")
    ap.add_argument("--asset-type", default="stocks")
    ap.add_argument("--currency", default="RUB")
    ap.add_argument("--date-from", required=True)
    ap.add_argument("--date-to", required=True)
    ap.add_argument("--horizon-days", type=int, required=False)
    ap.add_argument("--out", required=False)
    ap.add_argument("--predictions-out", required=False)
    args = ap.parse_args()

    candles = fetch_candles_1d(
        ticker=args.ticker,
        asset_type=args.asset_type,
        exchange=args.exchange,
        currency=args.currency,
        date_from=args.date_from,
        date_to=args.date_to,
        request_id="cli-eval-nn",
    )
    if inspect.isawaitable(candles):
        candles = asyncio.run(candles)

    closes = [float(c["close"]) for c in cast(list[dict[str, Any]], candles)]
    result = evaluate_nn_artifact(
        artifact_dir_path=Path(args.artifact_dir),
        closes=closes,
    )

    if args.horizon_days is not None and int(result["horizon_days"]) != args.horizon_days:
        raise ValueError(
            "CLI horizon_days does not match artifact horizon_days: "
            f"{args.horizon_days} != {result['horizon_days']}"
        )

    run_key = (
        f"nn:h={result['horizon_days']}:"
        f"{args.ticker}:{args.date_from}:{args.date_to}:"
        f"{Path(args.artifact_dir).resolve()}"
    )
    run_id = str(uuid5(NAMESPACE_URL, run_key))

    report = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "asset": {
            "exchange": args.exchange,
            "asset_type": args.asset_type,
            "ticker": args.ticker,
            "currency": args.currency,
        },
        "dataset": {
            "date_from": args.date_from,
            "date_to": args.date_to,
            "split": None,
            "window_size": int(result["window_size"]),
            "horizon_days": int(result["horizon_days"]),
        },
        "model": {
            "kind": "nn",
            "method": "rnn",
            "params": {
                "artifact_dir": str(Path(args.artifact_dir)),
            },
            "version": str(result["model_version"]),
        },
        "metrics": result["metrics"],
        "notes": {
            "target_space": result["target_space"],
            "n_samples": int(result["n_samples"]),
        },
    }

    fixed_path = REPORTS_DIR / f"nn_{args.ticker.lower()}.json"
    env_report = ReportEnvelope(
        schema_version="1.0",
        run_id=report["run_id"],
        created_at=report["created_at"],
        kind="nn",
        ticker=args.ticker,
        date_from=args.date_from,
        date_to=args.date_to,
        horizon_days=int(result["horizon_days"]),
        payload=report,
    )
    write_report_json(fixed_path, env_report)
    print(f"[OK] wrote {fixed_path}")

    if args.out:
        out = Path(args.out)
        if out.resolve() != fixed_path.resolve():
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[OK] wrote {out}")

    if args.predictions_out:
        predictions_out = Path(args.predictions_out)
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with predictions_out.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "step",
                    "window_idx",
                    "y_prev",
                    "y_true",
                    "y_pred",
                    "abs_error",
                    "signed_error",
                ],
            )
            writer.writeheader()
            writer.writerows(result["predictions"])
        print(f"[OK] wrote predictions: {predictions_out}")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
