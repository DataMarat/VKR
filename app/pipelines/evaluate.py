"""
Baseline model evaluation pipeline.

This module evaluates statistical baseline forecasting models on historical
price data and produces a standardized experiment report.

Purpose
-------
Provide a simple reference benchmark for forecasting performance
against which neural network models can be compared.

Methodology
-----------
1. Historical daily candles are fetched from the marketdata service.
2. The dataset is split chronologically into:
   - training set
   - validation set
   - test set
3. The model generates a forecast for `horizon_days` using the history
   (train + validation).
4. Predictions are compared with the true test values.
5. Evaluation metrics are calculated:
   - MAE (Mean Absolute Error)
   - RMSE (Root Mean Squared Error)
   - MAPE (Mean Absolute Percentage Error)
   - Directional Accuracy

Supported baseline models
-------------------------
- naive (last value forecast)
- moving average

Outputs
-------
The pipeline produces a structured experiment report:

    artifacts/reports/baseline_<ticker>.json

The report contains:
- dataset metadata
- model parameters
- evaluation metrics

Notes
-----
This module performs only ML-level evaluation.
It does not simulate trading or compute strategy profitability.
"""


from __future__ import annotations

import argparse
import asyncio
import csv
import inspect
import json
import pandas as pd

from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.config import settings, REPORTS_DIR
from app.baseline import naive_forecast, moving_average_forecast
from app.metrics import compute_metrics
from app.marketdata_client import fetch_candles_1d
from app.reports.writer import ReportEnvelope, utc_now_iso, write_report_json
from app.utils.random import set_global_seed
from app.dataset_time_series import time_split


def _baseline_forecast(history: list[float], horizon: int, method: str, ma_window: int) -> list[float]:
    if method == "moving_average":
        return moving_average_forecast(history, horizon, window=ma_window)
    return naive_forecast(history, horizon)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--exchange", default="moex")
    ap.add_argument("--asset-type", default="stocks")
    ap.add_argument("--currency", default="RUB")
    ap.add_argument("--date-from", required=True)
    ap.add_argument("--date-to", required=True)
    ap.add_argument("--horizon-days", type=int, required=True)
    ap.add_argument("--baseline-method", choices=["naive", "moving_average"], required=True)
    ap.add_argument("--ma-window", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--predictions-out", required=False)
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
    # fetch_candles_1d is async in this project; support both sync/async seamlessly
    if inspect.isawaitable(candles):
        candles = asyncio.run(candles)

    closes_df = pd.DataFrame(
        {"close": [float(c["close"]) for c in candles]}
    )

    train_df, val_df, test_df = time_split(
        closes_df,
        train_ratio=0.7,
        val_ratio=0.15,
    )

    train = train_df["close"].astype(float).tolist()
    val = val_df["close"].astype(float).tolist()
    test = test_df["close"].astype(float).tolist()

    history = train + val
    y_true = test[: args.horizon_days]
    y_pred = _baseline_forecast(history, args.horizon_days, args.baseline_method, args.ma_window)

    y_prev = [history[-1]] + list(y_true[:-1]) if y_true else []
    r = compute_metrics(y_true=y_true, y_pred=y_pred, y_prev=y_prev)

    prediction_rows: list[dict[str, float | int]] = []
    for idx, (prev_value, true_value, pred_value) in enumerate(zip(y_prev, y_true, y_pred), start=1):
        abs_error = abs(float(true_value) - float(pred_value))
        signed_error = float(pred_value) - float(true_value)
        prediction_rows.append(
            {
                "step": idx,
                "y_prev": float(prev_value),
                "y_true": float(true_value),
                "y_pred": float(pred_value),
                "abs_error": abs_error,
                "signed_error": signed_error,
            }
        )

    split = {"train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15}
    run_key = f"baseline:{args.baseline_method}:ma={args.ma_window}:h={args.horizon_days}:seed={args.seed}:{args.ticker}:{args.date_from}:{args.date_to}"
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
            "split": split,
            "window_size": None,
            "horizon_days": args.horizon_days,
        },
        "model": {
            "kind": "baseline",
            "method": args.baseline_method,
            "params": {"ma_window": args.ma_window} if args.baseline_method == "moving_average" else {},
            "version": "baseline-v1",
        },
        "metrics": {
            "mae": r.mae,
            "rmse": r.rmse,
            "mape": r.mape,
            "directional_accuracy": r.directional_accuracy,
        },
        "notes": {
            "mape_policy": r.mape_policy,
            "directional_accuracy_def": r.directional_accuracy_def,
        },
    }

    fixed_path = REPORTS_DIR / f"baseline_{args.ticker.lower()}.json"
    env_report = ReportEnvelope(
        schema_version="1.0",
        run_id=report["run_id"],
        created_at=report["created_at"],
        kind="baseline",
        ticker=args.ticker,
        date_from=args.date_from,
        date_to=args.date_to,
        horizon_days=args.horizon_days,
        payload=report,
    )
    write_report_json(fixed_path, env_report)
    print(f"[OK] wrote {fixed_path}")

    # Keep optional custom output for compatibility, but avoid duplicate writes
    # when the caller already targets the standardized fixed report path.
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
                fieldnames=["step", "y_prev", "y_true", "y_pred", "abs_error", "signed_error"],
            )
            writer.writeheader()
            writer.writerows(prediction_rows)
        print(f"[OK] wrote predictions: {predictions_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
