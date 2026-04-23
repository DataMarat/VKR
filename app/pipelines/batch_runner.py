"""
Batch runner for the minimal Chapter 4 experiment contour.

Batch logic
-----------
This runner exists to generate the smallest complete artifact set required for
Chapter 4 of the thesis without expanding the experiment design.

What it does:
1. Iterates over the fixed experiment matrix:
   - tickers: GAZP, LKOH, ROSN, SNGS
   - periods: full, pre2022, post2022
   - models: baseline, lstm, gru
2. Produces 36 holdout reports:
   - 3 models x 4 tickers x 3 periods
3. Produces 12 walk-forward reports on the full period only:
   - 3 models x 4 tickers
4. Produces 12 prediction CSV files on the full period only:
   - 3 models x 4 tickers
5. Builds summary tables and a manifest:
   - artifacts/tables/holdout_summary.csv
   - artifacts/tables/walk_forward_summary.csv
   - artifacts/reports/manifest.json

Why this file is separate:
- it is an orchestration layer, not model logic;
- it keeps Chapter 4 batch execution in one place;
- it avoids invasive refactoring of baseline, NN, and walk-forward pipelines.

Important design choices:
- the research contour is fixed and intentionally minimal;
- LSTM and GRU are treated as separate model families;
- prediction CSV files are stored only for the full period;
- the runner continues through the matrix and records failures in manifest.json;
- NN artifacts are renamed into predictable directories after training so they
  are easier to inspect and copy out of the container.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.baseline import moving_average_forecast, naive_forecast
from app.config import ARTIFACTS_DIR, PROJECT_ROOT, settings
from app.dataset_time_series import time_split
from app.marketdata_client import fetch_candles_1d
from app.metrics import compute_metrics
from app.models.rnn_artifact import artifact_dir, load_artifact
from app.pipelines.train_nn import train_nn_offline
from app.pipelines.walk_forward import (
    _resolve_min_train_size,
    _resolve_test_size,
    run_walk_forward,
)

try:
    import torch
except Exception as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


TICKERS: tuple[str, ...] = ("GAZP", "LKOH", "ROSN", "SNGS")
PERIODS: dict[str, tuple[str, str]] = {
    "full": ("2018-01-01", "2025-12-31"),
    "pre2022": ("2018-01-01", "2021-12-31"),
    "post2022": ("2022-01-01", "2025-12-31"),
}
MODELS: tuple[str, ...] = ("baseline", "lstm", "gru")


@dataclass(frozen=True)
class RunConfig:
    horizon_days: int = 7
    baseline_method: str = "moving_average"
    ma_window: int = 5
    window_size: int = 60
    hidden_size: int = 64
    folds: int = 5
    dropout: float = 0.0
    max_epochs: int = settings.nn_max_epochs
    batch_size: int = settings.nn_batch_size
    lr: float = settings.nn_lr
    patience: int = settings.nn_early_stopping_patience
    seed: int = settings.global_seed
    exchange: str = "moex"
    asset_type: str = "stocks"
    currency: str = "RUB"


@dataclass(frozen=True)
class OutputLayout:
    reports_holdout: Path
    reports_walk_forward: Path
    predictions_full: Path
    tables_dir: Path
    manifest_path: Path
    models_dir: Path


def _ensure_torch() -> None:
    if _TORCH_IMPORT_ERROR is not None:  # pragma: no cover
        raise RuntimeError(f"PyTorch is required but failed to import: {_TORCH_IMPORT_ERROR}")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def _build_layout(project_root: Path | None = None) -> OutputLayout:
    root = PROJECT_ROOT if project_root is None else project_root
    artifacts_dir = root / "artifacts"
    reports_holdout = artifacts_dir / "reports" / "holdout"
    reports_walk_forward = artifacts_dir / "reports" / "walk_forward"
    predictions_full = artifacts_dir / "predictions" / "full"
    tables_dir = artifacts_dir / "tables"
    manifest_path = artifacts_dir / "reports" / "manifest.json"
    models_dir = artifacts_dir / "models"

    for model_name in MODELS:
        (reports_holdout / model_name).mkdir(parents=True, exist_ok=True)
        (reports_walk_forward / model_name).mkdir(parents=True, exist_ok=True)
        (predictions_full / model_name).mkdir(parents=True, exist_ok=True)

    tables_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    return OutputLayout(
        reports_holdout=reports_holdout,
        reports_walk_forward=reports_walk_forward,
        predictions_full=predictions_full,
        tables_dir=tables_dir,
        manifest_path=manifest_path,
        models_dir=models_dir,
    )


def _fetch_closes(
    *,
    ticker: str,
    date_from: str,
    date_to: str,
    config: RunConfig,
) -> list[float]:
    candles = fetch_candles_1d(
        ticker=ticker,
        asset_type=config.asset_type,
        exchange=config.exchange,
        currency=config.currency,
        date_from=date_from,
        date_to=date_to,
        request_id="batch-runner",
    )
    if inspect.isawaitable(candles):
        candles = asyncio.run(candles)
    return [float(item["close"]) for item in candles]


def _baseline_forecast(history: list[float], horizon: int, method: str, ma_window: int) -> list[float]:
    if method == "moving_average":
        return moving_average_forecast(history, horizon, window=ma_window)
    return naive_forecast(history, horizon)


def _baseline_holdout_report(
    *,
    ticker: str,
    period: str,
    date_from: str,
    date_to: str,
    closes: list[float],
    config: RunConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    closes_df = pd.DataFrame({"close": closes})
    train_df, val_df, test_df = time_split(closes_df, train_ratio=0.7, val_ratio=0.15)

    train = train_df["close"].astype(float).tolist()
    val = val_df["close"].astype(float).tolist()
    test = test_df["close"].astype(float).tolist()
    history = train + val

    y_true = test[: config.horizon_days]
    y_pred = _baseline_forecast(
        history,
        config.horizon_days,
        config.baseline_method,
        config.ma_window,
    )
    y_prev = [history[-1]] + list(y_true[:-1]) if y_true else []
    metrics_result = compute_metrics(y_true=y_true, y_pred=y_pred, y_prev=y_prev)

    predictions_df = pd.DataFrame(
        {
            "step": list(range(1, len(y_true) + 1)),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prev": y_prev,
        }
    )
    predictions_df["signed_error"] = predictions_df["y_pred"] - predictions_df["y_true"]
    predictions_df["abs_error"] = predictions_df["signed_error"].abs()
    predictions_df["ticker"] = ticker
    predictions_df["model"] = "baseline"
    predictions_df["period"] = period
    predictions_df["horizon_days"] = config.horizon_days

    report = {
        "created_at": _now_iso(),
        "ticker": ticker,
        "period": period,
        "date_from": date_from,
        "date_to": date_to,
        "model": "baseline",
        "target_space": "price",
        "horizon_days": config.horizon_days,
        "baseline_method": config.baseline_method,
        "ma_window": config.ma_window,
        "split": {"train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15},
        "metrics": {
            "mae": metrics_result.mae,
            "rmse": metrics_result.rmse,
            "mape": metrics_result.mape,
            "directional_accuracy": metrics_result.directional_accuracy,
        },
        "notes": {
            "mape_policy": metrics_result.mape_policy,
            "directional_accuracy_def": metrics_result.directional_accuracy_def,
            "n_test_points": len(y_true),
        },
    }
    return report, predictions_df


def _stable_model_version(
    *,
    ticker: str,
    model_name: str,
    period: str,
    config: RunConfig,
) -> str:
    return (
        f"{ticker.lower()}-"
        f"{model_name.lower()}-"
        f"{period.lower()}-"
        f"h{config.horizon_days}-"
        f"w{config.window_size}-"
        f"hs{config.hidden_size}"
    )


def _rename_artifact_dir(
    *,
    actual_dir: Path,
    ticker: str,
    stable_model_version: str,
    project_root: Path | None = None,
) -> Path:
    target_dir = artifact_dir(
        ticker=ticker,
        model_version=stable_model_version,
        project_root=project_root,
    )
    if actual_dir.resolve() == target_dir.resolve():
        return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.move(str(actual_dir), str(target_dir))

    meta_path = target_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["model_version"] = stable_model_version
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return target_dir


def _nn_predictions_from_artifact(
    *,
    artifact_dir_path: Path,
    closes: list[float],
) -> tuple[dict[str, Any], pd.DataFrame]:
    _ensure_torch()
    model, meta = load_artifact(art_dir=artifact_dir_path)

    window_size = int(meta["window_size"])
    horizon_days = int(meta["horizon_days"])
    feature_mean = float(meta["feature_mean"])
    feature_std = float(meta["feature_std"])
    if feature_std <= 1e-12:
        raise ValueError("feature_std is too small for stable standardization")
    if len(closes) < window_size + horizon_days:
        raise ValueError("insufficient data for NN evaluation windows")

    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for window_idx in range(0, len(closes) - window_size - horizon_days + 1):
            x_window = np.asarray(
                closes[window_idx : window_idx + window_size],
                dtype=np.float32,
            ).reshape(1, window_size, 1)
            x_scaled = ((x_window - feature_mean) / feature_std).astype(np.float32)
            x_t = torch.tensor(x_scaled, dtype=torch.float32)

            predicted_scaled = model(x_t).cpu().numpy()[0]
            predicted_prices = predicted_scaled * feature_std + feature_mean

            true_price = float(closes[window_idx + window_size])
            pred_price = float(predicted_prices[0])
            prev_price = float(closes[window_idx + window_size - 1])
            rows.append(
                {
                    "sample_idx": window_idx,
                    "y_true": true_price,
                    "y_pred": pred_price,
                    "y_prev": prev_price,
                }
            )

    predictions_df = pd.DataFrame(rows)
    predictions_df["signed_error"] = predictions_df["y_pred"] - predictions_df["y_true"]
    predictions_df["abs_error"] = predictions_df["signed_error"].abs()

    metrics_result = compute_metrics(
        y_true=predictions_df["y_true"].astype(float).tolist(),
        y_pred=predictions_df["y_pred"].astype(float).tolist(),
        y_prev=predictions_df["y_prev"].astype(float).tolist(),
    )

    result = {
        "model_version": str(meta["model_version"]),
        "target_space": str(meta.get("target_space", "price")),
        "window_size": window_size,
        "horizon_days": horizon_days,
        "n_samples": int(len(predictions_df)),
        "architecture": str(meta.get("architecture", "unknown")),
        "hidden_size": int(meta.get("hidden_size", 0)),
        "metrics": {
            "mae": metrics_result.mae,
            "rmse": metrics_result.rmse,
            "mape": metrics_result.mape,
            "directional_accuracy": metrics_result.directional_accuracy,
        },
    }
    return result, predictions_df


def _nn_holdout_report(
    *,
    ticker: str,
    period: str,
    date_from: str,
    date_to: str,
    closes: list[float],
    model_name: str,
    config: RunConfig,
    project_root: Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, Path]:
    if model_name not in {"lstm", "gru"}:
        raise ValueError(f"unsupported NN model_name={model_name!r}")

    train_result = train_nn_offline(
        closes=closes,
        ticker=ticker,
        date_from=date_from,
        date_to=date_to,
        horizon_days=config.horizon_days,
        window_size=config.window_size,
        rnn_type=model_name,
        hidden_size=config.hidden_size,
        dropout=config.dropout,
        max_epochs=config.max_epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        patience=config.patience,
        seed=config.seed,
        project_root=project_root,
    )

    stable_model_version = _stable_model_version(
        ticker=ticker,
        model_name=model_name,
        period=period,
        config=config,
    )
    stable_artifact_dir = _rename_artifact_dir(
        actual_dir=train_result.out_dir,
        ticker=ticker,
        stable_model_version=stable_model_version,
        project_root=project_root,
    )

    nn_result, predictions_df = _nn_predictions_from_artifact(
        artifact_dir_path=stable_artifact_dir,
        closes=closes,
    )
    predictions_df["ticker"] = ticker
    predictions_df["model"] = model_name
    predictions_df["period"] = period
    predictions_df["horizon_days"] = config.horizon_days

    report = {
        "created_at": _now_iso(),
        "ticker": ticker,
        "period": period,
        "date_from": date_from,
        "date_to": date_to,
        "model": model_name,
        "target_space": nn_result["target_space"],
        "horizon_days": nn_result["horizon_days"],
        "window_size": nn_result["window_size"],
        "hidden_size": nn_result["hidden_size"],
        "artifact_dir": str(stable_artifact_dir),
        "model_version": nn_result["model_version"],
        "metrics": nn_result["metrics"],
        "notes": {
            "n_samples": nn_result["n_samples"],
            "architecture": nn_result["architecture"],
        },
    }
    return report, predictions_df, stable_artifact_dir


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_predictions(path: Path, predictions_df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(path, index=False)


def _holdout_report_path(layout: OutputLayout, model_name: str, ticker: str, period: str, horizon_days: int) -> Path:
    return layout.reports_holdout / model_name / f"{model_name}_{ticker.lower()}_{period}_h{horizon_days}.json"


def _walk_forward_report_path(
    layout: OutputLayout,
    model_name: str,
    ticker: str,
    period: str,
    horizon_days: int,
) -> Path:
    return (
        layout.reports_walk_forward
        / model_name
        / f"walk_forward_{model_name}_{ticker.lower()}_{period}_h{horizon_days}.json"
    )


def _predictions_path(layout: OutputLayout, model_name: str, ticker: str, period: str, horizon_days: int) -> Path:
    return (
        layout.predictions_full
        / model_name
        / f"predictions_{model_name}_{ticker.lower()}_{period}_h{horizon_days}.csv"
    )


def _run_holdout_matrix(
    *,
    layout: OutputLayout,
    config: RunConfig,
    project_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for ticker in TICKERS:
        for period, (date_from, date_to) in PERIODS.items():
            closes = _fetch_closes(
                ticker=ticker,
                date_from=date_from,
                date_to=date_to,
                config=config,
            )
            for model_name in MODELS:
                report_path = _holdout_report_path(layout, model_name, ticker, period, config.horizon_days)
                predictions_path: Path | None = None
                model_artifact_dir: Path | None = None
                try:
                    if model_name == "baseline":
                        report, predictions_df = _baseline_holdout_report(
                            ticker=ticker,
                            period=period,
                            date_from=date_from,
                            date_to=date_to,
                            closes=closes,
                            config=config,
                        )
                    else:
                        report, predictions_df, model_artifact_dir = _nn_holdout_report(
                            ticker=ticker,
                            period=period,
                            date_from=date_from,
                            date_to=date_to,
                            closes=closes,
                            model_name=model_name,
                            config=config,
                            project_root=project_root,
                        )

                    _save_json(report_path, report)
                    if period == "full":
                        predictions_path = _predictions_path(
                            layout,
                            model_name,
                            ticker,
                            period,
                            config.horizon_days,
                        )
                        _save_predictions(predictions_path, predictions_df)

                    summary_rows.append(
                        {
                            "ticker": ticker,
                            "period": period,
                            "model": model_name,
                            "horizon_days": config.horizon_days,
                            "report_path": str(report_path),
                            "predictions_path": str(predictions_path) if predictions_path else None,
                            "artifact_dir": str(model_artifact_dir) if model_artifact_dir else None,
                            "mae": _safe_float(report["metrics"].get("mae")),
                            "rmse": _safe_float(report["metrics"].get("rmse")),
                            "mape": _safe_float(report["metrics"].get("mape")),
                            "directional_accuracy": _safe_float(report["metrics"].get("directional_accuracy")),
                        }
                    )
                    manifest_rows.append(
                        {
                            "stage": "holdout",
                            "status": "ok",
                            "ticker": ticker,
                            "period": period,
                            "model": model_name,
                            "report_path": str(report_path),
                            "predictions_path": str(predictions_path) if predictions_path else None,
                            "artifact_dir": str(model_artifact_dir) if model_artifact_dir else None,
                            "error": None,
                        }
                    )
                    print(f"[OK] holdout {ticker} {period} {model_name}: {report_path}")
                except Exception as exc:  # pragma: no cover - orchestration path
                    manifest_rows.append(
                        {
                            "stage": "holdout",
                            "status": "failed",
                            "ticker": ticker,
                            "period": period,
                            "model": model_name,
                            "report_path": str(report_path),
                            "predictions_path": str(predictions_path) if predictions_path else None,
                            "artifact_dir": str(model_artifact_dir) if model_artifact_dir else None,
                            "error": repr(exc),
                        }
                    )
                    print(f"[FAIL] holdout {ticker} {period} {model_name}: {exc}")

    return manifest_rows, summary_rows


def _run_walk_forward_matrix(
    *,
    layout: OutputLayout,
    config: RunConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    period = "full"
    date_from, date_to = PERIODS[period]

    for ticker in TICKERS:
        closes = _fetch_closes(
            ticker=ticker,
            date_from=date_from,
            date_to=date_to,
            config=config,
        )
        resolved_min_train_size = _resolve_min_train_size(
            n_points=len(closes),
            requested_min_train_size=None,
        )
        resolved_test_size = _resolve_test_size(
            n_points=len(closes),
            folds=config.folds,
            min_train_size=resolved_min_train_size,
            requested_test_size=None,
        )

        for model_name in MODELS:
            report_path = _walk_forward_report_path(layout, model_name, ticker, period, config.horizon_days)
            try:
                if model_name == "baseline":
                    report = run_walk_forward(
                        closes=closes,
                        ticker=ticker,
                        date_from=date_from,
                        date_to=date_to,
                        horizon_days=config.horizon_days,
                        folds=config.folds,
                        model="baseline",
                        min_train_size=resolved_min_train_size,
                        test_size=resolved_test_size,
                        baseline_method=config.baseline_method,
                        ma_window=config.ma_window,
                        window_size=config.window_size,
                        rnn_type="gru",
                        hidden_size=config.hidden_size,
                        dropout=config.dropout,
                        max_epochs=config.max_epochs,
                        batch_size=config.batch_size,
                        lr=config.lr,
                        patience=config.patience,
                        seed=config.seed,
                    )
                else:
                    report = run_walk_forward(
                        closes=closes,
                        ticker=ticker,
                        date_from=date_from,
                        date_to=date_to,
                        horizon_days=config.horizon_days,
                        folds=config.folds,
                        model="nn",
                        min_train_size=resolved_min_train_size,
                        test_size=resolved_test_size,
                        baseline_method=config.baseline_method,
                        ma_window=config.ma_window,
                        window_size=config.window_size,
                        rnn_type=model_name,
                        hidden_size=config.hidden_size,
                        dropout=config.dropout,
                        max_epochs=config.max_epochs,
                        batch_size=config.batch_size,
                        lr=config.lr,
                        patience=config.patience,
                        seed=config.seed,
                    )
                    report["model"] = model_name

                report["period"] = period
                _save_json(report_path, report)

                aggregate_metrics = report.get("aggregate_metrics", {})
                summary_rows.append(
                    {
                        "ticker": ticker,
                        "period": period,
                        "model": model_name,
                        "horizon_days": config.horizon_days,
                        "folds": config.folds,
                        "report_path": str(report_path),
                        "mae_mean": _safe_float(aggregate_metrics.get("mae_mean")),
                        "mae_std": _safe_float(aggregate_metrics.get("mae_std")),
                        "rmse_mean": _safe_float(aggregate_metrics.get("rmse_mean")),
                        "rmse_std": _safe_float(aggregate_metrics.get("rmse_std")),
                        "mape_mean": _safe_float(aggregate_metrics.get("mape_mean")),
                        "mape_std": _safe_float(aggregate_metrics.get("mape_std")),
                        "directional_accuracy_mean": _safe_float(
                            aggregate_metrics.get("directional_accuracy_mean")
                        ),
                        "directional_accuracy_std": _safe_float(
                            aggregate_metrics.get("directional_accuracy_std")
                        ),
                    }
                )
                manifest_rows.append(
                    {
                        "stage": "walk_forward",
                        "status": "ok",
                        "ticker": ticker,
                        "period": period,
                        "model": model_name,
                        "report_path": str(report_path),
                        "predictions_path": None,
                        "artifact_dir": None,
                        "error": None,
                    }
                )
                print(f"[OK] walk-forward {ticker} {model_name}: {report_path}")
            except Exception as exc:  # pragma: no cover - orchestration path
                manifest_rows.append(
                    {
                        "stage": "walk_forward",
                        "status": "failed",
                        "ticker": ticker,
                        "period": period,
                        "model": model_name,
                        "report_path": str(report_path),
                        "predictions_path": None,
                        "artifact_dir": None,
                        "error": repr(exc),
                    }
                )
                print(f"[FAIL] walk-forward {ticker} {model_name}: {exc}")

    return manifest_rows, summary_rows


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_manifest(
    *,
    path: Path,
    config: RunConfig,
    holdout_rows: list[dict[str, Any]],
    walk_forward_rows: list[dict[str, Any]],
    holdout_summary_rows: list[dict[str, Any]],
    walk_forward_summary_rows: list[dict[str, Any]],
) -> None:
    prediction_files = [
        row["predictions_path"]
        for row in holdout_rows
        if row.get("status") == "ok" and row.get("predictions_path")
    ]
    payload = {
        "created_at": _now_iso(),
        "config": asdict(config),
        "expected_counts": {
            "holdout_reports": len(TICKERS) * len(PERIODS) * len(MODELS),
            "walk_forward_reports": len(TICKERS) * len(MODELS),
            "prediction_files": len(TICKERS) * len(MODELS),
        },
        "actual_counts": {
            "holdout_ok": sum(1 for row in holdout_rows if row["status"] == "ok"),
            "holdout_failed": sum(1 for row in holdout_rows if row["status"] == "failed"),
            "walk_forward_ok": sum(1 for row in walk_forward_rows if row["status"] == "ok"),
            "walk_forward_failed": sum(1 for row in walk_forward_rows if row["status"] == "failed"),
            "prediction_files_created": len(prediction_files),
            "holdout_summary_rows": len(holdout_summary_rows),
            "walk_forward_summary_rows": len(walk_forward_summary_rows),
        },
        "prediction_files": prediction_files,
        "runs": {
            "holdout": holdout_rows,
            "walk_forward": walk_forward_rows,
        },
    }
    _save_json(path, payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--skip-walk-forward", action="store_true")
    parser.add_argument("--skip-holdout", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    layout = _build_layout(project_root)
    config = RunConfig()

    holdout_manifest_rows: list[dict[str, Any]] = []
    holdout_summary_rows: list[dict[str, Any]] = []
    if not args.skip_holdout:
        holdout_manifest_rows, holdout_summary_rows = _run_holdout_matrix(
            layout=layout,
            config=config,
            project_root=project_root,
        )
        _write_summary_csv(layout.tables_dir / "holdout_summary.csv", holdout_summary_rows)
        print(f"[OK] wrote {layout.tables_dir / 'holdout_summary.csv'}")

    walk_forward_manifest_rows: list[dict[str, Any]] = []
    walk_forward_summary_rows: list[dict[str, Any]] = []
    if not args.skip_walk_forward:
        walk_forward_manifest_rows, walk_forward_summary_rows = _run_walk_forward_matrix(
            layout=layout,
            config=config,
        )
        _write_summary_csv(layout.tables_dir / "walk_forward_summary.csv", walk_forward_summary_rows)
        print(f"[OK] wrote {layout.tables_dir / 'walk_forward_summary.csv'}")

    _write_manifest(
        path=layout.manifest_path,
        config=config,
        holdout_rows=holdout_manifest_rows,
        walk_forward_rows=walk_forward_manifest_rows,
        holdout_summary_rows=holdout_summary_rows,
        walk_forward_summary_rows=walk_forward_summary_rows,
    )
    print(f"[OK] wrote {layout.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
