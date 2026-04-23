"""
Full experiment runner for the ML service.

This module orchestrates a complete forecasting experiment for a single ticker.

Purpose
-------
Run the full ML evaluation workflow in one command and generate the standard
set of experiment reports used in the project and in the thesis evaluation.

Executed steps
--------------
1. Baseline model evaluation
2. Neural network model evaluation
3. Walk-forward validation for both baseline and neural network models

Outputs
-------
The runner produces or refreshes the following standardized reports:

    artifacts/reports/baseline_<ticker>.json
    artifacts/reports/nn_<ticker>.json
    artifacts/reports/walk_forward_<ticker>.json

Notes
-----
This module orchestrates ML-level experiments only.
It does not perform trading simulation or PnL calculation.
Trading backtests belong to the Engine service.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from app.config import FIGURES_DIR, REPORTS_DIR, TABLES_DIR, settings
from app.reports.plots import plot_error_distribution, plot_predictions, plot_walk_forward_error
from app.reports.tables import generate_metrics_table
from app.utils.random import set_global_seed


def _run_command(cmd: list[str]) -> None:
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _require_keys(data: dict, path: str, required_keys: list[str]) -> None:
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise KeyError(f"{path}: missing keys: {', '.join(missing)}")


def _extract_metrics_from_envelope(report: dict, report_name: str) -> dict:
    _require_keys(report, report_name, ["payload"])
    payload = report["payload"]
    _require_keys(payload, f"{report_name}.payload", ["metrics"])
    metrics = payload["metrics"]
    _require_keys(
        metrics,
        f"{report_name}.payload.metrics",
        ["mae", "rmse", "mape", "directional_accuracy"],
    )
    return metrics


def _extract_walk_forward_models(report: dict) -> dict:
    _require_keys(report, "walk_forward", ["payload"])
    payload = report["payload"]
    _require_keys(payload, "walk_forward.payload", ["models"])

    models = payload["models"]
    _require_keys(models, "walk_forward.payload.models", ["baseline", "nn"])

    for model_name in ["baseline", "nn"]:
        branch = models[model_name]
        _require_keys(
            branch,
            f"walk_forward.payload.models.{model_name}",
            ["aggregated", "per_fold"],
        )
        _require_keys(
            branch["aggregated"],
            f"walk_forward.payload.models.{model_name}.aggregated",
            [
                "mae_mean",
                "mae_std",
                "rmse_mean",
                "rmse_std",
                "mape_mean",
                "mape_std",
                "directional_accuracy_mean",
                "directional_accuracy_std",
            ],
        )

    return models


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--date-from", required=True)
    parser.add_argument("--date-to", required=True)
    parser.add_argument("--horizon-days", required=True, type=int)

    parser.add_argument("--exchange", default="moex")
    parser.add_argument("--asset-type", default="stocks")
    parser.add_argument("--currency", default="RUB")

    parser.add_argument("--baseline-method", choices=["naive", "moving_average"], default="naive")
    parser.add_argument("--ma-window", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--nn-artifact-dir", required=True)

    args = parser.parse_args()

    nn_artifact_dir = Path(args.nn_artifact_dir).resolve()
    if not nn_artifact_dir.exists():
        raise FileNotFoundError(f"nn artifact dir not found: {nn_artifact_dir}")
    if not nn_artifact_dir.is_dir():
        raise NotADirectoryError(f"nn artifact path is not a directory: {nn_artifact_dir}")

    set_global_seed(settings.global_seed)

    ticker_lower = args.ticker.lower()

    baseline_report_path = REPORTS_DIR / f"baseline_{ticker_lower}.json"
    nn_report_path = REPORTS_DIR / f"nn_{ticker_lower}.json"
    walk_forward_report_path = REPORTS_DIR / f"walk_forward_{ticker_lower}.json"
    metrics_table_path = TABLES_DIR / "metrics_comparison.csv"
    predictions_figure_path = FIGURES_DIR / f"predictions_comparison_{ticker_lower}.png"
    walk_forward_mae_figure_path = FIGURES_DIR / f"walk_forward_mae_mean_{ticker_lower}.png"
    walk_forward_rmse_figure_path = FIGURES_DIR / f"walk_forward_rmse_mean_{ticker_lower}.png"
    walk_forward_directional_accuracy_figure_path = (
            FIGURES_DIR / f"walk_forward_directional_accuracy_mean_{ticker_lower}.png"
    )
    walk_forward_summary_figure_path = FIGURES_DIR / f"walk_forward_summary_{ticker_lower}.png"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    baseline_cmd = [
        sys.executable,
        "-m",
        "app.pipelines.evaluate",
        "--ticker",
        args.ticker,
        "--exchange",
        args.exchange,
        "--asset-type",
        args.asset_type,
        "--currency",
        args.currency,
        "--date-from",
        args.date_from,
        "--date-to",
        args.date_to,
        "--horizon-days",
        str(args.horizon_days),
        "--baseline-method",
        args.baseline_method,
        "--ma-window",
        str(args.ma_window),
        "--seed",
        str(settings.global_seed),
        "--out",
        str(baseline_report_path),
    ]

    nn_cmd = [
        sys.executable,
        "-m",
        "app.pipelines.evaluate_nn",
        "--artifact-dir",
        str(nn_artifact_dir),
        "--ticker",
        args.ticker,
        "--exchange",
        args.exchange,
        "--asset-type",
        args.asset_type,
        "--currency",
        args.currency,
        "--date-from",
        args.date_from,
        "--date-to",
        args.date_to,
        "--horizon-days",
        str(args.horizon_days),
        "--out",
        str(nn_report_path),
    ]

    walk_forward_cmd = [
        sys.executable,
        "-m",
        "app.pipelines.walk_forward",
        "--ticker",
        args.ticker,
        "--date-from",
        args.date_from,
        "--date-to",
        args.date_to,
        "--model",
        "baseline",
        "--horizon-days",
        str(args.horizon_days),
        "--folds",
        str(args.folds),
    ]

    # Step 1. Evaluate the statistical baseline on the selected date range.
    print("[STEP] baseline evaluation")
    _run_command(baseline_cmd)

    # Step 2. Evaluate the trained neural network artifact on the same dataset.
    print("[STEP] nn evaluation")
    _run_command(nn_cmd)

    # Step 3. Run walk-forward validation and persist both baseline and NN
    # fold-level / aggregated metrics into a unified report.
    print("[STEP] walk-forward evaluation")
    _run_command(walk_forward_cmd)

    baseline_report = _load_json(baseline_report_path)
    nn_report = _load_json(nn_report_path)
    walk_forward_report = _load_json(walk_forward_report_path)

    baseline_metrics = _extract_metrics_from_envelope(
        baseline_report,
        "baseline",
    )
    nn_metrics = _extract_metrics_from_envelope(
        nn_report,
        "nn",
    )

    walk_forward_models = _extract_walk_forward_models(walk_forward_report)
    walk_forward_baseline_metrics = walk_forward_models["baseline"]["aggregated"]
    walk_forward_nn_metrics = walk_forward_models["nn"]["aggregated"]

    generate_metrics_table(
        baseline_report_path=baseline_report_path,
        nn_report_path=nn_report_path,
        walk_forward_report_path=walk_forward_report_path,
        output_path=metrics_table_path,
    )
    plot_predictions(
        baseline_report_path=baseline_report_path,
        nn_report_path=nn_report_path,
        ticker=args.ticker,
        output_path=predictions_figure_path,
    )
    plot_walk_forward_error(
        walk_forward_report_path=walk_forward_report_path,
        ticker=args.ticker,
        metric="mae_mean",
        output_path=walk_forward_mae_figure_path,
    )
    plot_walk_forward_error(
        walk_forward_report_path=walk_forward_report_path,
        ticker=args.ticker,
        metric="rmse_mean",
        output_path=walk_forward_rmse_figure_path,
    )
    plot_walk_forward_error(
        walk_forward_report_path=walk_forward_report_path,
        ticker=args.ticker,
        metric="directional_accuracy_mean",
        output_path=walk_forward_directional_accuracy_figure_path,
    )
    plot_error_distribution(
        walk_forward_report_path=walk_forward_report_path,
        ticker=args.ticker,
        output_path=walk_forward_summary_figure_path,
    )

    summary = {
        "ticker": args.ticker,
        "date_from": args.date_from,
        "date_to": args.date_to,
        "horizon_days": args.horizon_days,
        "reports": {
            "baseline": str(baseline_report_path),
            "nn": str(nn_report_path),
            "walk_forward": str(walk_forward_report_path),
        },
        "tables": {
            "metrics_comparison": str(metrics_table_path),
        },
        "figures": {
            "predictions_comparison": str(predictions_figure_path),
            "walk_forward_mae": str(walk_forward_mae_figure_path),
            "walk_forward_rmse": str(walk_forward_rmse_figure_path),
            "walk_forward_directional_accuracy": str(walk_forward_directional_accuracy_figure_path),
            "walk_forward_summary": str(walk_forward_summary_figure_path),
        },
        "metrics": {
            "baseline": baseline_metrics,
            "nn": nn_metrics,
            "walk_forward": {
                "baseline": walk_forward_baseline_metrics,
                "nn": walk_forward_nn_metrics,
            },
        },
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
