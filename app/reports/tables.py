"""
Tabular experiment artifacts for the ML service.

This module builds thesis-ready comparison tables from the standardized JSON
reports produced by the experiment pipelines.

Current scope
-------------
- metrics comparison table for baseline vs neural network evaluation
- optional inclusion of walk-forward aggregated metrics in the same CSV

Output
------
CSV files under:

    artifacts/tables/

The generated table is intended for further use in the thesis text,
appendices, and demo materials.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from app.config import TABLES_DIR


_METRIC_COLUMNS = [
    "mae",
    "rmse",
    "mape",
    "directional_accuracy",
]


def _load_json(path: Path) -> dict:
    """Load a JSON artifact from disk and fail fast if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _require_keys(data: dict, path: str, required_keys: list[str]) -> None:
    """Validate that a dictionary contains all required keys."""
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise KeyError(f"{path}: missing keys: {', '.join(missing)}")


def _extract_metrics_from_envelope(report: dict, report_name: str) -> dict:
    """
    Extract flat evaluation metrics from a standardized report envelope.

    Expected structure:
        report["payload"]["metrics"]
    """
    _require_keys(report, report_name, ["payload"])
    payload = report["payload"]
    _require_keys(payload, f"{report_name}.payload", ["metrics"])

    metrics = payload["metrics"]
    _require_keys(
        metrics,
        f"{report_name}.payload.metrics",
        _METRIC_COLUMNS,
    )
    return metrics


def _extract_walk_forward_aggregated(report: dict) -> dict[str, dict]:
    """
    Extract aggregated walk-forward metrics for both model branches.

    Expected structure:
        report["payload"]["models"]["baseline"]["aggregated"]
        report["payload"]["models"]["nn"]["aggregated"]
    """
    _require_keys(report, "walk_forward", ["payload"])
    payload = report["payload"]
    _require_keys(payload, "walk_forward.payload", ["models"])

    models = payload["models"]
    _require_keys(models, "walk_forward.payload.models", ["baseline", "nn"])

    result: dict[str, dict] = {}
    for model_name in ["baseline", "nn"]:
        branch = models[model_name]
        _require_keys(
            branch,
            f"walk_forward.payload.models.{model_name}",
            ["aggregated"],
        )
        result[model_name] = branch["aggregated"]

    return result


def _build_row(model: str, metrics: dict) -> dict[str, float | str]:
    """Build a normalized CSV row for direct model-to-model comparison."""
    return {
        "Model": model,
        "MAE": metrics["mae"],
        "RMSE": metrics["rmse"],
        "MAPE": metrics["mape"],
        "Directional Accuracy": metrics["directional_accuracy"],
    }


def _build_walk_forward_row(model: str, metrics: dict) -> dict[str, float | str]:
    """
    Build a normalized CSV row from walk-forward aggregated metrics.

    The CSV keeps one canonical schema, therefore aggregated means are mapped
    to the same metric columns used by the direct evaluation rows.
    """
    return {
        "Model": f"{model} (walk-forward mean)",
        "MAE": metrics["mae_mean"],
        "RMSE": metrics["rmse_mean"],
        "MAPE": metrics["mape_mean"],
        "Directional Accuracy": metrics["directional_accuracy_mean"],
    }


def generate_metrics_table(
    baseline_report_path: Path,
    nn_report_path: Path,
    walk_forward_report_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """
    Generate a CSV comparison table for thesis-ready experiment reporting.

    Parameters
    ----------
    baseline_report_path:
        Path to baseline_<ticker>.json.
    nn_report_path:
        Path to nn_<ticker>.json.
    walk_forward_report_path:
        Optional path to walk_forward_<ticker>.json. If provided, aggregated
        walk-forward rows for baseline and NN are added to the same table.
    output_path:
        Optional explicit output path. Defaults to
        artifacts/tables/metrics_comparison.csv.

    Returns
    -------
    Path
        Path to the generated CSV file.
    """
    baseline_report = _load_json(baseline_report_path)
    nn_report = _load_json(nn_report_path)

    baseline_metrics = _extract_metrics_from_envelope(
        baseline_report,
        "baseline",
    )
    nn_metrics = _extract_metrics_from_envelope(
        nn_report,
        "nn",
    )

    rows = [
        _build_row("baseline", baseline_metrics),
        _build_row("nn", nn_metrics),
    ]

    if walk_forward_report_path is not None:
        walk_forward_report = _load_json(walk_forward_report_path)
        walk_forward_models = _extract_walk_forward_aggregated(walk_forward_report)
        rows.append(_build_walk_forward_row("baseline", walk_forward_models["baseline"]))
        rows.append(_build_walk_forward_row("nn", walk_forward_models["nn"]))

    target_path = output_path or (TABLES_DIR / "metrics_comparison.csv")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with target_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Model", "MAE", "RMSE", "MAPE", "Directional Accuracy"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return target_path