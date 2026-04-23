"""
Plot builders for offline experiment artifacts.

This module generates thesis-ready PNG figures from the standardized
JSON reports produced by the ML experiment pipelines.

Current scope
-------------
- direct baseline vs NN metric comparison
- walk-forward aggregated metric comparison

Output
------
PNG files under:

    artifacts/figures/

These figures are intended for README/demo materials and direct reuse in the
final thesis after visual inspection.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from app.config import FIGURES_DIR


_DIRECT_METRICS = [
    ("mae", "MAE"),
    ("rmse", "RMSE"),
    ("mape", "MAPE"),
    ("directional_accuracy", "Directional Accuracy"),
]

_WALK_FORWARD_METRICS = [
    ("mae_mean", "MAE"),
    ("rmse_mean", "RMSE"),
    ("mape_mean", "MAPE"),
    ("directional_accuracy_mean", "Directional Accuracy"),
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
        ["mae", "rmse", "mape", "directional_accuracy"],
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


def _save_bar_chart(
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    output_path: Path,
) -> Path:
    """
    Render and save a single bar chart to PNG.

    The function uses one chart per figure to keep the output readable and
    thesis-friendly.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_predictions(
    baseline_report_path: Path,
    nn_report_path: Path,
    ticker: str,
    output_path: Path | None = None,
) -> Path:
    """
    Build a direct baseline-vs-NN metric comparison figure.

    Despite the historical name, the current implementation plots direct test
    metrics because the evaluation reports do not yet persist the full
    y_true/y_pred time series needed for a real fact-vs-forecast line chart.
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

    labels = []
    values = []
    for metric_key, metric_label in _DIRECT_METRICS:
        labels.extend([f"{metric_label}\nbaseline", f"{metric_label}\nnn"])
        values.extend(
            [
                float(baseline_metrics[metric_key]),
                float(nn_metrics[metric_key]),
            ]
        )

    target_path = output_path or (FIGURES_DIR / f"predictions_comparison_{ticker.lower()}.png")
    return _save_bar_chart(
        labels=labels,
        values=values,
        title=f"{ticker.upper()}: baseline vs NN direct evaluation metrics",
        ylabel="Metric value",
        output_path=target_path,
    )


def plot_walk_forward_error(
    walk_forward_report_path: Path,
    ticker: str,
    metric: str = "mae_mean",
    output_path: Path | None = None,
) -> Path:
    """
    Build a walk-forward aggregated metric comparison figure for both models.

    Supported metrics:
    - mae_mean
    - rmse_mean
    - mape_mean
    - directional_accuracy_mean
    """
    allowed_metrics = {key: label for key, label in _WALK_FORWARD_METRICS}
    if metric not in allowed_metrics:
        raise ValueError(
            "unsupported walk-forward metric: "
            f"{metric}. Expected one of: {', '.join(allowed_metrics.keys())}"
        )

    walk_forward_report = _load_json(walk_forward_report_path)
    models = _extract_walk_forward_aggregated(walk_forward_report)

    labels = ["baseline", "nn"]
    values = [
        float(models["baseline"][metric]),
        float(models["nn"][metric]),
    ]

    metric_label = allowed_metrics[metric]
    target_path = output_path or (FIGURES_DIR / f"walk_forward_{metric}_{ticker.lower()}.png")
    return _save_bar_chart(
        labels=labels,
        values=values,
        title=f"{ticker.upper()}: walk-forward {metric_label}",
        ylabel=metric_label,
        output_path=target_path,
    )


def plot_error_distribution(
    walk_forward_report_path: Path,
    ticker: str,
    output_path: Path | None = None,
) -> Path:
    """
    Build a summary comparison chart across aggregated walk-forward metrics.

    This figure provides one compact view across the key walk-forward mean
    metrics for both model branches.
    """
    walk_forward_report = _load_json(walk_forward_report_path)
    models = _extract_walk_forward_aggregated(walk_forward_report)

    labels = []
    values = []
    for metric_key, metric_label in _WALK_FORWARD_METRICS:
        labels.extend([f"{metric_label}\nbaseline", f"{metric_label}\nnn"])
        values.extend(
            [
                float(models["baseline"][metric_key]),
                float(models["nn"][metric_key]),
            ]
        )

    target_path = output_path or (FIGURES_DIR / f"walk_forward_summary_{ticker.lower()}.png")
    return _save_bar_chart(
        labels=labels,
        values=values,
        title=f"{ticker.upper()}: walk-forward aggregated metrics summary",
        ylabel="Metric value",
        output_path=target_path,
    )