"""
Tests for PNG figure artifacts generated from standardized experiment reports.

These tests validate that the plotting helpers create non-empty PNG files
from stable report contracts and reject unsupported walk-forward metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.reports.plots import (
    plot_error_distribution,
    plot_predictions,
    plot_walk_forward_error,
)


def _write_json(path: Path, payload: dict) -> None:
    """Write a JSON artifact fixture to disk."""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _build_baseline_report() -> dict:
    """Build a minimal standardized baseline evaluation report."""
    return {
        "kind": "baseline",
        "payload": {
            "metrics": {
                "mae": 10.0,
                "rmse": 11.0,
                "mape": 0.05,
                "directional_accuracy": 0.6,
            }
        },
    }


def _build_nn_report() -> dict:
    """Build a minimal standardized neural network evaluation report."""
    return {
        "kind": "nn",
        "payload": {
            "metrics": {
                "mae": 8.0,
                "rmse": 9.0,
                "mape": 0.04,
                "directional_accuracy": 0.7,
            }
        },
    }


def _build_walk_forward_report() -> dict:
    """Build a minimal standardized walk-forward report."""
    return {
        "kind": "walk_forward",
        "payload": {
            "models": {
                "baseline": {
                    "aggregated": {
                        "mae_mean": 12.0,
                        "mae_std": 1.0,
                        "rmse_mean": 13.0,
                        "rmse_std": 1.1,
                        "mape_mean": 0.06,
                        "mape_std": 0.01,
                        "directional_accuracy_mean": 0.55,
                        "directional_accuracy_std": 0.05,
                    },
                    "per_fold": [],
                },
                "nn": {
                    "aggregated": {
                        "mae_mean": 7.5,
                        "mae_std": 0.9,
                        "rmse_mean": 8.2,
                        "rmse_std": 1.0,
                        "mape_mean": 0.035,
                        "mape_std": 0.008,
                        "directional_accuracy_mean": 0.68,
                        "directional_accuracy_std": 0.04,
                    },
                    "per_fold": [],
                },
            }
        },
    }


def test_plot_predictions_creates_png(tmp_path: Path) -> None:
    """
    Verify that the direct metric comparison figure is created and non-empty.
    """
    baseline_report_path = tmp_path / "baseline_test.json"
    nn_report_path = tmp_path / "nn_test.json"
    output_path = tmp_path / "predictions_comparison_test.png"

    _write_json(baseline_report_path, _build_baseline_report())
    _write_json(nn_report_path, _build_nn_report())

    result_path = plot_predictions(
        baseline_report_path=baseline_report_path,
        nn_report_path=nn_report_path,
        ticker="TEST",
        output_path=output_path,
    )

    assert result_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_walk_forward_error_creates_png(tmp_path: Path) -> None:
    """
    Verify that an aggregated walk-forward metric figure is created and
    non-empty for a supported metric.
    """
    walk_forward_report_path = tmp_path / "walk_forward_test.json"
    output_path = tmp_path / "walk_forward_mae_mean_test.png"

    _write_json(walk_forward_report_path, _build_walk_forward_report())

    result_path = plot_walk_forward_error(
        walk_forward_report_path=walk_forward_report_path,
        ticker="TEST",
        metric="mae_mean",
        output_path=output_path,
    )

    assert result_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_error_distribution_creates_png(tmp_path: Path) -> None:
    """
    Verify that the summary walk-forward figure is created and non-empty.
    """
    walk_forward_report_path = tmp_path / "walk_forward_test.json"
    output_path = tmp_path / "walk_forward_summary_test.png"

    _write_json(walk_forward_report_path, _build_walk_forward_report())

    result_path = plot_error_distribution(
        walk_forward_report_path=walk_forward_report_path,
        ticker="TEST",
        output_path=output_path,
    )

    assert result_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_walk_forward_error_rejects_unsupported_metric(tmp_path: Path) -> None:
    """
    Validate explicit failure on unsupported walk-forward metrics so that the
    plotting contract remains predictable.
    """
    walk_forward_report_path = tmp_path / "walk_forward_test.json"
    _write_json(walk_forward_report_path, _build_walk_forward_report())

    with pytest.raises(ValueError, match="unsupported walk-forward metric"):
        plot_walk_forward_error(
            walk_forward_report_path=walk_forward_report_path,
            ticker="TEST",
            metric="median_absolute_error",
            output_path=tmp_path / "invalid.png",
        )

