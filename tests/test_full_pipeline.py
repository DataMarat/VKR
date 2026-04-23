"""
Smoke test for the full ML experiment pipeline.

This test validates the end-to-end experiment orchestration for a single ticker.

Purpose
-------
Verify that the full experiment runner executes successfully and produces
all required standardized reports for downstream analysis.

Validated artifacts
-------------------
- baseline_<ticker>.json
- nn_<ticker>.json
- walk_forward_<ticker>.json
- metrics_comparison.csv
- experiment PNG figures

Validation scope
----------------
1. The orchestration command exits successfully.
2. All required report files are created.
3. Baseline and NN evaluation reports contain the standardized envelope format.
4. Walk-forward report contains aggregated results for both baseline and NN models.

Notes
-----
This is a smoke/integration-style test.
It validates orchestration and report generation, not model quality thresholds.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_full_pipeline_generates_reports() -> None:
    """
    Run the full experiment pipeline for a compact historical interval and
    verify that all standardized report files are generated with the expected
    top-level structure.
    """
    reports_dir = Path("/app/artifacts/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    baseline_report_path = reports_dir / "baseline_sber.json"
    nn_report_path = reports_dir / "nn_sber.json"
    walk_forward_report_path = reports_dir / "walk_forward_sber.json"

    tables_dir = Path("/app/artifacts/tables")
    figures_dir = Path("/app/artifacts/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_table_path = tables_dir / "metrics_comparison.csv"
    predictions_figure_path = figures_dir / "predictions_comparison_sber.png"
    walk_forward_mae_figure_path = figures_dir / "walk_forward_mae_mean_sber.png"
    walk_forward_rmse_figure_path = figures_dir / "walk_forward_rmse_mean_sber.png"
    walk_forward_directional_accuracy_figure_path = (
        figures_dir / "walk_forward_directional_accuracy_mean_sber.png"
    )
    walk_forward_summary_figure_path = figures_dir / "walk_forward_summary_sber.png"

    # Remove old artifacts to ensure that the test validates fresh outputs
    # produced by the current pipeline run.
    for path in [
        baseline_report_path,
        nn_report_path,
        walk_forward_report_path,
        metrics_table_path,
        predictions_figure_path,
        walk_forward_mae_figure_path,
        walk_forward_rmse_figure_path,
        walk_forward_directional_accuracy_figure_path,
        walk_forward_summary_figure_path,
    ]:
        if path.exists():
            path.unlink()

    cmd = [
        sys.executable,
        "-m",
        "app.pipelines.run_experiment",
        "--ticker",
        "SBER",
        "--date-from",
        "2020-01-01",
        "--date-to",
        "2020-12-31",
        "--horizon-days",
        "7",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)

    assert result.returncode == 0, (
        "run_experiment.py exited with non-zero status.\n"
        f"STDOUT:\n{result.stdout}\n\n"
        f"STDERR:\n{result.stderr}"
    )

    assert baseline_report_path.exists(), "baseline report was not created"
    assert nn_report_path.exists(), "nn report was not created"
    assert walk_forward_report_path.exists(), "walk-forward report was not created"
    assert metrics_table_path.exists(), "metrics comparison table was not created"
    assert predictions_figure_path.exists(), "predictions comparison figure was not created"
    assert walk_forward_mae_figure_path.exists(), "walk-forward MAE figure was not created"
    assert walk_forward_rmse_figure_path.exists(), "walk-forward RMSE figure was not created"
    assert walk_forward_directional_accuracy_figure_path.exists(), (
        "walk-forward directional accuracy figure was not created"
    )
    assert walk_forward_summary_figure_path.exists(), "walk-forward summary figure was not created"

    assert metrics_table_path.stat().st_size > 0, "metrics comparison table is empty"
    assert predictions_figure_path.stat().st_size > 0, "predictions comparison figure is empty"
    assert walk_forward_mae_figure_path.stat().st_size > 0, "walk-forward MAE figure is empty"
    assert walk_forward_rmse_figure_path.stat().st_size > 0, "walk-forward RMSE figure is empty"
    assert walk_forward_directional_accuracy_figure_path.stat().st_size > 0, (
        "walk-forward directional accuracy figure is empty"
    )
    assert walk_forward_summary_figure_path.stat().st_size > 0, (
        "walk-forward summary figure is empty"
    )

    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    nn_report = json.loads(nn_report_path.read_text(encoding="utf-8"))
    walk_forward_report = json.loads(walk_forward_report_path.read_text(encoding="utf-8"))

    assert baseline_report["kind"] == "baseline"
    assert nn_report["kind"] == "nn"
    assert walk_forward_report["kind"] == "walk_forward"

    assert "payload" in baseline_report
    assert "payload" in nn_report
    assert "payload" in walk_forward_report

    assert "metrics" in baseline_report["payload"]
    assert "metrics" in nn_report["payload"]

    for metrics in [
        baseline_report["payload"]["metrics"],
        nn_report["payload"]["metrics"],
    ]:
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "mape" in metrics
        assert "directional_accuracy" in metrics

    assert "models" in walk_forward_report["payload"]
    assert "baseline" in walk_forward_report["payload"]["models"]
    assert "nn" in walk_forward_report["payload"]["models"]

    assert "aggregated" in walk_forward_report["payload"]["models"]["baseline"]
    assert "aggregated" in walk_forward_report["payload"]["models"]["nn"]
    assert "per_fold" in walk_forward_report["payload"]["models"]["baseline"]
    assert "per_fold" in walk_forward_report["payload"]["models"]["nn"]

    assert isinstance(walk_forward_report["payload"]["models"]["baseline"]["per_fold"], list)
    assert isinstance(walk_forward_report["payload"]["models"]["nn"]["per_fold"], list)

    for aggregated in [
        walk_forward_report["payload"]["models"]["baseline"]["aggregated"],
        walk_forward_report["payload"]["models"]["nn"]["aggregated"],
    ]:
        assert "mae_mean" in aggregated
        assert "mae_std" in aggregated
        assert "rmse_mean" in aggregated
        assert "rmse_std" in aggregated
        assert "mape_mean" in aggregated
        assert "mape_std" in aggregated
        assert "directional_accuracy_mean" in aggregated
        assert "directional_accuracy_std" in aggregated

    expected_report_names = {
        "baseline_sber.json",
        "nn_sber.json",
        "walk_forward_sber.json",
    }

    actual_report_names = {
        path.name
        for path in reports_dir.glob("*sber.json")
    }

    assert actual_report_names == expected_report_names, (
        "unexpected report set generated for ticker SBER.\n"
        f"Expected: {sorted(expected_report_names)}\n"
        f"Actual: {sorted(actual_report_names)}"
    )
