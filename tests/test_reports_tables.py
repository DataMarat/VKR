"""
Tests for CSV table artifacts generated from standardized experiment reports.

These tests validate that thesis-ready tabular outputs are produced with a
stable schema and expected rows for direct evaluation and walk-forward summary.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from app.reports.tables import generate_metrics_table


def _write_json(path: Path, payload: dict) -> None:
    """Write a JSON artifact fixture to disk."""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_generate_metrics_table_creates_expected_csv(tmp_path: Path) -> None:
    """
    Generate a metrics comparison CSV and verify the stable schema and
    expected rows for baseline, NN, and walk-forward summaries.
    """
    baseline_report_path = tmp_path / "baseline_test.json"
    nn_report_path = tmp_path / "nn_test.json"
    walk_forward_report_path = tmp_path / "walk_forward_test.json"
    output_path = tmp_path / "metrics_comparison.csv"

    _write_json(
        baseline_report_path,
        {
            "kind": "baseline",
            "payload": {
                "metrics": {
                    "mae": 10.0,
                    "rmse": 11.0,
                    "mape": 0.05,
                    "directional_accuracy": 0.6,
                }
            },
        },
    )
    _write_json(
        nn_report_path,
        {
            "kind": "nn",
            "payload": {
                "metrics": {
                    "mae": 8.0,
                    "rmse": 9.0,
                    "mape": 0.04,
                    "directional_accuracy": 0.7,
                }
            },
        },
    )
    _write_json(
        walk_forward_report_path,
        {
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
        },
    )

    result_path = generate_metrics_table(
        baseline_report_path=baseline_report_path,
        nn_report_path=nn_report_path,
        walk_forward_report_path=walk_forward_report_path,
        output_path=output_path,
    )

    assert result_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0

    with output_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert rows, "metrics CSV must contain data rows"
    assert rows[0].keys() == {
        "Model",
        "MAE",
        "RMSE",
        "MAPE",
        "Directional Accuracy",
    }

    model_names = [row["Model"] for row in rows]
    assert model_names == [
        "baseline",
        "nn",
        "baseline (walk-forward mean)",
        "nn (walk-forward mean)",
    ]

    assert rows[0]["MAE"] == "10.0"
    assert rows[1]["RMSE"] == "9.0"
    assert rows[2]["Directional Accuracy"] == "0.55"
    assert rows[3]["MAPE"] == "0.035"


def test_generate_metrics_table_without_walk_forward_creates_direct_rows_only(
    tmp_path: Path,
) -> None:
    """
    Verify that the direct evaluation CSV remains valid when walk-forward
    input is intentionally omitted.
    """
    baseline_report_path = tmp_path / "baseline_test.json"
    nn_report_path = tmp_path / "nn_test.json"
    output_path = tmp_path / "metrics_comparison.csv"

    _write_json(
        baseline_report_path,
        {
            "kind": "baseline",
            "payload": {
                "metrics": {
                    "mae": 10.0,
                    "rmse": 11.0,
                    "mape": 0.05,
                    "directional_accuracy": 0.6,
                }
            },
        },
    )
    _write_json(
        nn_report_path,
        {
            "kind": "nn",
            "payload": {
                "metrics": {
                    "mae": 8.0,
                    "rmse": 9.0,
                    "mape": 0.04,
                    "directional_accuracy": 0.7,
                }
            },
        },
    )

    generate_metrics_table(
        baseline_report_path=baseline_report_path,
        nn_report_path=nn_report_path,
        walk_forward_report_path=None,
        output_path=output_path,
    )

    with output_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert [row["Model"] for row in rows] == ["baseline", "nn"]


def test_generate_metrics_table_fails_on_missing_metrics(tmp_path: Path) -> None:
    """
    Fail fast when a standardized report does not contain the required
    metric contract.
    """
    baseline_report_path = tmp_path / "baseline_test.json"
    nn_report_path = tmp_path / "nn_test.json"

    _write_json(
        baseline_report_path,
        {
            "kind": "baseline",
            "payload": {},
        },
    )
    _write_json(
        nn_report_path,
        {
            "kind": "nn",
            "payload": {
                "metrics": {
                    "mae": 8.0,
                    "rmse": 9.0,
                    "mape": 0.04,
                    "directional_accuracy": 0.7,
                }
            },
        },
    )

    try:
        generate_metrics_table(
            baseline_report_path=baseline_report_path,
            nn_report_path=nn_report_path,
            output_path=tmp_path / "metrics_comparison.csv",
        )
    except KeyError as exc:
        assert "baseline.payload" in str(exc)
    else:
        raise AssertionError("expected KeyError for missing baseline metrics")

