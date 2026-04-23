import numpy as np
import pandas as pd
import pytest

from app.pipelines.walk_forward import run_walk_forward


class SyntheticMarketData:
    """Deterministic candles generator for walk-forward tests."""

    @staticmethod
    def build(n: int = 120) -> pd.DataFrame:
        ts = pd.date_range("2020-01-01", periods=n, freq="D")
        close = np.linspace(100.0, 200.0, n)
        return pd.DataFrame({"ts": ts, "close": close})


@pytest.fixture
def mock_marketdata(monkeypatch) -> None:
    """Mocks marketdata client to keep tests fast, stable, and isolated."""

    def mock_get_candles(**kwargs):
        df = SyntheticMarketData.build(120)
        return df.to_dict(orient="records")

    monkeypatch.setattr("app.pipelines.walk_forward.fetch_candles_1d", mock_get_candles)


def test_correct_number_of_folds(mock_marketdata) -> None:
    report = run_walk_forward(
        ticker="TEST",
        date_from="2020-01-01",
        date_to="2020-05-01",
        model_kind="baseline",
        horizon_days=5,
        folds=4,
    )

    folds = report["walk_forward"]["metrics_per_fold"]
    assert len(folds) == 4


def test_expanding_window_structure_and_fixed_horizon(mock_marketdata) -> None:
    """
    Verifies expanding-window walk-forward structure without relying on internal indices.

    We assert:
    - test horizon is fixed for every fold
    - train window expands monotonically
    - with a deterministic dataset length N, expanding-window math is consistent:
      fold_0 train_size == N - folds*horizon
      fold_i train_size == fold_0 train_size + i*horizon
    """

    total_points = 120
    horizon_days = 5
    folds_count = 4

    report = run_walk_forward(
        ticker="TEST",
        date_from="2020-01-01",
        date_to="2020-05-01",
        model_kind="baseline",
        horizon_days=horizon_days,
        folds=folds_count,
    )

    folds = report["walk_forward"]["metrics_per_fold"]

    expected_train0 = total_points - folds_count * horizon_days
    assert folds[0]["train_size"] == expected_train0

    prev_train_size = -1
    for i, fold in enumerate(folds):
        train_size = fold["train_size"]
        test_size = fold["test_size"]

        assert test_size == horizon_days
        assert train_size > prev_train_size
        assert train_size == expected_train0 + i * horizon_days

        prev_train_size = train_size


def test_aggregation_mean_and_std_are_correct(mock_marketdata) -> None:
    report = run_walk_forward(
        ticker="TEST",
        date_from="2020-01-01",
        date_to="2020-05-01",
        model_kind="baseline",
        horizon_days=5,
        folds=3,
    )

    folds = report["walk_forward"]["metrics_per_fold"]
    aggregated = report["walk_forward"]["aggregated"]

    for metric_key in ["mae", "rmse", "mape", "directional_accuracy"]:
        values = np.array([f["metrics"][metric_key] for f in folds], dtype=float)

        expected_mean = float(values.mean())
        expected_std = float(values.std())

        assert np.isclose(aggregated[f"{metric_key}_mean"], expected_mean)
        assert np.isclose(aggregated[f"{metric_key}_std"], expected_std)


def test_report_has_required_structure(mock_marketdata) -> None:
    """
    Keeps the report contract stable for the thesis JSON output.
    """

    report = run_walk_forward(
        ticker="TEST",
        date_from="2020-01-01",
        date_to="2020-05-01",
        model_kind="baseline",
        horizon_days=5,
        folds=2,
    )

    assert "run_id" in report
    assert "created_at" in report
    assert report["model"]["kind"] in {"baseline", "nn"}

    wf = report["walk_forward"]
    assert wf["folds"] == 2
    assert isinstance(wf["metrics_per_fold"], list)
    assert isinstance(wf["aggregated"], dict)

    per_fold = wf["metrics_per_fold"][0]
    assert "fold_idx" in per_fold
    assert "train_size" in per_fold
    assert "test_size" in per_fold
    assert "metrics" in per_fold

    metrics = per_fold["metrics"]
    for k in ["mae", "rmse", "mape", "directional_accuracy"]:
        assert k in metrics
        assert isinstance(metrics[k], (int, float))

