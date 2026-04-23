from __future__ import annotations

from app.metrics import compute_metrics


def test_metrics_known_values():
    # y_prev anchors:
    # y_prev = [10, 10, 12]
    y_true = [10, 12, 11]
    y_pred = [10, 11, 13]
    y_prev = [10, 10, 12]

    r = compute_metrics(y_true=y_true, y_pred=y_pred, y_prev=y_prev)

    # MAE = (0 + 1 + 2) / 3 = 1
    assert abs(r.mae - 1.0) < 1e-12

    # RMSE = sqrt((0^2 + 1^2 + 2^2)/3) = sqrt(5/3)
    assert abs(r.rmse - (5 / 3) ** 0.5) < 1e-12

    # MAPE masked: y_true all non-zero
    # = mean(|0/10|, |1/12|, |2/11|)
    expected = (0.0 + (1 / 12) + (2 / 11)) / 3
    assert abs(r.mape - expected) < 1e-12

    # Directional accuracy:
    # t1: true 10-10=0 vs pred 10-10=0 => hit
    # t2: true 12-10>0 vs pred 11-10>0 => hit
    # t3: true 11-12<0 vs pred 13-12>0 => miss
    assert abs(r.directional_accuracy - (2 / 3)) < 1e-12

