from __future__ import annotations

from app.baseline import moving_average_forecast


def test_moving_average_forecast_constant_mean_and_shape():
    series = [1, 2, 3, 4, 5]
    y = moving_average_forecast(series, horizon=3, window=3)
    # mean(last 3) = (3+4+5)/3 = 4
    assert y == [4.0, 4.0, 4.0]

