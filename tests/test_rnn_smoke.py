from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from app.models.rnn import RNNRegressor


@pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
def test_rnn_forward_shape(rnn_type: str) -> None:
    model = RNNRegressor(input_size=1, hidden_size=8, horizon=7, rnn_type=rnn_type, dropout=0.0)
    x = torch.randn(2, 60, 1)
    y = model(x)
    assert tuple(y.shape) == (2, 7)
