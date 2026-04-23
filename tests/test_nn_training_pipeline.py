from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from app.pipelines.train_nn import train_nn_offline
from app.models.rnn_artifact import load_artifact


def _synthetic_series(n: int = 260) -> list[float]:
    out: list[float] = []
    for i in range(n):
        out.append(100.0 + 5.0 * math.sin(i / 10.0) + 0.1 * (i / n))
    return out


def test_nn_training_creates_artifact(tmp_path: Path) -> None:
    closes = _synthetic_series(280)

    res = train_nn_offline(
        closes=closes,
        ticker="TEST",
        date_from="2020-01-01",
        date_to="2020-12-31",
        horizon_days=7,
        window_size=30,
        rnn_type="gru",
        hidden_size=16,
        dropout=0.0,
        max_epochs=20,
        batch_size=16,
        lr=1e-2,
        patience=3,
        seed=42,
        project_root=tmp_path,
    )

    assert (res.out_dir / "model.pt").exists()
    assert (res.out_dir / "meta.json").exists()

    model, meta = load_artifact(art_dir=res.out_dir)
    assert meta["model_type"] == "nn"
    assert meta["architecture"] == "gru"
    assert int(meta["window_size"]) == 30
    assert int(meta["horizon_days"]) == 7

    x = torch.randn(4, 30, 1)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (4, 7)
