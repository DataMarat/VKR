"""
Metrics for forecasting quality evaluation.

All functions are pure and JSON-friendly (floats + strings).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from statistics import mean
from typing import Iterable, Sequence


@dataclass(frozen=True)
class MetricsResult:
    mae: float
    rmse: float
    mape: float
    directional_accuracy: float

    # documentation fields for report/diagnostics
    mape_policy: str
    directional_accuracy_def: str

    def to_dict(self) -> dict:
        return asdict(self)


def _to_floats(xs: Iterable[float]) -> list[float]:
    return [float(x) for x in xs]


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = _to_floats(y_true)
    yp = _to_floats(y_pred)
    if len(yt) == 0:
        return 0.0
    return float(mean(abs(a - b) for a, b in zip(yt, yp)))


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = _to_floats(y_true)
    yp = _to_floats(y_pred)
    if len(yt) == 0:
        return 0.0
    mse = float(mean((a - b) ** 2 for a, b in zip(yt, yp)))
    return float(sqrt(mse))


def mape_masked(y_true: Sequence[float], y_pred: Sequence[float], *, eps: float = 1e-12) -> float:
    """
    Policy: masked_y_eq_0 (ignore points where |y_true| <= eps).
    Returned value is fraction (0..inf), not percent.
    """
    yt = _to_floats(y_true)
    yp = _to_floats(y_pred)

    parts: list[float] = []
    for a, b in zip(yt, yp):
        if abs(a) <= eps:
            continue
        parts.append(abs((a - b) / a))

    if not parts:
        return 0.0
    return float(mean(parts))


def directional_accuracy(*, y_true: Sequence[float], y_pred: Sequence[float], y_prev: Sequence[float]) -> float:
    """
    Definition:
    compare sign(y[t]-y_prev[t]) vs sign(yhat[t]-y_prev[t]).
    """
    yt = _to_floats(y_true)
    yp = _to_floats(y_pred)
    y0 = _to_floats(y_prev)

    if not yt:
        return 0.0

    def _sgn(x: float) -> int:
        if x > 0:
            return 1
        if x < 0:
            return -1
        return 0

    hits = 0
    total = 0
    for a, b, p in zip(yt, yp, y0):
        total += 1
        if _sgn(a - p) == _sgn(b - p):
            hits += 1

    return float(hits / total) if total else 0.0


def compute_metrics(*, y_true: Sequence[float], y_pred: Sequence[float], y_prev: Sequence[float]) -> MetricsResult:
    return MetricsResult(
        mae=mae(y_true, y_pred),
        rmse=rmse(y_true, y_pred),
        mape=mape_masked(y_true, y_pred),
        directional_accuracy=directional_accuracy(y_true=y_true, y_pred=y_pred, y_prev=y_prev),
        mape_policy="masked_y_eq_0",
        directional_accuracy_def="sign(y[t]-y[t-1]) vs sign(yhat[t]-y[t-1])",
    )
