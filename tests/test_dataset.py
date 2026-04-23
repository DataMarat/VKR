"""Unit tests for dataset utilities."""

from __future__ import annotations

import pytest

from app.dataset import build_windows


def test_build_windows_basic() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    ds = build_windows(values=values, window_size=2, horizon=2)

    assert ds.x == [
        [1.0, 2.0],
        [2.0, 3.0],
    ]
    assert ds.y == [
        [3.0, 4.0],
        [4.0, 5.0],
    ]


def test_build_windows_not_enough_data() -> None:
    with pytest.raises(ValueError):
        build_windows(values=[1.0, 2.0], window_size=2, horizon=2)

