import numpy as np
import pytest
import httpx

from app.builders.time_series_dataset_builder import DatasetBuildConfig, build_time_series_dataset
from app.providers.marketdata_client import MarketDataClient

REQUIRED_QUERY = {
    "asset_type": "stock",
    "exchange": "MOEX",
    "currency": "RUB",
    "order": "asc",
    "format": "arrays",
}


def _assert_required_query(req: httpx.Request) -> None:
    params = dict(req.url.params)
    for k, v in REQUIRED_QUERY.items():
        assert params.get(k) == v, f"missing/invalid query param {k} (got {params.get(k)!r})"


@pytest.mark.asyncio
async def test_builder_no_cross_split_leakage_windows():
    """
    We craft data such that:
    - train close values ~ 1
    - val close values ~ 10
    - test close values ~ 100

    If any windows leak across splits, we'll see mixed regimes in windows.
    """
    ts = [f"2020-01-{i:02d}" for i in range(1, 31)]
    close = ([1.0] * 20) + ([10.0] * 5) + ([100.0] * 5)

    payload = {
        "columns": ["ts", "close"],
        "data": [[ts[i], close[i]] for i in range(30)],
    }

    def handler(req: httpx.Request) -> httpx.Response:
        _assert_required_query(req)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    client = MarketDataClient(base_url="http://marketdata", timeout_seconds=5, transport=transport)

    cfg = DatasetBuildConfig(
        ticker="SBER",
        window_size=3,
        horizon=1,
        train_ratio=20 / 30,  # 20
        val_ratio=5 / 30,  # 5
    )
    ds = await build_time_series_dataset(client=client, cfg=cfg)

    assert ds.X_train.shape[1] == 3
    assert ds.y_train.shape[1] == 1

    # Since scaler fit on train (mean ~1), transformed train should be near 0
    assert np.all(np.abs(ds.X_train) < 1e-6)

    # Val regime is 10 => positive z-scores; test regime is 100 => even larger
    assert np.all(ds.X_val > 0.0)
    assert np.all(ds.X_test > ds.X_val.max())
