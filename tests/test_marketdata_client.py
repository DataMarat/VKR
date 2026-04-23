import pytest
import httpx

from app.providers.marketdata_client import (
    MarketDataBadRequestError,
    MarketDataClient,
    MarketDataNotFoundError,
    MarketDataUpstreamError,
)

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
async def test_marketdata_client_ok_arrays_format():
    payload = {
        "columns": ["ts", "open", "high", "low", "close", "volume"],
        "data": [
            ["2020-01-01", 1, 2, 0.5, 1.5, 100],
            ["2020-01-02", 1, 2, 0.5, 1.7, 110],
        ],
    }

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "GET"
        assert str(req.url).startswith("http://marketdata/api/v1/candles/1d/SBER")
        _assert_required_query(req)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    client = MarketDataClient(base_url="http://marketdata", timeout_seconds=5, transport=transport)

    df = await client.get_candles_1d_df(
        ticker="SBER",
        asset_type="stock",
        exchange="MOEX",
        currency="RUB",
        response_format="arrays",
    )

    assert "close" in df.columns
    assert len(df) == 2
    assert float(df["close"].iloc[0]) == 1.5


@pytest.mark.asyncio
async def test_marketdata_client_404_not_found():
    def handler(req: httpx.Request) -> httpx.Response:
        _assert_required_query(req)
        return httpx.Response(404, json={"error": {"code": "not_found"}})

    transport = httpx.MockTransport(handler)
    client = MarketDataClient(base_url="http://marketdata", timeout_seconds=5, transport=transport)

    with pytest.raises(MarketDataNotFoundError):
        await client.get_candles_1d_df(
            ticker="SBER",
            asset_type="stock",
            exchange="MOEX",
            currency="RUB",
        )


@pytest.mark.asyncio
async def test_marketdata_client_5xx_retries_then_ok():
    payload = {
        "columns": ["ts", "close"],
        "data": [
            ["2020-01-01", 1.0],
            ["2020-01-02", 2.0],
        ],
    }

    state = {"calls": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        _assert_required_query(req)
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(502, text="bad gateway")
        if state["calls"] == 2:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    client = MarketDataClient(base_url="http://marketdata", timeout_seconds=5, transport=transport)

    df = await client.get_candles_1d_df(
        ticker="SBER",
        asset_type="stock",
        exchange="MOEX",
        currency="RUB",
    )

    assert state["calls"] == 3
    assert len(df) == 2


@pytest.mark.asyncio
async def test_marketdata_client_5xx_exhaust_retries():
    state = {"calls": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        _assert_required_query(req)
        state["calls"] += 1
        return httpx.Response(500, text=f"err{state['calls']}")

    transport = httpx.MockTransport(handler)
    client = MarketDataClient(base_url="http://marketdata", timeout_seconds=5, transport=transport)

    with pytest.raises(MarketDataUpstreamError):
        await client.get_candles_1d_df(
            ticker="SBER",
            asset_type="stock",
            exchange="MOEX",
            currency="RUB",
        )

    assert state["calls"] == 3


@pytest.mark.asyncio
async def test_marketdata_client_bad_payload_missing_close():
    payload = {
        "columns": ["ts", "open"],
        "data": [["2020-01-01", 1.0]],
    }

    def handler(req: httpx.Request) -> httpx.Response:
        _assert_required_query(req)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    client = MarketDataClient(base_url="http://marketdata", timeout_seconds=5, transport=transport)

    with pytest.raises(MarketDataBadRequestError):
        await client.get_candles_1d_df(
            ticker="SBER",
            asset_type="stock",
            exchange="MOEX",
            currency="RUB",
        )
