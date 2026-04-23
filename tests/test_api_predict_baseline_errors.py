import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app


def _patch_marketdata_client(monkeypatch, transport: httpx.AsyncBaseTransport):
    import app.api_v1.predict as predict_mod

    orig_cls = predict_mod.MarketDataClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_cls(*args, **kwargs)

    monkeypatch.setattr(predict_mod, "MarketDataClient", patched_client)


@pytest.mark.parametrize("status_code", [404])
def test_api_predict_baseline_404_returns_422(monkeypatch, status_code):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": {"code": "not_found"}})

    transport = httpx.MockTransport(handler)
    _patch_marketdata_client(monkeypatch, transport)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/predict",
        json={
            "date_from": "2020-03-01",
            "horizon_days": 5,
            "asset": {"asset_type": "stocks", "exchange": "moex", "asset_name": "NOPE", "currency": "RUB"},
            "model": "baseline",
        },
    )
    assert resp.status_code == 422


def test_api_predict_baseline_transport_error_returns_503(monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=req)

    transport = httpx.MockTransport(handler)
    _patch_marketdata_client(monkeypatch, transport)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/predict",
        json={
            "date_from": "2020-03-01",
            "horizon_days": 5,
            "asset": {"asset_type": "stocks", "exchange": "moex", "asset_name": "SBER", "currency": "RUB"},
            "model": "baseline",
        },
    )
    assert resp.status_code == 503
    