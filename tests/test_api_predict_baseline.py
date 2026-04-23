import httpx
from fastapi.testclient import TestClient
from datetime import date, timedelta

from app.main import app


def test_api_predict_baseline_smoke(monkeypatch):
    # Patch MarketDataClient at usage site (app.api_v1.predict), not at definition site.
    import app.api_v1.predict as predict_mod

    start = date(2020, 1, 1)
    payload = {
        "columns": ["ts", "close"],
        "data": [[(start + timedelta(days=i)).isoformat(), 100.0] for i in range(0, 60)],
    }

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)

    orig_cls = predict_mod.MarketDataClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_cls(*args, **kwargs)

    monkeypatch.setattr(predict_mod, "MarketDataClient", patched_client)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/predict",
        json={
            "date_from": "2020-03-01",
            "horizon_days": 3,
            "asset": {"asset_type": "stocks", "exchange": "MOEX", "asset_name": "SBER", "currency": "RUB"},
            "model": "baseline",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["model"] == "baseline"
    assert len(data["points"]) == 3
    assert data["points"][0]["y"] == 100.0
