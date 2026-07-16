from fastapi.testclient import TestClient

from app.main import app


def test_service_starts_without_models() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "no_models"
        assert client.get("/api/v1/models").json() == []


def test_prediction_without_model_returns_model_not_loaded() -> None:
    payload = {
        "model_key": "missing_model",
        "features": {
            "days_since_last_activity": 2,
            "days_since_last_purchase": 15,
            "never_purchased": False,
            "views_last_30_days": 17,
            "carts_last_30_days": 3,
            "previous_purchases": 4,
            "sessions_last_30_days": 8,
        },
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/predictions", json=payload)
        assert response.status_code == 503
        assert response.json()["code"] == "MODEL_NOT_LOADED"
