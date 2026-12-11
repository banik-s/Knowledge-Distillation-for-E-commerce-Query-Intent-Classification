"""FastAPI integration tests using TestClient against the distilled student checkpoint."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.serving.app import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["device"] == "cpu"
        assert "roberta_soft_kl" in data["model_dir"]
        assert isinstance(data["quantized"], bool)


def test_predict_single_queries() -> None:
    with TestClient(app) as client:
        resp = client.post("/predict", json={"query": "buy sony wh-1000xm5"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["intent"] == "transactional"
        assert 0.0 <= data["confidence"] <= 1.0
        assert len(data["probabilities"]) == 5
        assert abs(sum(data["probabilities"].values()) - 1.0) <= 1e-3
        assert data["latency_ms"] > 0.0

        cmp_resp = client.post("/predict", json={"query": "nike vs adidas running shoes"})
        assert cmp_resp.status_code == 200
        assert cmp_resp.json()["intent"] == "comparison"


def test_predict_batch_endpoint() -> None:
    queries = [
        "amazon login",
        "how does active noise cancellation work",
        "track my shipment on target",
    ]
    with TestClient(app) as client:
        resp = client.post("/predict/batch", json={"queries": queries})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["predictions"]) == 3
        assert data["total_latency_ms"] > 0.0
        for pred in data["predictions"]:
            assert len(pred["probabilities"]) == 5
            assert abs(sum(pred["probabilities"].values()) - 1.0) <= 1e-3


def test_validation_errors() -> None:
    with TestClient(app) as client:
        blank_resp = client.post("/predict", json={"query": "   "})
        assert blank_resp.status_code == 422

        too_many = client.post("/predict/batch", json={"queries": ["buy shoes"] * 65})
        assert too_many.status_code == 422
