import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import PredictionLog

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "forecast.csv"


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Forecast API tests"
    assert data["version"] == "0.1.0"
    assert data["description"]
    assert data["model"] == "Gradient Boosting"
    assert data["model_version"] == "gb-v1"


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "database": "connected",
    }


@pytest.mark.parametrize(("sector", "month", "reference_id"), [
    ("sector 1", "2024-08", "2024 Aug_sector 1"),
    ("sector 95", "2025-01", "2025 Jan_sector 95"),
    ("sector 96", "2025-07", "2025 Jul_sector 96"),
])
def test_forecast_matches_checkpoint_3(
    client: TestClient, db: Session, sector: str, month: str, reference_id: str
) -> None:
    with REFERENCE.open(encoding="utf-8", newline="") as file:
        expected, = [
            float(row["new_house_transaction_amount"])
            for row in csv.DictReader(file) if row["id"] == reference_id
        ]
    query = {"sector": sector, "month": month}
    response = client.post("/forward", json=query)
    assert response.status_code == 200
    assert response.json() == {
        **query,
        "prediction": pytest.approx(expected, abs=1e-6, rel=0),
        "model_version": "gb-v1",
    }
    record = db.scalars(select(PredictionLog)).one()
    assert (record.sector, record.month) == (sector, month)
    assert record.prediction == response.json()["prediction"]
    assert record.model_version == "gb-v1"
    assert record.duration_ms >= 0
    assert record.created_at.tzinfo is not None


@pytest.mark.parametrize(("sector", "month", "status"), [
    ("4", "2024-08", 422),
    ("sector -1", "2024-08", 422),
    ("sector 4", "2024-00", 422),
    ("sector 4", "2024-8", 422),
    ("sector 4", "2024-07", 404),
    ("sector 4", "2025-08", 404),
    ("sector 0", "2024-08", 404),
    ("sector 97", "2024-08", 404),
])
def test_invalid_or_unavailable_forecast(
    client: TestClient, db: Session, sector: str, month: str, status: int
) -> None:
    response = client.post("/forward", json={"sector": sector, "month": month})
    assert response.status_code == status
    assert response.json()["detail"]
    assert db.scalar(select(PredictionLog.id)) is None


def test_extra_field_rejected(client: TestClient) -> None:
    query = {"sector": "sector 1", "month": "2024-08", "extra": 1}
    assert client.post("/forward", json=query).status_code == 422
