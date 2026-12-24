import math
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert
from sqlalchemy.exc import OperationalError, TimeoutError
from sqlalchemy.orm import Session

from app.core.security import create_access_token
from app.db.models import PredictionLog, User

TIMES = ("min_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms", "max_ms")


def seed(db: Session, durations: list[float]) -> None:
    db.execute(insert(PredictionLog), [
        {
            "sector": f"sector {i % 3 + 1}",
            "month": f"2024-{i % 12 + 1:02}",
            "prediction": 1000 + i,
            "model_version": f"gb-v{i % 2 + 1}",
            "duration_ms": value,
        }
        for i, value in enumerate(durations)
    ])
    db.commit()


def stats(client: TestClient) -> dict[str, float]:
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"total_requests", "mean_ms", *TIMES}
    assert type(data["total_requests"]) is int
    for key in (*TIMES, "mean_ms"):
        assert type(data[key]) in (int, float)
        assert math.isfinite(data[key]) and data[key] >= 0
    return data


def test_empty(client: TestClient) -> None:
    assert all(value == 0 for value in stats(client).values())


@pytest.mark.parametrize("durations", [
    pytest.param([0.0], id="single-zero"),
    pytest.param([0.123456789], id="single-fraction"),
    pytest.param([10.0, 0.0], id="two-interpolation"),
    pytest.param([50, 20, 40, 10, 30], id="odd-unsorted"),
    pytest.param([100, 8, 2, 1], id="even-asymmetric"),
    pytest.param([0.0] * 100, id="all-zero"),
    pytest.param([7.25] * 31, id="constant"),
    pytest.param([1, 1, 2, 2, 2, 2, 9, 9], id="ties"),
    pytest.param([1e-8, 2e-8, 7e-8], id="tiny"),
    pytest.param([0.1, 0.2, 0.3, 0.45, 0.55], id="decimal"),
    pytest.param([1.0] * 99 + [1e9], id="outlier"),
    pytest.param(list(range(100, -1, -1)), id="exact-ranks"),
    pytest.param(np.random.default_rng(42).lognormal(size=10001).tolist(), id="large"),
])
def test_distribution(client: TestClient, db: Session, durations: list[float]) -> None:
    seed(db, durations)
    result = stats(client)
    assert result["total_requests"] == len(durations)
    assert result["mean_ms"] == pytest.approx(
        math.fsum(durations) / len(durations), rel=1e-12, abs=1e-15
    )
    expected = np.percentile(durations, [0, 50, 90, 95, 99, 100], method="linear")
    actual = [result[key] for key in TIMES]
    assert actual == sorted(actual)
    assert actual == pytest.approx(expected.tolist(), rel=1e-12, abs=1e-15)


def test_public_contract(client: TestClient) -> None:
    route = client.get("/openapi.json").json()["paths"]["/stats"]["get"]
    assert not route.get("security")
    assert {"200", "503"} <= route["responses"].keys()
    assert client.post("/stats").status_code == 405


def test_repeat_reads_and_new_rows(client: TestClient, db: Session) -> None:
    seed(db, [10, 20])
    before = client.get("/history").json()
    first = stats(client)
    assert stats(client) == first
    assert client.get("/history").json() == before
    seed(db, [30])
    assert stats(client)["mean_ms"] == 20
    assert stats(client)["total_requests"] == 3


def test_real_forecasts(client: TestClient) -> None:
    query = {"sector": "sector 1", "month": "2024-08"}
    for _ in range(2):
        assert client.post("/forward", json=query).status_code == 200
    rows = client.get("/history").json()
    result = stats(client)
    assert result["total_requests"] == len(rows) == 2
    assert result["mean_ms"] == pytest.approx(sum(r["duration_ms"] for r in rows) / 2)


@pytest.mark.parametrize(("body", "status"), [
    ({}, 422),
    ({"sector": "sector 1", "month": "2024-13"}, 422),
    ({"sector": "sector 1", "month": "2099-01"}, 404),
    ({"sector": "sector 9999", "month": "2024-08"}, 404),
])
def test_failed_forecast(client: TestClient, db: Session, body: dict[str, str], status: int) -> None:
    seed(db, [2.5])
    before = stats(client)
    assert client.post("/forward", json=body).status_code == status
    assert stats(client) == before


def test_history_reset(client: TestClient, db: Session) -> None:
    db.add(User(username="stats_admin", role="admin", password_hash="unused"))
    seed(db, [1, 2, 3])
    assert client.delete("/history").status_code == 401
    assert stats(client)["total_requests"] == 3
    token = create_access_token(subject="stats_admin", role="admin")
    response = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json() == {"deleted_count": 3}
    assert all(value == 0 for value in stats(client).values())
    seed(db, [42])
    assert stats(client)["total_requests"] == 1
    assert stats(client)["p99_ms"] == 42


@pytest.mark.parametrize("error", [
    OperationalError("SELECT", {}, Exception("internal")),
    TimeoutError("internal"),
])
def test_database_failure(
    client: TestClient, db: Session, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(db, "execute", Mock(side_effect=error))
    response = client.get("/stats")
    assert response.status_code == 503
    assert response.json() == {"detail": "База данных недоступна"}
