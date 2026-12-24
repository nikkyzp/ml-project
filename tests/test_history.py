import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.db.models import PredictionLog


@pytest.fixture
def records(db: Session) -> list[int]:
    rows = [
        PredictionLog(
            sector=f"sector {sector}", month=f"2024-{month:02d}",
            prediction=float(i), duration_ms=1.5, model_version="gb-v1",
        )
        for i, (sector, month) in enumerate([(1, 8), (2, 8), (1, 9), (1, 8), (2, 9)])
    ]
    db.add_all(rows)
    db.commit()
    return [row.id for row in rows]


@pytest.mark.parametrize(("params", "indices"), [
    ({}, [4, 3, 2, 1, 0]),
    ({"sector": "sector 1"}, [3, 2, 0]),
    ({"month": "2024-08"}, [3, 1, 0]),
    ({"sector": "sector 1", "month": "2024-08"}, [3, 0]),
    ({"limit": 2, "offset": 1}, [3, 2]),
    ({"sector": "sector 1", "month": "2024-08", "limit": 1, "offset": 1}, [0]),
    ({"limit": 100, "offset": 5}, []),
    ({"sector": "sector 96"}, []),
])
def test_history_selection(
    client: TestClient, records: list[int], params: dict[str, str | int], indices: list[int]
) -> None:
    response = client.get("/history", params=params)
    assert response.status_code == 200
    rows = response.json()
    assert [row["id"] for row in rows] == [records[i] for i in indices]
    for row in rows:
        assert set(row) == {
            "id", "created_at", "sector", "month", "prediction", "model_version", "duration_ms"
        }


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1", "month=2024-13", "sector=x"])
def test_invalid_history_params(client: TestClient, query: str) -> None:
    assert client.get(f"/history?{query}").status_code == 422
