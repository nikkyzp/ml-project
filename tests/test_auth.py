import secrets
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import hash_password
from app.db.models import PredictionLog, User


@pytest.fixture(scope="session")
def password() -> str:
    return secrets.token_urlsafe(24)


@pytest.fixture(scope="session")
def password_hash(password: str) -> str:
    return hash_password(password)


@pytest.fixture(autouse=True)
def accounts(db: Session, password_hash: str) -> None:
    db.add_all([
        User(username="alice", role="admin", password_hash=password_hash),
        User(username="bob", role="user", password_hash=password_hash),
        PredictionLog(sector="sector 1", month="2024-08", prediction=42.0,
                      duration_ms=1.2, model_version="gb-v1"),
    ])
    db.commit()


def login(client: TestClient, username: str, password: str) -> str:
    response = client.post("/auth/token", data={"username": username, "password": password})
    assert response.status_code == 200
    data = response.json()
    assert data["token_type"] == "bearer"
    return data["access_token"]


def test_token_and_delete(client: TestClient, db: Session, password: str) -> None:
    token = login(client, "alice", password)
    claims = jwt.decode(token, settings.jwt_secret_key.get_secret_value(), algorithms=["HS256"])
    assert claims["sub"] == "alice"
    assert claims["role"] == "admin"
    assert claims["exp"] - claims["iat"] == settings.access_token_expire_minutes * 60
    headers = {"Authorization": f"Bearer {token}"}
    response = client.delete("/history", headers=headers)
    assert response.status_code == 200
    assert response.json() == {"deleted_count": 1}
    assert db.scalar(select(PredictionLog.id)) is None
    assert client.delete("/history", headers=headers).json() == {"deleted_count": 0}


@pytest.mark.parametrize("username", ["alice", "unknown"])
def test_login_denied(client: TestClient, username: str) -> None:
    response = client.post("/auth/token", data={"username": username, "password": "wrong"})
    assert response.status_code == 401
    assert "access_token" not in response.json()


@pytest.mark.parametrize(("case", "status"), [
    ("missing", 401), ("malformed", 401), ("expired", 401), ("user", 403),
    ("deleted_user", 401), ("role_changed", 401),
])
def test_delete_denied(
    client: TestClient, db: Session, password: str, case: str, status: int
) -> None:
    headers = {}
    if case == "malformed":
        headers["Authorization"] = "Bearer invalid"
    elif case == "expired":
        now = datetime.now(UTC)
        token = jwt.encode(
            {"sub": "alice", "role": "admin", "iat": now - timedelta(minutes=5),
             "exp": now - timedelta(minutes=1)},
            settings.jwt_secret_key.get_secret_value(), algorithm="HS256",
        )
        headers["Authorization"] = f"Bearer {token}"
    elif case != "missing":
        token = login(client, "bob" if case == "user" else "alice", password)
        headers["Authorization"] = f"Bearer {token}"
        if case in {"deleted_user", "role_changed"}:
            admin = db.scalars(select(User).where(User.username == "alice")).one()
            if case == "deleted_user":
                db.delete(admin)
            else:
                admin.role = "user"
            db.commit()
    response = client.delete("/history", headers=headers)
    assert response.status_code == status
    assert db.scalar(select(PredictionLog.id)) is not None
