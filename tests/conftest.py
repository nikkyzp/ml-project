"""Общие настройки для интеграционных тестов API."""

import os
import secrets
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config: pytest.Config) -> None:
    # Settings создаётся при импорте приложения во время сбора тестов.
    # До подмены get_db соединение с рабочей БД должно быть невозможно.
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    for name, value in {
        "APP_NAME": "Forecast API tests",
        "APP_VERSION": "0.1.0",
        "DEBUG": "false",
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "1",
        "POSTGRES_USER": "api_test",
        "POSTGRES_DB": "api_test",
        "POSTGRES_PASSWORD": secrets.token_hex(32),
        "JWT_SECRET_KEY": secrets.token_hex(40),
        "JWT_ALGORITHM": "HS256",
        "ACCESS_TOKEN_EXPIRE_MINUTES": "30",
    }.items():
        patch.setenv(name, value)


@pytest.fixture(scope="session")
def postgres() -> Iterator[Engine]:
    """Отдельный контейнер на случайном порту. Рабочая БД не используется."""
    password = secrets.token_hex(32)
    env = dict(os.environ, POSTGRES_PASSWORD=password, POSTGRES_USER="api_test",
               POSTGRES_DB="api_test", POSTGRES_HOST="127.0.0.1")
    container = subprocess.check_output(
        [
            "docker", "run", "--rm", "-d", "-p", "127.0.0.1::5432",
            "-e", "POSTGRES_PASSWORD", "-e", "POSTGRES_USER", "-e", "POSTGRES_DB",
            "postgres:16-alpine",
        ],
        env=env, text=True,
    ).strip()
    try:
        address = subprocess.check_output(
            ["docker", "port", container, "5432/tcp"], text=True
        ).strip()
        env["POSTGRES_PORT"] = address.rsplit(":", 1)[1]
        for _ in range(60):
            if subprocess.run(
                ["docker", "exec", container, "pg_isready", "-q",
                 "-h", "127.0.0.1", "-U", "api_test"],
                check=False,
            ).returncode == 0:
                break
            time.sleep(0.5)
        else:
            pytest.fail("Тестовая PostgreSQL не запустилась")
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=ROOT, env=env, check=True,
        )
        engine = create_engine(URL.create(
            "postgresql+psycopg", username="api_test", password=password,
            host="127.0.0.1", port=int(env["POSTGRES_PORT"]), database="api_test",
        ))
        try:
            yield engine
        finally:
            engine.dispose()
    finally:
        subprocess.run(["docker", "stop", container], check=True)


@pytest.fixture(scope="session")
def client(postgres: Engine) -> Iterator[TestClient]:
    from app.main import app

    with TestClient(app) as http:
        yield http


@pytest.fixture(autouse=True)
def db(postgres: Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[Session]:
    from app.db.session import get_db
    from app.main import app

    # Внешняя транзакция изолирует даже обработчики, вызывающие commit().
    with postgres.connect() as connection, connection.begin() as transaction:
        with Session(bind=connection, join_transaction_mode="create_savepoint") as session:
            monkeypatch.setitem(app.dependency_overrides, get_db, lambda: session)
            yield session
        transaction.rollback()
