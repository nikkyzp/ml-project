"""Из корня проекта: python3 tests/check_docker.py [--no-cache].

Нужны Python 3.12 и Docker Compose. Проверки выполняются в копии проекта
со случайным именем Compose, отдельным томом и временными учётными данными.
"""

import argparse
import json
import math
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def check(folder: Path, no_cache: bool) -> None:
    project = "check7-" + secrets.token_hex(6)
    print("Compose project", project)
    for name in ("Dockerfile", ".dockerignore", "alembic.ini", "pyproject.toml", "uv.lock"):
        shutil.copy(ROOT / name, folder)
    for name in ("app", "artifacts", "alembic", "scripts"):
        shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns(
            "__pycache__", ".env*", "*.pyc"
        ))
    # Docker назначает свободный порт, рабочий сервис на 8000 остаётся доступным.
    compose = (ROOT / "docker-compose.yml").read_text()
    assert compose.count("127.0.0.1:8000:8000") == 1
    (folder / "docker-compose.yml").write_text(
        compose.replace("127.0.0.1:8000:8000", "127.0.0.1::8000")
    )
    config = {
        "APP_NAME": "Check7",
        "APP_VERSION": "0.1.0",
        "POSTGRES_DB": "check7",
        "POSTGRES_USER": "check7",
        "POSTGRES_PASSWORD": secrets.token_hex(24),
        "JWT_SECRET_KEY": secrets.token_hex(40),
    }
    env = {k: v for k, v in os.environ.items()
           if k not in config and not k.startswith(("COMPOSE_", "JWT_", "POSTGRES_"))}
    prefix = ["docker", "compose", "-p", project, "-f", "docker-compose.yml"]

    def run(*args: str, fail: bool = False, stdin: str = "") -> str:
        result = subprocess.run(
            args, cwd=folder, env=env, input=stdin, text=True,
            capture_output=True, timeout=600, check=False,
        )
        output = result.stdout + result.stderr
        if bool(result.returncode) != fail:
            for value in config.values():
                output = output.replace(value, "***")
            raise RuntimeError(f"{args[:2]}: {output[-1200:]}")
        return output if fail else result.stdout.strip()

    def dc(*args: str, fail: bool = False, stdin: str = "") -> str:
        return run(*prefix, *args, fail=fail, stdin=stdin)

    def ready() -> str:
        for _ in range(90):
            ids = dc("ps", "-q", "app", "db").splitlines()
            if len(ids) == 2 and run(
                "docker", "inspect", "-f", "{{.State.Health.Status}}", *ids
            ).splitlines() == ["healthy", "healthy"]:
                address = dc("port", "app", "8000")
                assert address.startswith("127.0.0.1:")
                return "http://" + address
            time.sleep(1)
        raise RuntimeError(dc("ps", "-a"))

    def api(path: str, status: int = 200, body: dict[str, str] | None = None,
            method: str | None = None, token: str = "") -> Any:
        headers = {}
        data = None
        if body is not None:
            if path == "/auth/token":
                data = urlencode(body).encode()
            else:
                data = json.dumps(body).encode()
                headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = "Bearer " + token
        request = Request(base + path, data=data, headers=headers, method=method)
        try:
            response = urlopen(request, timeout=15)
        except HTTPError as exc:
            response = exc
        with response:
            assert response.status == status, (path, response.status, status)
            return json.load(response) if path != "/docs" else response.read()

    dotenv = folder / ".env"
    dc("config", "-q", fail=True)
    dotenv.write_text("".join(f"{k}={v}\n" for k, v in config.items()
                              if k != "POSTGRES_PASSWORD"))
    assert "POSTGRES_PASSWORD" in dc("config", "-q", fail=True)
    dotenv.write_text("".join(f"{k}={v}\n" for k, v in config.items()))
    dc("config", "-q")
    print("OK: missing .env, missing password, valid config")
    try:
        if no_cache:
            dc("build", "--no-cache", "app")
        dc("up", "--build", "-d")
        base = ready()
        print("OK: clean startup", base)
        image = dc("images", "-q", "app")
        print(run("docker", "image", "inspect", "-f", "{{.Architecture}} {{.Size}} bytes", image))
        history = run("docker", "history", "--no-trunc", image)
        assert all(config[k] not in history for k in ("JWT_SECRET_KEY", "POSTGRES_PASSWORD"))
        assert dc("exec", "-T", "app", "id", "-u") != "0"
        dc("exec", "-T", "app", "sh", "-ec",
           "for f in .env .git tests data notebooks results; do test ! -e /app/$f; done")
        assert "null" in run("docker", "inspect", "-f",
                             '{{json (index .NetworkSettings.Ports "5432/tcp")}}', dc("ps", "-q", "db"))
        dc("exec", "-T", "app", "alembic", "check")
        assert b"swagger-ui" in api("/docs")
        assert api("/health")["database"] == "connected"
        assert api("/history") == [] and api("/stats")["total_requests"] == 0
        print("OK: image, privileges, ports, migrations, docs, empty history")

        for key, value, marker in [
            ("JWT_SECRET_KEY", "short", "jwt_secret_key"),
            ("POSTGRES_PASSWORD", "wrong", "password authentication failed"),
        ]:
            error = dc("run", "--rm", "--no-deps", "-T", "-e", f"{key}={value}",
                       "app", "alembic", "current", fail=True)
            assert marker in error.lower(), key
        error = dc("run", "--rm", "--no-deps", "-T", "--user", "0", "app",
                   "sh", "-ec", "mv artifacts/model.joblib /tmp/; python -c "
                   "'from app.ml.inference import Predictor; Predictor()'", fail=True)
        assert "FileNotFoundError" in error and "model.joblib" in error
        print("OK: invalid JWT key, wrong DB password, missing model")

        password = secrets.token_urlsafe(24)
        dc("exec", "-T", "app", "python", "-m", "scripts.create_user", "tester",
           "--role", "admin", stdin=(password + "\n") * 2)
        credentials = {"username": "tester", "password": password}
        token = api("/auth/token", body=credentials)["access_token"]
        query = {"sector": "sector 1", "month": "2024-08"}
        for _ in range(3):
            assert math.isclose(api("/forward", body=query)["prediction"],
                                6770.810451969158, rel_tol=0, abs_tol=1e-6)
        api("/forward", 404, dict(query, month="2024-05"))
        api("/forward", 422, {})
        rows, stats = api("/history"), api("/stats")
        assert len(rows) == stats["total_requests"] == 3
        print("OK: admin, JWT, real predictions, history and stats")

        app_id = dc("ps", "-q", "app")
        dc("stop", "db")
        for path in ("/health", "/history", "/stats", "/forward"):
            api(path, 503, query if path == "/forward" else None)
        assert api("/info")["model_version"] == "gb-v1"
        dc("start", "db")
        base = ready()
        assert api("/health")["database"] == "connected"
        assert dc("ps", "-q", "app") == app_id and api("/history") == rows
        print("OK: DB outage, 503, recovery without app restart")

        dc("restart", "app")
        base = ready()
        assert api("/health")["model_loaded"] and api("/history") == rows
        dc("down")
        # Задержка превышает два интервала healthcheck. Приложение должно
        # дождаться PostgreSQL до запуска Alembic даже при повторном старте.
        delay = folder / "delay.yml"
        delay.write_text(
            "services:\n"
            "  db:\n"
            "    entrypoint: [sh, -c, 'sleep 8 && exec docker-entrypoint.sh postgres']\n"
        )
        prefix.extend(["-f", delay.name])
        dc("up", "--build", "-d")
        base = ready()
        assert run("docker", "inspect", "-f", "{{.RestartCount}}", dc("ps", "-q", "app")) == "0"
        assert dc("ps", "-q", "app") != app_id
        assert api("/history") == rows and api("/stats") == stats
        assert api("/auth/token", body=credentials)["access_token"]
        api("/history", 401, method="DELETE")
        assert api("/history", method="DELETE", token=token)["deleted_count"] == 3
        assert api("/history") == [] and api("/stats")["total_requests"] == 0
        print("OK: restart, slow DB startup, volume, users, JWT, history reset")
    finally:
        dc("down", "--volumes", "--rmi", "local", "--remove-orphans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true")
    options = parser.parse_args()
    if not __debug__:
        parser.error("Запустите без -O, чтобы работали проверки assert")
    with tempfile.TemporaryDirectory(prefix="check7-") as directory:
        check(Path(directory), options.no_cache)
