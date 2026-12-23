"""Проверка шага 3 при запущенном Uvicorn. Запуск из корня проекта."""

import json
from math import isclose, isfinite
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.ml.inference import Predictor

BASE_URL = "http://127.0.0.1:8000"


def check(path: str, expected: int, body: dict[str, str] | None = None) -> dict[str, object]:
    payload = json.dumps(body).encode() if body is not None else None
    request = Request(BASE_URL + path, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            status, raw = response.status, response.read()
    except HTTPError as exc:
        status, raw = exc.code, exc.read()
    if status != expected:
        raise SystemExit(f"{path}: HTTP {status}, ожидался {expected}. {raw.decode()[:250]}")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise SystemExit(f"{path}: ожидался JSON-объект")
    print(request.get_method(), path, status)
    return result


def main() -> None:
    info = check("/info", 200)
    if not info.get("description") or info.get("model_version") != "gb-v1":
        raise SystemExit("Проверьте описание сервиса и версию модели")
    if check("/health", 200) != {
        "status": "ok",
        "model_loaded": True,
        "database": "connected",
    }:
        raise SystemExit("Модель или база данных не готовы")
    query = {"sector": "sector 1", "month": "2024-08"}
    result = check("/forward", 200, query)
    expected = Predictor().predict(query["sector"], query["month"])
    value = result.get("prediction")
    if (
        set(result) != {"sector", "month", "prediction", "model_version"}
        or result["sector"] != query["sector"]
        or result["month"] != query["month"]
        or result["model_version"] != info["model_version"]
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or not isclose(value, float(expected), abs_tol=1e-6, rel_tol=0)
    ):
        raise SystemExit(f"Проверьте прогноз API {result}, ожидалось {expected}")
    print("Прогноз совпал с прямым вызовом Predictor:", value)
    check("/forward", 422, {**query, "month": "2024-13"})
    check("/forward", 422, {"sector": "sector 1"})
    check("/forward", 404, {**query, "month": "2099-01"})
    print("Проверка шага 3 пройдена")


if __name__ == "__main__":
    main()
