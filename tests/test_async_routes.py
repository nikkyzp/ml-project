from inspect import iscoroutinefunction
from threading import get_ident

from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from app.api import auth, forecast, history, stats
from app.ml.inference import Predictor


def test_async_handlers() -> None:
    handlers = (
        forecast.info,
        forecast.health,
        forecast.forward,
        history.history,
        history.clear_history,
        auth.login,
        stats.stats,
    )
    for handler in handlers:
        assert iscoroutinefunction(handler), handler.__name__


def test_inference_outside_event_loop(client: TestClient, monkeypatch: MonkeyPatch) -> None:
    assert client.portal is not None
    loop_thread = client.portal.call(get_ident)
    workers: list[int] = []

    def predict(self: Predictor, sector: str, month: str) -> float:
        workers.append(get_ident())
        return 42.0

    monkeypatch.setattr(Predictor, "predict", predict)
    response = client.post("/forward", json={"sector": "sector 1", "month": "2024-08"})
    assert response.status_code == 200
    assert len(workers) == 1 and workers[0] != loop_thread
