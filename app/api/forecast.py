from time import perf_counter
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import text
from sqlalchemy.exc import OperationalError, TimeoutError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.db.session import get_db
from app.ml.inference import Predictor
from app.schemas.forecast import (
    ErrorResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    ServiceInfo,
)
from app.services.forecast import MODEL_VERSION, ForecastNotFound, make_forecast
from app.services.history import save_prediction

router = APIRouter()


def get_predictor(request: Request) -> Predictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return cast(Predictor, predictor)


@router.get("/info", tags=["Сервис"], summary="Информация о сервисе и модели")
async def info(request: Request) -> ServiceInfo:
    """Возвращает назначение сервиса, версию API и используемую модель."""
    app = request.app
    return ServiceInfo(
        name=app.title,
        version=app.version,
        description=app.description,
        model="Gradient Boosting",
        model_version=MODEL_VERSION,
    )


@router.get(
    "/health",
    tags=["Сервис"],
    summary="Готовность к прогнозированию",
    dependencies=[Depends(get_predictor)],
    responses={
        503: {
            "model": ErrorResponse,
            "description": "Модель или база данных недоступна",
        },
    },
)
async def health(
    db: Annotated[Session, Depends(get_db)],
) -> HealthResponse:
    """Проверяет доступность модели и базы данных."""

    try:
        await run_in_threadpool(db.execute, text("SELECT 1"))
    except (OperationalError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail="База данных недоступна",
        ) from exc

    return HealthResponse()


@router.post(
    "/forward",
    tags=["Прогноз"],
    summary="Прогноз объема сделок с новым жильем",
    responses={
        404: {"model": ErrorResponse, "description": "Нет данных для пары сектор и месяц"},
        503: {"model": ErrorResponse, "description": "Модель или база данных недоступна"},
    },
)
async def forward(
    data: ForecastRequest,
    predictor: Annotated[Predictor, Depends(get_predictor)],
    db: Annotated[Session, Depends(get_db)],
) -> ForecastResponse:
    """Возвращает прогноз и сохраняет его в истории.

    - **Сектор** — от `sector 1` до `sector 96`.
    - **Месяц** — от `2024-08` до `2025-07` включительно.

    Если сектор или месяц выходит за эти пределы, сервис возвращает HTTP 404.
    """

    try:
        return await run_in_threadpool(_predict_and_save, data, predictor, db)
    except ForecastNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Нет данных для {data.sector} за {data.month}",
        ) from exc
    except (OperationalError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail="База данных недоступна",
        ) from exc


def _predict_and_save(data: ForecastRequest, predictor: Predictor, db: Session) -> ForecastResponse:
    # Измеряем вычисление прогноза без ожидания потока и записи в БД.
    start = perf_counter()
    forecast = make_forecast(data, predictor)
    duration_ms = (perf_counter() - start) * 1000
    save_prediction(db, forecast, duration_ms)
    return forecast
