from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request

from app.ml.inference import Predictor
from app.schemas.forecast import (
    ErrorResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    ServiceInfo,
)
from app.services.forecast import MODEL_VERSION, ForecastNotFound, make_forecast

router = APIRouter()
UNAVAILABLE = {"model": ErrorResponse, "description": "Модель не загружена"}


def get_predictor(request: Request) -> Predictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return cast(Predictor, predictor)


@router.get("/info", tags=["Сервис"], summary="Информация о сервисе и модели")
def info(request: Request) -> ServiceInfo:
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
    responses={503: UNAVAILABLE},
)
def health() -> HealthResponse:
    """Проверяет наличие загруженного Predictor без запуска прогноза."""
    return HealthResponse()


@router.post(
    "/forward",
    tags=["Прогноз"],
    summary="Прогноз объёма сделок с новым жильём",
    responses={
        404: {"model": ErrorResponse, "description": "Нет данных для пары сектор и месяц"},
        503: UNAVAILABLE,
    },
)
def forward(
    data: ForecastRequest,
    predictor: Annotated[Predictor, Depends(get_predictor)],
) -> ForecastResponse:
    """Принимает сектор и месяц. Прогноз доступен для пар из features.parquet.

    При неверном формате полей сервис возвращает 422.
    """
    try:
        return make_forecast(data, predictor)
    except ForecastNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Нет данных для {data.sector} за {data.month}",
        ) from exc
