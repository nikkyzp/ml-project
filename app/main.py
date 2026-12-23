from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from app.api.auth import router as auth_router

from fastapi import FastAPI

from app.api.forecast import router
from app.api.history import router as history_router
from app.core.config import settings
from app.ml.inference import Predictor

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Загружаем модель и артефакты при запуске приложения
    app.state.predictor = Predictor()

    yield

    # Освобождаем ссылку на модель при остановке приложения
    del app.state.predictor

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Сервис прогнозирования денежного объёма сделок "
        "на первичном рынке недвижимости Китая "
        "по территориальным секторам и месяцам."
    ),
    debug=settings.debug,
    lifespan=lifespan,
)

app.include_router(router)
app.include_router(history_router)
app.include_router(auth_router)