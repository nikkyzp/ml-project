from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import OperationalError, TimeoutError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.db.session import get_db
from app.schemas.forecast import ErrorResponse
from app.schemas.stats import StatsResponse
from app.services.stats import get_stats

router = APIRouter()


@router.get(
    "/stats",
    tags=["Статистика"],
    summary="Статистика успешных прогнозов",
    responses={503: {"model": ErrorResponse, "description": "База данных недоступна"}},
)
async def stats(db: Annotated[Session, Depends(get_db)]) -> StatsResponse:
    """Возвращает количество прогнозов в истории и время их вычисления в мс.

    Процентили рассчитываются с линейной интерполяцией.
    При пустой истории все показатели равны нулю.
    """
    try:
        return await run_in_threadpool(get_stats, db)
    except (OperationalError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail="База данных недоступна") from exc
