from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import OperationalError, TimeoutError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.dependencies import require_role
from app.db.models import User
from app.db.session import get_db
from app.schemas.history import DeleteHistoryResponse, HistoryRecord
from app.services.history import delete_history, get_history

router = APIRouter()


@router.get(
    "/history",
    tags=["История"],
    summary="История прогнозов",
)
async def history(
    db: Annotated[Session, Depends(get_db)],
    sector: Annotated[str | None, Query(pattern=r"^sector [0-9]+$")] = None,
    month: Annotated[str | None, Query(pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[HistoryRecord]:
    """Возвращает историю прогнозов с фильтрацией и пагинацией."""

    try:
        records = await run_in_threadpool(
            get_history,
            db,
            sector=sector,
            month=month,
            limit=limit,
            offset=offset,
        )
    except (OperationalError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail="База данных недоступна",
        ) from exc

    return [HistoryRecord.model_validate(record) for record in records]


@router.delete(
    "/history",
    tags=["История"],
    summary="Удаление истории прогнозов",
    responses={
        401: {"description": "Необходима авторизация"},
        403: {"description": "Недостаточно прав доступа"},
        503: {"description": "База данных недоступна"},
    },
)
async def clear_history(
    db: Annotated[Session, Depends(get_db)],
    admin: Annotated[User, Depends(require_role("admin"))],
) -> DeleteHistoryResponse:
    try:
        count = await run_in_threadpool(delete_history, db)
    except (OperationalError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail="База данных недоступна",
        ) from exc

    return DeleteHistoryResponse(deleted_count=count)
