from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import PredictionLog
from app.schemas.forecast import ForecastResponse


def save_prediction(
    db: Session,
    forecast: ForecastResponse,
    duration_ms: float,
) -> None:
    record = PredictionLog(
        sector=forecast.sector,
        month=forecast.month,
        prediction=forecast.prediction,
        model_version=forecast.model_version,
        duration_ms=duration_ms,
    )

    try:
        db.add(record)
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise

def get_history(
    db: Session,
    *,
    sector: str | None,
    month: str | None,
    limit: int,
    offset: int,
) -> list[PredictionLog]:
    stmt = select(PredictionLog)

    if sector is not None:
        stmt = stmt.where(PredictionLog.sector == sector)

    if month is not None:
        stmt = stmt.where(PredictionLog.month == month)

    stmt = (
        stmt.order_by(PredictionLog.id.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(stmt).all())

def delete_history(db: Session) -> int:
    try:
        deleted_ids = db.scalars(
            delete(PredictionLog).returning(PredictionLog.id)
        ).all()

        db.commit()

    except SQLAlchemyError:
        db.rollback()
        raise

    return len(deleted_ids)