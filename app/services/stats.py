from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import PredictionLog
from app.schemas.stats import StatsResponse


def get_stats(db: Session) -> StatsResponse:
    duration = PredictionLog.duration_ms
    stmt = select(
        func.count().label("total_requests"),
        func.coalesce(func.avg(duration), 0.0).label("mean_ms"),
        func.coalesce(func.min(duration), 0.0).label("min_ms"),
        func.coalesce(func.max(duration), 0.0).label("max_ms"),
        *(
            func.coalesce(
                func.percentile_cont(p / 100).within_group(duration), 0.0
            ).label(f"p{p}_ms")
            for p in (50, 90, 95, 99)
        ),
    )
    return StatsResponse.model_validate(db.execute(stmt).mappings().one())
