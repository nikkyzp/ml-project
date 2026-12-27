from datetime import datetime

from pydantic import BaseModel, ConfigDict, FiniteFloat

from app.schemas.forecast import ForecastResponse


class HistoryRecord(ForecastResponse):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    duration_ms: FiniteFloat


class DeleteHistoryResponse(BaseModel):
    deleted_count: int