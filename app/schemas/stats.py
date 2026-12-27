from pydantic import BaseModel, Field, FiniteFloat


class StatsResponse(BaseModel):
    total_requests: int = Field(ge=0)
    mean_ms: FiniteFloat = Field(ge=0)
    min_ms: FiniteFloat = Field(ge=0)
    max_ms: FiniteFloat = Field(ge=0)
    p50_ms: FiniteFloat = Field(ge=0)
    p90_ms: FiniteFloat = Field(ge=0)
    p95_ms: FiniteFloat = Field(ge=0)
    p99_ms: FiniteFloat = Field(ge=0)
