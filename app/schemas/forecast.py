from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sector: str = Field(
        pattern=r"^sector [0-9]+$",
        description="Слово sector, пробел и номер от 1 до 96 без ведущих нулей",
        examples=["sector 1"],
    )
    month: str = Field(
        pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$",
        description="Месяц в формате ГГГГ-ММ с 2024-08 по 2025-07 включительно",
        examples=["2024-08"],
    )


class ForecastResponse(BaseModel):
    sector: str
    month: str
    prediction: FiniteFloat = Field(description="Прогноз денежного объёма сделок")
    model_version: str


class ServiceInfo(BaseModel):
    name: str
    version: str
    description: str
    model: str
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: Literal[True] = True
    database: Literal["connected"] = "connected"


class ErrorResponse(BaseModel):
    detail: str
