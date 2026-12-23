from app.ml.inference import Predictor
from app.schemas.forecast import ForecastRequest, ForecastResponse

MODEL_VERSION = "gb-v1"


class ForecastNotFound(Exception):
    """Нет строки признаков для указанного сектора и месяца."""


def make_forecast(data: ForecastRequest, predictor: Predictor) -> ForecastResponse:
    try:
        value = predictor.predict(data.sector, data.month)
    except ValueError as exc:
        # Predictor._get_features сообщает об отсутствии строки через ValueError.
        # Ошибки предобработки и модели должны оставаться серверными ошибками.
        if not str(exc).startswith("No data available for sector="):
            raise
        raise ForecastNotFound from exc

    return ForecastResponse(
        sector=data.sector,
        month=data.month,
        prediction=float(value),
        model_version=MODEL_VERSION,
    )
