import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Один экземпляр обслуживает несколько запросов и читает файлы только при создании.
class Predictor:
    def __init__(self) -> None:
        self.model = joblib.load(ARTIFACTS_DIR / "model.joblib")

        self.preprocessor = joblib.load(
            ARTIFACTS_DIR / "preprocessor.joblib"
        )

        self.features = pd.read_parquet(
            ARTIFACTS_DIR / "features.parquet"
        )

    def _get_features(self, sector: str, month: str) -> pd.DataFrame:
        # Например, пара "sector 1" и "2024-08" выбирает строку с историей продаж для прогноза.
        mask = (
            (self.features["sector"] == sector)
            & (self.features["month"] == month)
        )

        row = self.features.loc[mask]

        if row.empty:
            raise ValueError(
                f"No data available for sector={sector}, month={month}"
            )

        # month нужен только для поиска. Модель использует month_number и горизонт прогноза.
        return row.drop(columns=["month"])

    def _preprocess(self, features: pd.DataFrame) -> pd.DataFrame:
        prep = self.preprocessor

        X = features[prep["numbers"]].copy()

        # У выбранного бустинга scaler равен None. Для моделей с масштабированием
        # используем параметры, рассчитанные на обучающей выборке.
        if prep["scaler"] is not None:
            continuous = prep["continuous"]
            X[continuous] = prep["scaler"].transform(
                X[continuous]
            )

        if prep["encoder"] is not None:
            categories = prep["categories"]

            # Второй столбец кодировщика — sector. При обучении sector 95 не встречался,
            # поэтому его индикаторы равны нулю, как и в прогнозе третьего чекпоинта.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Found unknown categories in columns \[1\] during transform",
                    category=UserWarning,
                )

                encoded = prep["encoder"].transform(
                    features[categories]
                )

            X = pd.concat([X, encoded], axis=1)

        # Восстанавливаем порядок всех 126 столбцов, с которым обучалась модель.
        return X[prep["feature_names"]]

    def predict(self, sector: str, month: str) -> float:
        features = self._get_features(sector, month)
        X = self._preprocess(features)

        prediction = self.model.predict(X)[0]

        # При обучении к сумме сделок применили log1p. Обратная функция expm1
        # возвращает прогноз в исходные денежные единицы.
        if self.preprocessor["log"]:
            prediction = np.expm1(prediction)

        if self.preprocessor["clip"]:
            prediction = max(0.0, prediction)

        return float(prediction)