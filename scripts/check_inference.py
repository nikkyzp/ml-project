# Проверяем сохранённые артефакты на всех прогнозах третьего чекпоинта.
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.inference import Predictor

ROOT_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    predictor = Predictor()

    reference = pd.read_csv(ROOT_DIR / "results" / "forecast.csv")

    predictions = []

    # Вызываем predict для каждой пары отдельно, чтобы проверить и поиск строки,
    # и предобработку, и расчёт прогноза так же, как при одиночном запросе к сервису.
    for row in predictor.features.itertuples(index=False):
        sector, month = row.sector, row.month
        if not isinstance(sector, str) or not isinstance(month, str):
            raise TypeError("В таблице признаков sector и month должны быть строками")
        prediction = predictor.predict(sector, month)

        predictions.append({
            "sector": sector,
            "month": month,
            "prediction": prediction,
        })

    forecast = pd.DataFrame(predictions)

    dates = pd.to_datetime(forecast["month"], format="%Y-%m")

    # В эталонном CSV сектор и месяц объединены в один ключ вида "2024 Aug_sector 1".
    forecast["id"] = (
        dates.dt.strftime("%Y %b") + "_" + forecast["sector"]
    )

    comparison = forecast.merge(
        reference,
        on="id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    # При внешнем объединении метка both означает, что ключ найден в обеих таблицах.
    assert (comparison["_merge"] == "both").all()

    difference = (
        comparison["prediction"]
        - comparison["new_house_transaction_amount"]
    ).abs()

    print("Predictions:", len(comparison))
    print("Maximum difference:", difference.max())
    print("Mean difference:", difference.mean())

    # Допускаем только абсолютную погрешность до 0.000001 независимо от величины суммы.
    assert np.allclose(
        comparison["prediction"],
        comparison["new_house_transaction_amount"],
        rtol=0,
        atol=1e-6,
    )

    print("All inference predictions match!")


if __name__ == "__main__":
    main()