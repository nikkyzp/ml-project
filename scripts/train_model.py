# Воспроизводим обучение из ноутбука 7 и сохраняем всё, что понадобится Predictor.
from pathlib import Path
from notebooks import forecast_tools as ft
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "prepared"
RESULTS_DIR = ROOT_DIR / "results"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

def main() -> None:
    # Для 2024 года load_period кладёт в valid будущие месяцы с августа 2024 по июль 2025.
    period = ft.load_period(2024)
    spec = ft.load_choices("boosting.json")["Бустинг, выбранный"]

    train = period["train"]
    test = period["valid"]

    # Сохраняем преобразования, которые fit_once обучил на той же выборке, что и модель.
    _, predictions, model, feature_names, preprocessor = ft.fit_once(
        train,
        test,
        spec,
        return_preprocessor=True,
    )

    reference = pd.read_csv(RESULTS_DIR / "forecast.csv")

    forecast = pd.DataFrame({
        "id": test["id"],
        "prediction": predictions,
    })

    # Сверяем прогнозы по id, даже если строки в CSV идут в другом порядке.
    # one_to_one выявляет дубликаты, а outer и индикатор — пропущенные пары.
    comparison = forecast.merge(
        reference,
        on="id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    assert (comparison["_merge"] == "both").all()

    difference = (
        comparison["prediction"]
        - comparison["new_house_transaction_amount"]
    ).abs()

    print("Maximum difference:", difference.max())
    print("Mean difference:", difference.mean())

    assert np.allclose(
        comparison["prediction"],
        comparison["new_house_transaction_amount"],
        rtol=0,
        atol=1e-6,
    )

    print("All predictions match!")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, ARTIFACTS_DIR / "model.joblib")

    print("Model saved successfully!")

    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")

    # Для каждого запроса нужны 23 исходных признака. Кодирование выполняет Predictor.
    feature_columns = (
        preprocessor["numbers"]
        + preprocessor["categories"]
    )

    features = test[feature_columns].copy()

    # Ключ поиска включает год, чтобы отличать одинаковые месяцы разных лет.
    features["month"] = test["forecast_month"].dt.strftime("%Y-%m")

    # Для каждого из 96 секторов нужна ровно одна строка на каждый из 12 месяцев.
    assert len(features) == 1152
    assert features["sector"].nunique() == 96
    assert features["month"].nunique() == 12

    assert not features.duplicated(["sector", "month"]).any()
    assert not features.isna().any().any()

    features.to_parquet(
        ARTIFACTS_DIR / "features.parquet",
        index=False,
    )

    print("Features shape:", features.shape)
    print("Features saved successfully!")


if __name__ == "__main__":
    main()