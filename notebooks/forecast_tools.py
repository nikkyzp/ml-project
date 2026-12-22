"""Общие расчёты для четырёх ноутбуков чекпоинта 3."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsRegressor

TARGET = "amount_new_house_transactions"
YEARS = [2021, 2022]
ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS = ROOT_DIR / "results"


def load_period(year, baseline=False):
    """Читаем готовые таблицы из preprocessing.ipynb."""
    folder = ROOT_DIR / "data" / "prepared"
    kind = "test" if year == 2024 else "eval"
    period = {
        "train": pd.read_parquet(folder / f"train_{year}.parquet"),
        "valid": pd.read_parquet(folder / f"{kind}_{year}.parquet"),
    }
    if baseline:
        history = pd.read_parquet(folder / "baseline/history.parquet")
        cutoff = pd.Timestamp(year, 7, 1)
        period["past"] = history[history.month_dt <= cutoff].reset_index(drop=True)
        period["raw"] = pd.read_parquet(folder / f"baseline/raw_{year}.parquet")
        assert period["raw"]["id"].equals(period["valid"]["id"])
    return period


def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
    }


def baselines(period):
    """Одинаковое резервное правило для всех методов."""
    past, raw = period["past"], period["raw"]
    by_sector = past.groupby("sector")[TARGET]
    fallback = raw.sector.map(by_sector.median()).fillna(past[TARGET].median())
    predictions = pd.DataFrame(index=raw.index)
    predictions["Общее среднее"] = past[TARGET].mean()
    predictions["Среднее сектора"] = raw.sector.map(by_sector.mean()).fillna(fallback)
    predictions["Медиана сектора"] = fallback
    predictions["Последний месяц"] = raw.sales_at_start.fillna(fallback)
    predictions["Год назад"] = raw.sales_last_year.fillna(fallback)
    for size in [3, 6, 12]:
        predictions[f"Среднее {size} мес."] = raw[f"sales_mean{size}"].fillna(fallback)
        predictions[f"Медиана {size} мес."] = raw[f"sales_median{size}"].fillna(fallback)
    predictions["Год и медиана"] = (predictions["Год назад"] + predictions["Медиана 6 мес."]) / 2
    predictions["Год, среднее и медиана"] = (
        predictions["Год назад"] + predictions["Среднее 3 мес."] + predictions["Медиана 6 мес."]
    ) / 3
    return predictions


def groups_for(train):
    """Группы исходных столбцов. Названия вычисляем заново для каждой даты."""
    groups = {
        "base": ["horizon", "sales_at_start", "sales_mean3", "sales_last_year"],
        "lags": [f"sales_lag{i}" for i in [1, 2, 3, 6, 12]],
        "rolling": [
            "sales_mean6",
            "sales_mean12",
            "sales_median3",
            "sales_median6",
            "sales_median12",
            "sales_std6",
        ],
        "trend": ["change_1", "change_12", "growth_1", "growth_12", "trend_3_12", "time_index"],
        "month": ["month_number"],
        "sector": ["sector"],
        "land": [
            "num_land_transactions",
            "construction_area",
            "planned_building_area",
            "transaction_amount",
        ],
    }
    for key in [
        "primary",
        "secondary",
        "near_primary",
        "near_secondary",
        "near_land",
        "pc",
        "mobile",
        "city",
        "missing",
    ]:
        groups[key] = []
    for name in train.columns:
        if name.endswith("_missing"):
            groups["missing"].append(name)
        elif name.startswith("city_"):
            groups["city"].append(name)
        elif name.startswith("search_pc_"):
            groups["pc"].append(name)
        elif name.startswith("search_mobile_"):
            groups["mobile"].append(name)
        elif name.endswith("_nearby_sectors"):
            if "pre_owned" in name:
                groups["near_secondary"].append(name)
            elif "new_house" in name:
                groups["near_primary"].append(name)
            else:
                groups["near_land"].append(name)
        elif "pre_owned" in name:
            groups["secondary"].append(name)
        elif "new_house" in name:
            groups["primary"].append(name)
    return groups


def matrices(train, valid, groups, scale=False, return_preprocessor=False):
    """Отбираем столбцы и обучаем преобразования только на текущем train."""
    available = groups_for(train)
    names = []
    for group in groups:
        for col in available[group]:
            if col in train:
                names.append(col)
    categories = [col for col in names if col in ["month_number", "sector"]]
    numbers = [col for col in names if col not in categories]
    X_train = train[numbers].copy()
    X_valid = valid[numbers].copy()
    scaler = None
    encoder = None
    continuous = []
    if scale:
        continuous = [col for col in numbers if not col.endswith("_missing")]
        scaler = StandardScaler()
        X_train[continuous] = scaler.fit_transform(X_train[continuous])
        X_valid[continuous] = scaler.transform(X_valid[continuous])
    if categories:
        encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        encoder.set_output(transform="pandas")
        encoded_train = encoder.fit_transform(train[categories])

        # Для нового сектора индикаторы равны нулю. Не повторяем это предупреждение в каждом опыте.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Found unknown categories in columns.*")
            encoded_valid = encoder.transform(valid[categories])

        X_train = pd.concat([X_train, encoded_train], axis=1)
        X_valid = pd.concat([X_valid, encoded_valid], axis=1)

    if return_preprocessor:
        preprocessor = {
            "numbers": numbers,
            "categories": categories,
            "continuous": continuous,
            "scaler": scaler,
            "encoder": encoder,
        }

        return X_train, X_valid, preprocessor
    
    return X_train, X_valid


def make_model(spec):
    params = spec.get("params", {})
    kind = spec["kind"]

    if kind == "knn":
        return KNeighborsRegressor(**params)
    if kind == "boost":
        return GradientBoostingRegressor(random_state=42, **params)
    if kind == "ridge":
        return Ridge(**params)
    if kind == "lasso":
        return Lasso(max_iter=20000, **params)
    if kind == "elastic":
        return ElasticNet(max_iter=20000, **params)
    if kind == "linear":
        return LinearRegression()

    raise ValueError(kind)


def fit_once(train, valid, spec, return_preprocessor=False):
    """Обучаем одну модель и возвращаем прогнозы в исходных денежных единицах."""
    X_train, X_valid, preprocessor = matrices(
        train,
        valid,
        spec["groups"],
        scale=spec.get("scale", spec["kind"] != "boost"),
        return_preprocessor=True,
    )
    y_train = train["answer"]
    if spec.get("log"):
        y_train = np.log1p(y_train)

    model = make_model(spec)
    model.fit(X_train, y_train)

    # В опыте с отбором признаков выбираем столбцы по обучающим данным.
    if spec.get("top"):
        importance = pd.Series(model.feature_importances_, index=X_train.columns)
        names = importance.nlargest(spec["top"]).index
        X_train = X_train[names]
        X_valid = X_valid[names]
        model = make_model(spec)
        model.fit(X_train, y_train)

    pred_train = model.predict(X_train)
    pred_valid = model.predict(X_valid)
    if spec.get("log"):
        pred_train = np.expm1(pred_train)
        pred_valid = np.expm1(pred_valid)
    if spec.get("clip", True):
        pred_train = pred_train.clip(min=0)
        pred_valid = pred_valid.clip(min=0)

    if return_preprocessor:
        preprocessor["feature_names"] = X_train.columns.tolist()
        preprocessor["log"] = spec.get("log", False)
        preprocessor["clip"] = spec.get("clip", True)

        return pred_train, pred_valid, model, X_train.columns, preprocessor

    return pred_train, pred_valid, model, X_train.columns


def predict_period(period, spec):
    train = period["train"]
    valid = period["valid"]
    if spec["kind"] == "baseline":
        prediction = baselines(period)[spec["method"]]
        return None, prediction.to_numpy()
    if not spec.get("separate"):
        pred_train, pred_valid, _, _ = fit_once(train, valid, spec)
        return pred_train, pred_valid

    # Для каждого срока заполняем его строки, сохраняя исходный порядок.
    pred_train = pd.Series(index=train.index, dtype=float)
    pred_valid = pd.Series(index=valid.index, dtype=float)
    for horizon in range(1, 13):
        train_part = train[train.horizon == horizon]
        valid_part = valid[valid.horizon == horizon]
        part_train, part_valid, _, _ = fit_once(train_part, valid_part, spec)
        pred_train.loc[train_part.index] = part_train
        pred_valid.loc[valid_part.index] = part_valid
    return pred_train, pred_valid


def both_scores(period, pred_train, pred_valid):
    scores = metrics(period["valid"]["answer"], pred_valid)
    if pred_train is not None:
        train_scores = metrics(period["train"]["answer"], pred_train)
        for name, value in train_scores.items():
            scores["train_" + name] = value
    return scores


def summary(rows):
    """Даём каждому году одинаковый вес и отдельно показываем его MAE."""
    table = pd.DataFrame(rows)
    columns = ["MAE", "RMSE", "R2", "train_MAE", "train_RMSE", "train_R2"]
    average = table.groupby("Вариант")[columns].mean()
    by_year = table.pivot(index="Вариант", columns="Старт", values="MAE")
    return average.join(by_year).sort_values("MAE")


def compare(periods, options):
    """Проверяем каждый вариант на одних и тех же периодах."""
    rows = []
    for name, spec in options.items():
        for year, period in periods.items():
            pred_train, pred_valid = predict_period(period, spec)
            scores = both_scores(period, pred_train, pred_valid)
            scores["Вариант"] = name
            scores["Старт"] = year
            rows.append(scores)
    return summary(rows)


def save_choices(filename, choices):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / filename
    path.write_text(json.dumps(choices, ensure_ascii=False, indent=2), encoding="utf-8")


def load_choices(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))
