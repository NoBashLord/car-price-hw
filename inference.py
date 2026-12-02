"""Инференс модели предсказания стоимости автомобиля.

Модуль содержит всю логику, необходимую для получения прогноза из
``car_price_model.pkl``: разбор «сырых» строковых признаков, заполнение
пропусков, feature engineering, OHE, полиномиальные признаки, скейлинг и
обратное преобразование логарифмированного таргета.

Пример использования::

    import pickle
    from inference import predict_price

    with open("car_price_model.pkl", "rb") as f:
        artifacts = pickle.load(f)

    preds = predict_price(raw_dataframe, artifacts)
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# --- Константы, зафиксированные на этапе обучения -------------------------

CLIP_COLS = ["km_driven", "torque", "max_torque_rpm"]

FE_CAT_COLS = [
    "brand",
    "brand_model",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "seats",
]

POLY_BASE_COLS = [
    "car_age",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "power_per_liter",
    "log_km_driven",
    "log_max_power",
]

LUXURY_BRANDS = {
    "BMW",
    "Mercedes-Benz",
    "Audi",
    "Jaguar",
    "Land",
    "Volvo",
    "Lexus",
    "Porsche",
    "Mini",
    "Jeep",
}


# --- Предобработка «сырых» данных -----------------------------------------


def parse_torque(val) -> pd.Series:
    """Разбирает строку ``torque`` на момент (Nm) и обороты (rpm).

    Повторяет логику из ноутбука: поддерживает ``Nm``/``kgm``, разделители
    ``@``, ``at``, ``/``, диапазоны и формат ``3000+/-500``.
    """
    if pd.isna(val):
        return pd.Series([np.nan, np.nan])

    s = str(val).strip()
    parts = re.split(r"\s*(?:@|\bat\b|/)\s*", s, maxsplit=1, flags=re.IGNORECASE)
    left = parts[0]
    right = parts[1] if len(parts) > 1 else ""

    left_clean = re.sub(r"\(.*?\)", "", left).replace(",", "")

    if "kgm" in left_clean.lower():
        is_kgm = True
    elif "nm" in left_clean.lower():
        is_kgm = False
    else:
        is_kgm = "kgm" in right.lower()

    m_torque = re.search(r"\d+(?:\.\d+)?", left_clean)
    torque_val = float(m_torque.group()) if m_torque else np.nan
    if pd.notna(torque_val) and is_kgm:
        torque_val *= 9.80665

    right_clean = re.sub(r"\(.*?\)", "", right).replace(",", "")
    m_pm = re.search(r"(\d+(?:\.\d+)?)\s*\+/-\s*(\d+(?:\.\d+)?)", right_clean)
    if m_pm:
        rpm_val = float(m_pm.group(1)) + float(m_pm.group(2))
    else:
        nums = re.findall(r"\d+(?:\.\d+)?", right_clean)
        rpm_val = max(map(float, nums)) if nums else np.nan

    return pd.Series([torque_val, rpm_val])


def parse_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит ``mileage``, ``engine``, ``max_power`` и ``torque`` к числам."""
    out = df.copy()

    for col in ["mileage", "engine", "max_power"]:
        out[col] = pd.to_numeric(
            out[col].astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
            errors="coerce",
        ).astype(float)

    out[["torque", "max_torque_rpm"]] = out["torque"].apply(parse_torque).astype(float)
    return out


def prepare_raw(df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Парсит и импутирует сырой датафрейм параметрами из ``artifacts``."""
    out = parse_raw_features(df)

    medians = artifacts["train_medians"]
    fill_cols = [c for c in medians.index if c in out.columns]
    out[fill_cols] = out[fill_cols].fillna(medians[fill_cols])

    for col in ["engine", "seats"]:
        if col in out.columns:
            out[col] = out[col].astype(int)

    return out


def engineer_features(
    df: pd.DataFrame,
    clip_bounds: pd.Series,
    freq_models: set,
    luxury_brands: set = LUXURY_BRANDS,
) -> pd.DataFrame:
    """Создаёт новые признаки (Часть 4 ноутбука)."""
    out = df.drop(columns=["selling_price"], errors="ignore").copy()
    raw_name = out["name"].astype(str).str.strip()

    for col in CLIP_COLS:
        out[col] = out[col].clip(upper=clip_bounds[col])
    out["has_zero_mileage_or_power"] = (
        (out["mileage"] == 0) | (out["max_power"] == 0)
    ).astype(int)

    out["car_age"] = 2020 - out["year"]
    out["power_per_liter"] = out["max_power"] / (out["engine"] / 1000.0)
    out["torque_per_liter"] = out["torque"] / (out["engine"] / 1000.0)
    out["km_per_year"] = out["km_driven"] / np.maximum(out["car_age"], 1)

    for col in ["km_driven", "max_power", "torque", "engine"]:
        out[f"log_{col}"] = np.log1p(out[col])

    out["brand"] = raw_name.str.split().str[0]
    brand_model_raw = raw_name.str.split().str[:2].str.join(" ")
    out["brand_model"] = np.where(
        brand_model_raw.isin(freq_models), brand_model_raw, out["brand"] + "_other"
    )

    out["is_luxury"] = out["brand"].isin(luxury_brands).astype(int)
    out["is_4wd"] = (
        raw_name.str.contains(r"\b(?:4x4|4wd|awd|quattro)\b", case=False, regex=True)
    ).astype(int)
    out["is_turbo"] = (
        raw_name.str.contains(r"\b(?:turbo|tsi|tdi|crdi|ddis)\b", case=False, regex=True)
    ).astype(int)

    out["is_many_owners"] = out["owner"].isin(
        ["Third Owner", "Fourth & Above Owner"]
    ).astype(int)
    out["is_fresh_dealer"] = (
        out["owner"].isin(["First Owner", "Second Owner"])
        & (out["seller_type"] != "Individual")
    ).astype(int)

    return out.drop(columns=["name"])


def build_feature_matrix(df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Собирает матрицу признаков ровно в том порядке, что и при обучении."""
    fe = engineer_features(
        prepare_raw(df, artifacts),
        clip_bounds=artifacts["clip_bounds"],
        freq_models=artifacts["freq_models"],
        luxury_brands=artifacts["luxury_brands"],
    )

    poly = artifacts["poly"]
    ohe = artifacts["ohe"]

    poly_base_cols = artifacts["poly_base_cols"]
    cat_cols = artifacts["cat_cols"]
    other_num_cols = artifacts["other_num_cols"]

    x_poly = pd.DataFrame(
        poly.transform(fe[poly_base_cols]),
        columns=poly.get_feature_names_out(poly_base_cols),
        index=fe.index,
    )
    x_cat = pd.DataFrame(
        ohe.transform(fe[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=fe.index,
    )

    x = pd.concat([fe[other_num_cols], x_poly, x_cat], axis=1)
    x = x.reindex(columns=artifacts["feature_columns"], fill_value=0.0)
    return x


def predict_price(df: pd.DataFrame, artifacts: dict) -> np.ndarray:
    """Возвращает прогноз цены в исходных денежных единицах."""
    x = build_feature_matrix(df, artifacts)
    x_scaled = artifacts["scaler"].transform(x)
    # Передаём DataFrame, чтобы Ridge не предупреждал о потере имён признаков
    x_scaled = pd.DataFrame(x_scaled, columns=x.columns, index=x.index)
    pred_log = artifacts["model"].predict(x_scaled)

    if artifacts.get("target_transform") == "log1p":
        return np.expm1(pred_log)
    return np.asarray(pred_log)


class CarPricePredictor:
    """Удобная обёртка над словарём артефактов."""

    def __init__(self, artifacts: dict):
        self.artifacts = artifacts

    @classmethod
    def from_pickle(cls, path: str) -> "CarPricePredictor":
        import pickle

        with open(path, "rb") as f:
            return cls(pickle.load(f))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return predict_price(df, self.artifacts)
