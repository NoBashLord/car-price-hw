"""Streamlit-приложение для предсказания стоимости автомобиля.

Запуск:
    streamlit run app.py

Приложение показывает EDA-графики, умеет принимать CSV или ручной ввод
признаков, делает прогноз через ``car_price_model.pkl`` и визуализирует
коэффициенты Ridge-модели.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from inference import CarPricePredictor, parse_raw_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
DATA_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)

REQUIRED_COLUMNS = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]

st.set_page_config(
    page_title="Car Price Predictor · AI HW1",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid", palette="deep")


# --- Загрузка модели и данных ---------------------------------------------


@st.cache_resource(show_spinner="Загружаем модель...")
def load_artifacts() -> dict:
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner="Скачиваем обучающие данные...")
def load_raw_train_data() -> pd.DataFrame:
    return pd.read_csv(DATA_URL)


@st.cache_data(show_spinner=False)
def load_eda_data() -> pd.DataFrame:
    return parse_raw_features(load_raw_train_data())


def show_fig(fig: plt.Figure) -> None:
    st.pyplot(fig)
    plt.close(fig)


try:
    artifacts = load_artifacts()
except Exception as exc:  # pragma: no cover - защита от несовместимого pickle
    st.error(f"Не удалось загрузить модель из `car_price_model.pkl`: {exc}")
    st.stop()

predictor = CarPricePredictor(artifacts)
metrics = artifacts.get("metrics", {})


# --- Sidebar ---------------------------------------------------------------

st.sidebar.title("🚗 Car Price Predictor")
st.sidebar.caption("AI HW1 (pro) · Ridge + Feature Engineering")

page = st.sidebar.radio(
    "Раздел",
    ["EDA", "Предсказание", "Веса модели", "О модели"],
)

st.sidebar.divider()
if metrics:
    st.sidebar.metric("Test R²", f"{metrics['test_r2']:.3f}")
    st.sidebar.metric("Test RMSE", f"{metrics['test_rmse']:,.0f} ₽")
    st.sidebar.metric(
        "Попадание в ±10%",
        f"{metrics['test_business_metrics_10pct'] * 100:.1f}%",
    )

st.sidebar.divider()
st.sidebar.caption(
    "Репозиторий: [GitHub](https://github.com/NoBashLord/car-price-hw)"
)


# --- EDA -------------------------------------------------------------------


def page_eda() -> None:
    st.title("📊 EDA: что влияет на цену")
    st.write(
        "Основные зависимости, которые определили выбор признаков и модели. "
        "Данные — обучающая выборка из ноутбука."
    )

    try:
        df = load_eda_data()
    except Exception as exc:
        st.error(f"Не удалось скачать данные: {exc}")
        uploaded = st.file_uploader("Загрузите `cars_train.csv`", type=["csv"])
        if uploaded is None:
            st.stop()
        df = parse_raw_features(pd.read_csv(uploaded))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Строк", f"{len(df):,}")
    c2.metric("Столбцов", f"{df.shape[1]}")
    c3.metric("Медианная цена", f"{df['selling_price'].median():,.0f} ₽")
    c4.metric("Медианный пробег", f"{df['km_driven'].median():,.0f} км")

    st.subheader("Распределение целевой переменной")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df["selling_price"], bins=60, ax=ax, color="#4c72b0")
        ax.set_title("selling_price")
        ax.set_xlabel("Цена, ₽")
        show_fig(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(np.log1p(df["selling_price"]), bins=60, ax=ax, color="#55a868")
        ax.set_title("log1p(selling_price)")
        ax.set_xlabel("log(1 + цена)")
        show_fig(fig)
    st.caption(
        "Цена сильно скошена вправо. После `log1p` распределение близко к "
        "нормальному — поэтому финальная модель обучалась на лог-таргете."
    )

    st.subheader("Цена и год выпуска")
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.scatterplot(
        data=df,
        x="year",
        y="selling_price",
        alpha=0.25,
        ax=ax,
        edgecolor=None,
    )
    ax.set_yscale("log")
    ax.set_title("Цена vs год выпуска (логарифмическая шкала)")
    show_fig(fig)
    st.caption(
        "Связь нелинейная: у свежих автомобилей цена растёт быстрее, чем "
        "линейно. Это одна из причин добавить `car_age` и его квадрат."
    )

    st.subheader("Цена и пробег")
    limit = df["km_driven"].quantile(0.99)
    plot_df = df[df["km_driven"] <= limit]
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.scatterplot(
        data=plot_df,
        x="km_driven",
        y="selling_price",
        alpha=0.25,
        ax=ax,
        edgecolor=None,
    )
    ax.set_yscale("log")
    ax.set_title(f"Цена vs пробег (до 99-го перцентиля = {limit:,.0f} км)")
    show_fig(fig)
    st.caption(
        "Большой пробег в среднем снижает цену, но разброс внутри одного "
        "диапазона пробега очень велик."
    )

    st.subheader("Цена по категориям")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x="transmission", y="selling_price", ax=ax)
        ax.set_yscale("log")
        ax.set_title("Трансмиссия")
        show_fig(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x="owner", y="selling_price", ax=ax)
        ax.set_yscale("log")
        ax.set_title("История владения")
        ax.tick_params(axis="x", rotation=20)
        show_fig(fig)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x="fuel", y="selling_price", ax=ax)
        ax.set_yscale("log")
        ax.set_title("Тип топлива")
        show_fig(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x="seats", y="selling_price", ax=ax)
        ax.set_yscale("log")
        ax.set_title("Количество мест")
        show_fig(fig)

    st.subheader("Топ-15 марок по медианной цене")
    brands = df["name"].astype(str).str.strip().str.split().str[0]
    brand_stats = (
        df.assign(brand=brands)
        .groupby("brand")["selling_price"]
        .agg(["median", "count"])
        .query("count >= 30")
        .sort_values("median", ascending=False)
        .head(15)
        .sort_values("median")
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(brand_stats.index, brand_stats["median"], color="#4c72b0")
    ax.set_xlabel("Медианная цена, ₽")
    ax.set_title("Медианная цена по маркам (не менее 30 объявлений)")
    show_fig(fig)

    st.subheader("Корреляции числовых признаков")
    num_cols = df.select_dtypes(include="number").columns
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
        square=True,
        linewidths=0.5,
    )
    ax.set_title("Матрица корреляций Пирсона")
    show_fig(fig)
    st.caption(
        "`max_power`, `torque` и `engine` сильно коррелируют между собой. "
        "Связь `year`–`price` нелинейна, поэтому Пирсон её занижает."
    )


# --- Предсказание ----------------------------------------------------------


def page_predict() -> None:
    st.title("💰 Предсказание стоимости")
    st.write(
        "Можно загрузить CSV с объектами или ввести характеристики одного "
        "автомобиля вручную."
    )

    mode = st.radio(
        "Способ ввода",
        ["CSV-файл", "Ручной ввод"],
        horizontal=True,
    )

    if mode == "CSV-файл":
        st.subheader("Загрузка CSV")
        st.write("Обязательные колонки: `" + "`, `".join(REQUIRED_COLUMNS) + "`.")
        st.caption(
            "Формат `torque` — как в исходном датасете, например "
            "`190Nm@ 2000rpm`, либо просто число (тогда обороты заполнятся "
            "медианой train)."
        )

        try:
            sample_raw = (
                load_raw_train_data()
                .drop(columns=["selling_price"], errors="ignore")
                .head(5)
            )
            st.download_button(
                "Скачать пример CSV (5 строк)",
                data=sample_raw.to_csv(index=False).encode("utf-8-sig"),
                file_name="sample_cars.csv",
                mime="text/csv",
            )
        except Exception:
            st.info("Пример CSV недоступен: нет доступа к обучающему файлу.")

        uploaded = st.file_uploader("CSV с объектами", type=["csv"])
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Не удалось прочитать CSV: {exc}")
                return

            st.dataframe(df.head(10), width="stretch")
            missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            if missing:
                st.error("В файле не хватает колонок: " + ", ".join(missing))
                return

            if st.button("Предсказать", type="primary"):
                with st.spinner("Считаем прогнозы..."):
                    preds = predictor.predict(df)
                result = df.copy()
                result["predicted_price"] = np.round(preds, 0)

                st.success(f"Готово: {len(result):,} прогнозов")
                st.dataframe(result, width="stretch")
                st.download_button(
                    "Скачать прогнозы",
                    data=result.to_csv(index=False).encode("utf-8-sig"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )

    else:
        st.subheader("Характеристики автомобиля")
        with st.form("manual_form"):
            c1, c2, c3 = st.columns(3)

            name = c1.text_input("Название (name)", "Maruti Swift VDI")
            year = c1.number_input(
                "Год выпуска", min_value=1990, max_value=2020, value=2018, step=1
            )
            st.caption("Модель обучена на данных до 2020 года, поэтому год ограничен 2020-м.")
            km_driven = c1.number_input(
                "Пробег, км",
                min_value=0,
                max_value=1_000_000,
                value=50_000,
                step=1_000,
            )

            fuel = c2.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG", "Electric"])
            seller_type = c2.selectbox(
                "Тип продавца", ["Individual", "Dealer", "Trustmark Dealer"]
            )
            transmission = c2.selectbox("Коробка передач", ["Manual", "Automatic"])

            owner = c3.selectbox(
                "Владелец",
                [
                    "First Owner",
                    "Second Owner",
                    "Third Owner",
                    "Fourth & Above Owner",
                    "Test Drive Car",
                ],
            )
            seats = c3.selectbox(
                "Количество мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2
            )

            mileage = c1.number_input(
                "Расход, kmpl",
                min_value=0.0,
                max_value=50.0,
                value=20.0,
                step=0.1,
            )
            engine = c2.number_input(
                "Объём двигателя, CC",
                min_value=500,
                max_value=5000,
                value=1200,
                step=50,
            )
            max_power = c3.number_input(
                "Мощность, bhp",
                min_value=0.0,
                max_value=600.0,
                value=85.0,
                step=1.0,
            )
            torque = c1.number_input(
                "Крутящий момент, Nm",
                min_value=0.0,
                max_value=2000.0,
                value=160.0,
                step=5.0,
            )
            max_torque_rpm = c2.number_input(
                "Обороты макс. момента, rpm",
                min_value=1000,
                max_value=10000,
                value=3000,
                step=100,
            )

            submitted = st.form_submit_button("Рассчитать цену", type="primary")

        if submitted:
            row = pd.DataFrame(
                [
                    {
                        "name": name,
                        "year": year,
                        "km_driven": km_driven,
                        "fuel": fuel,
                        "seller_type": seller_type,
                        "transmission": transmission,
                        "owner": owner,
                        "mileage": mileage,
                        "engine": engine,
                        "max_power": max_power,
                        "torque": f"{torque} Nm @ {max_torque_rpm} rpm",
                        "seats": seats,
                    }
                ]
            )
            with st.spinner("Считаем прогноз..."):
                pred = float(predictor.predict(row)[0])

            st.metric("Прогноз стоимости", f"{pred:,.0f} ₽")
            st.caption(
                "Модель: `Ridge(alpha=50)` на 266 FE-признаках, "
                "таргет `log1p(selling_price)`."
            )
            with st.expander("Показать входные данные"):
                st.dataframe(
                    row.T.rename(columns={0: "Значение"}).astype(str),
                    width="stretch",
                )


# --- Веса модели -----------------------------------------------------------


def page_weights() -> None:
    st.title("🧮 Веса модели")
    st.write(
        "Коэффициенты `Ridge` на стандартизованных признаках. Чем больше "
        "модуль коэффициента, тем сильнее признак влияет на прогноз "
        "логарифма цены."
    )

    coefs = pd.DataFrame(
        {
            "feature": artifacts["feature_columns"],
            "coef": artifacts["model"].coef_,
        }
    )
    coefs["abs_coef"] = coefs["coef"].abs()

    top_n = st.slider(
        "Сколько признаков показать", min_value=10, max_value=60, value=25, step=5
    )
    top = (
        coefs.sort_values("abs_coef", ascending=False)
        .head(top_n)
        .sort_values("coef")
    )

    fig, ax = plt.subplots(figsize=(11, max(4, top_n * 0.32)))
    colors = np.where(top["coef"] >= 0, "#2ca02c", "#d62728")
    ax.barh(top["feature"], top["coef"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент Ridge (изменение log-цены на 1 SD признака)")
    ax.set_title(f"Топ-{top_n} признаков по модулю коэффициента")
    show_fig(fig)

    st.caption(
        "Зелёные столбцы увеличивают цену, красные — уменьшают. Признаки "
        "стандартизованы, поэтому модули коэффициентов сопоставимы. Для "
        "one-hot признаков «1 SD» — условная величина."
    )

    table = top[["feature", "coef"]].rename(
        columns={"feature": "Признак", "coef": "Коэффициент"}
    )
    st.dataframe(table.iloc[::-1], width="stretch")

    st.subheader("Самые сильные положительные и отрицательные веса")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Увеличивают цену**")
        st.dataframe(
            coefs.sort_values("coef", ascending=False)
            .head(10)[["feature", "coef"]]
            .rename(columns={"feature": "Признак", "coef": "Коэффициент"}),
            width="stretch",
        )
    with c2:
        st.markdown("**Уменьшают цену**")
        st.dataframe(
            coefs.sort_values("coef")
            .head(10)[["feature", "coef"]]
            .rename(columns={"feature": "Признак", "coef": "Коэффициент"}),
            width="stretch",
        )


# --- О модели --------------------------------------------------------------


def page_about() -> None:
    st.title("ℹ️ О модели")

    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test R²", f"{metrics['test_r2']:.4f}")
        c2.metric("Test RMSE", f"{metrics['test_rmse']:,.0f} ₽")
        c3.metric(
            "Business ±10%",
            f"{metrics['test_business_metrics_10pct'] * 100:.2f}%",
        )
        c4.metric("AsymRMSE", f"{metrics['test_asym_rmse']:,.0f} ₽")

    st.markdown(
        """
        **Модель:** `Ridge(alpha=50)`, обученная на 266 признаках после
        Feature Engineering. Целевая переменная — `log1p(selling_price)`,
        поэтому на инференсе применяется `np.expm1`.

        **Что внутри `car_price_model.pkl`:**

        * `model` — обученная Ridge-регрессия;
        * `scaler` — параметры `StandardScaler`;
        * `poly` — `PolynomialFeatures(degree=2)`;
        * `ohe` — `OneHotEncoder`;
        * `clip_bounds`, `freq_models`, `train_medians` — параметры
          предобработки, посчитанные только по `train`;
        * `feature_columns` — порядок 266 признаков;
        * `target_transform = 'log1p'`.

        **Метрики на тесте:** R² = 0.9572, RMSE ≈ 156 930 ₽,
        доля прогнозов в пределах ±10% = 47.3%.
        """
    )

    st.subheader("Артефакты")
    artifact_info = pd.DataFrame(
        [
            {"Ключ": key, "Тип": type(value).__name__}
            for key, value in artifacts.items()
        ]
    )
    st.dataframe(artifact_info, width="stretch")

    st.subheader("Ссылки")
    st.markdown(
        "* [Репозиторий на GitHub](https://github.com/NoBashLord/car-price-hw)\n"
        "* [Ноутбук с экспериментами]"
        "(https://github.com/NoBashLord/car-price-hw/blob/main/"
        "AI_HW1_Regression_with_inference_pro.ipynb)"
    )


# --- Роутинг ---------------------------------------------------------------

if page == "EDA":
    page_eda()
elif page == "Предсказание":
    page_predict()
elif page == "Веса модели":
    page_weights()
else:
    page_about()
