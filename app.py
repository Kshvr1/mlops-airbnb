import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airbnb Price Predictions Dashboard", layout="wide")
st.title("Анализ предсказаний модели (Inside Airbnb)")

def make_sample_csv(seed: int = 42, shift: float = 0.0) -> str:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "room_type": rng.choice(["Entire home/apt", "Private room", "Shared room"], size=120, p=[0.65, 0.30, 0.05]),
        "accommodates": rng.integers(1, 7, size=120),
        "predicted_price": np.round(rng.normal(165 + shift, 45, size=120).clip(35, 500), 2),
    })
    return df.to_csv(index=False)

st.sidebar.header("Загрузка данных")
baseline_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type=["csv"], key="base")
current_file = st.sidebar.file_uploader("Новая выборка (CSV)", type=["csv"], key="curr")

use_demo = st.sidebar.checkbox("Использовать демо-данные, если файлы не загружены", value=True)

if baseline_file is not None:
    df_base = pd.read_csv(baseline_file)
elif use_demo:
    df_base = pd.read_csv(io.StringIO(make_sample_csv(seed=42, shift=0.0)))
else:
    df_base = None

if current_file is not None:
    df_curr = pd.read_csv(current_file)
elif use_demo:
    df_curr = pd.read_csv(io.StringIO(make_sample_csv(seed=99, shift=22.0)))
else:
    df_curr = None

if df_curr is None:
    st.info("Загрузите CSV с предсказаниями в боковой панели или включите демо-режим.")
    st.stop()

pred_col = "predicted_price" if "predicted_price" in df_curr.columns else df_curr.select_dtypes(include="number").columns[-1]

st.subheader("Основные метрики новой выборки")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Число объектов", len(df_curr))
c2.metric("Средняя цена ($)", f"{df_curr[pred_col].mean():.2f}")
c3.metric("Медиана ($)", f"{df_curr[pred_col].median():.2f}")
c4.metric("Мин / Макс ($)", f"{df_curr[pred_col].min():.0f} / {df_curr[pred_col].max():.0f}")

st.subheader("Сводные статистики предсказаний")
st.dataframe(df_curr[[pred_col]].describe().T, use_container_width=True)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("1. Распределение предсказаний (новая vs базовая)")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    if df_base is not None and pred_col in df_base.columns:
        ax1.hist(df_base[pred_col], bins=25, alpha=0.5, label="Базовая выборка", density=True)
    ax1.hist(df_curr[pred_col], bins=25, alpha=0.6, label="Новая выборка", density=True)
    ax1.set_xlabel("Предсказанная цена ($)")
    ax1.set_ylabel("Плотность")
    ax1.legend()
    st.pyplot(fig1)

with col_right:
    st.subheader("2. Средняя предсказанная цена по типам жилья")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    if "room_type" in df_curr.columns:
        grouped = df_curr.groupby("room_type")[pred_col].mean().sort_values()
        grouped.plot(kind="barh", ax=ax2, color="#4C78A8")
        ax2.set_xlabel("Средняя предсказанная цена ($)")
        ax2.set_ylabel("")
    else:
        ax2.boxplot(df_curr[pred_col])
        ax2.set_ylabel("Предсказанная цена ($)")
    st.pyplot(fig2)

if df_base is not None and pred_col in df_base.columns:
    st.subheader("Сравнение базовой и новой выборок")
    diff = df_curr[pred_col].mean() - df_base[pred_col].mean()
    comp_df = pd.DataFrame({
        "Выборка": ["Базовая", "Новая"],
        "Объектов": [len(df_base), len(df_curr)],
        "Среднее ($)": [round(df_base[pred_col].mean(), 2), round(df_curr[pred_col].mean(), 2)],
        "Медиана ($)": [round(df_base[pred_col].median(), 2), round(df_curr[pred_col].median(), 2)],
        "Стд. отклонение": [round(df_base[pred_col].std(), 2), round(df_curr[pred_col].std(), 2)],
    })
    st.dataframe(comp_df, use_container_width=True)
    st.write(f"Разница средних предсказаний (Новая − Базовая): **{diff:+.2f} $**")
