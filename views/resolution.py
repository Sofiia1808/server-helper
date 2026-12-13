import numpy as np
import pandas as pd
import streamlit as st

from core import CATEGORIES, REG_NUM, resolution_models

df, fitted, table, best, (X_te, y_te) = resolution_models()
model = fitted[best]

st.title("⏱️ Прогноз часу усунення інциденту")
st.caption(f"Практичне заняття №1 · регресійний аналіз · найкраща модель: {best}")
st.write("Модель оцінює, скільки годин займе вирішення заявки (інциденту) за її характеристиками. "
         "Це допомагає автоматично встановлювати SLA-термін і розподіляти навантаження між інженерами.")

FIELDS = {
    "priority": "Пріоритет (1 — критичний … 4 — низький)", "category": "Категорія",
    "n_messages": "Повідомлень у листуванні", "queue_load": "Відкритих заявок у черзі",
    "engineer_exp": "Досвід виконавця, років", "n_attachments": "Вкладень (логи, скріншоти)",
    "created_hour": "Година створення", "is_weekend": "Створено у вихідний",
}

tab1, tab2, tab3 = st.tabs(["Спрогнозувати одну заявку", "Список заявок (CSV)", "Порівняння моделей (результати ПЗ1)"])

with tab1:
    with st.form("one_ticket"):
        c1, c2, c3, c4 = st.columns(4)
        row = {
            "priority": c1.selectbox(FIELDS["priority"], [1, 2, 3, 4], index=1),
            "category": c2.selectbox(FIELDS["category"], CATEGORIES),
            "n_messages": c3.number_input(FIELDS["n_messages"], 1, 50, 4),
            "queue_load": c4.number_input(FIELDS["queue_load"], 0, 200, 40),
            "engineer_exp": c1.number_input(FIELDS["engineer_exp"], 0.0, 40.0, 3.0, 0.5),
            "n_attachments": c2.number_input(FIELDS["n_attachments"], 0, 20, 1),
            "created_hour": c3.slider(FIELDS["created_hour"], 0, 23, 10),
            "is_weekend": int(c4.checkbox(FIELDS["is_weekend"])),
        }
        go = st.form_submit_button("Спрогнозувати", type="primary")
    if go:
        X = pd.DataFrame([row])[REG_NUM + ["category"]]
        hours = max(0.25, float(model.predict(X)[0]))
        rmse = table.loc[best, "RMSE, год"]
        st.subheader(f"Очікуваний час вирішення: **{hours:.1f} год**")
        st.caption(f"Типова похибка моделі (RMSE на тесті) ≈ ±{rmse:.1f} год → реалістичний інтервал "
                   f"{max(0, hours - rmse):.1f}–{hours + rmse:.1f} год.")
        sla = {1: 4, 2: 8, 3: 24, 4: 72}[row["priority"]]
        if hours + rmse > sla:
            st.warning(f"Ризик порушення SLA: для пріоритету {row['priority']} цільовий термін {sla} год. "
                       "Варто призначити досвідченішого інженера або підняти пріоритет у черзі.")
        else:
            st.success(f"Укладається в SLA для пріоритету {row['priority']} ({sla} год).")
        others = {name: max(0.25, float(m.predict(X)[0])) for name, m in fitted.items()}
        st.markdown("**Прогнози всіх моделей, год**")
        st.bar_chart(pd.Series(others, name="год"), horizontal=True, height=260)

with tab2:
    template = df.drop(columns="resolution_hours").head(8)
    st.write("Колонки CSV: " + ", ".join(f"`{c}`" for c in REG_NUM + ["category"]) +
             f". Категорії: {', '.join(CATEGORIES)}.")
    st.download_button("⬇️ Шаблон CSV", template.to_csv(index=False).encode("utf-8-sig"), "tickets_template.csv", "text/csv")
    up = st.file_uploader("CSV із заявками", type="csv", key="tick_csv")
    data = pd.read_csv(up) if up else template
    if not up:
        st.info("Файл не завантажено — показано прогноз для шаблону.")
    missing = [c for c in REG_NUM + ["category"] if c not in data.columns]
    bad_cat = set(data.get("category", pd.Series(dtype=str))) - set(CATEGORIES)
    if missing:
        st.error(f"Немає колонок: {', '.join(missing)}")
    elif bad_cat:
        st.error(f"Невідомі категорії: {', '.join(map(str, bad_cat))}")
    else:
        out = data.copy()
        out["прогноз, год"] = np.clip(model.predict(data[REG_NUM + ["category"]]), 0.25, None).round(1)
        st.dataframe(out, hide_index=True, width="stretch")
        st.download_button("⬇️ Завантажити результат", out.to_csv(index=False).encode("utf-8-sig"),
                           "tickets_forecast.csv", "text/csv")

with tab3:
    st.markdown(f"Навчальні дані: **{len(df)}** синтетичних заявок, поділ 75/25. Категорія кодується one-hot, "
                "числові ознаки стандартизуються.")
    st.dataframe(table.style.highlight_max(subset=["R² test", "R² CV(5)"], color="#c8e6c9")
                 .highlight_min(subset=["RMSE, год", "MAE, год"], color="#c8e6c9").format("{:.3f}"),
                 width="stretch")
    st.markdown("**Прогноз проти факту на тестовій вибірці**")
    pred = fitted[best].predict(X_te)
    st.scatter_chart(pd.DataFrame({"факт, год": y_te.values, "прогноз, год": pred}), x="факт, год", y="прогноз, год", height=360)
    st.markdown("**Зв'язок ознак із часом вирішення (кореляція)**")
    corr = df.drop(columns="category").corr()["resolution_hours"].drop("resolution_hours").sort_values()
    st.bar_chart(corr.rename(index=FIELDS), horizontal=True, height=300)
    st.markdown("""
**Висновки (ПЗ1).** Найкраща якість на тесті — у поліноміальної регресії з регуляризацією ElasticNet
(R² ≈ 0.67, RMSE ≈ 3.4 год); лінійна регресія і Ridge з малим α близькі до неї. Поліноміальна модель без
регуляризації перенавчається (R² train ≈ 0.96), а надмірна регуляризація призводить до недонавчання.
Найсильніше час вирішення зростає у вихідні, з кількістю повідомлень, завантаженням черги та нижчим пріоритетом,
а досвід інженера його зменшує.
""")
