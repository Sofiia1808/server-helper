import numpy as np
import pandas as pd
import streamlit as st

from core import SRV_COLS, SRV_LABELS, STATES, server_state_model

df, scaler, mlp, metrics = server_state_model()
normal = df[df.state == 0][SRV_COLS]
P95 = normal.quantile(0.95)          # «звичайна» межа кожного показника для справних серверів
ICON = {0: "🟢", 1: "🟠", 2: "🔴"}
ADVICE = {
    0: "Сервер працює в штатному режимі. Дій не потрібно, продовжуйте моніторинг.",
    1: "Сервер перевантажений: перевірте процеси з найбільшим споживанням CPU/RAM, розгляньте балансування "
       "навантаження або додавання ресурсів. Стежте, щоб стан не перейшов у передаварійний.",
    2: "Ризик відмови! Перегляньте журнали помилок, стан дисків і температуру, підготуйте перемикання на резерв "
       "і створіть заявку з пріоритетом 1.",
}

st.title("🩺 Діагностика стану сервера")
st.caption("Практичне заняття №2 · класифікація · багатошаровий перцептрон MLP (150, 100, 50), ReLU, Adam, early stopping")


def predict(frame: pd.DataFrame):
    proba = mlp.predict_proba(scaler.transform(frame[SRV_COLS].values))
    return proba.argmax(1), proba


tab1, tab2, tab3 = st.tabs(["Перевірити один сервер", "Перевірити список серверів (CSV)", "Як навчено модель (результати ПЗ2)"])

with tab1:
    presets = {"Типовий справний": 0, "Типовий перевантажений": 1, "Типовий передаварійний": 2}
    choice = st.radio("Заповнити поля прикладом:", list(presets), horizontal=True)
    base = df[df.state == presets[choice]][SRV_COLS].median()
    with st.form("one_server"):
        cols = st.columns(5)
        values = {}
        for i, c in enumerate(SRV_COLS):
            values[c] = cols[i % 5].number_input(SRV_LABELS[c], min_value=0.0, value=float(round(base[c], 1)),
                                                 step=1.0 if base[c] > 5 else 0.1, key=f"{c}_{choice}")
        go = st.form_submit_button("Визначити стан", type="primary")
    if go:
        row = pd.DataFrame([values])
        state, proba = predict(row)
        s = int(state[0])
        st.subheader(f"{ICON[s]} Стан сервера: **{STATES[s]}**  (впевненість {proba[0, s]:.0%})")
        {0: st.success, 1: st.warning, 2: st.error}[s](ADVICE[s])
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Ймовірності станів**")
            st.bar_chart(pd.DataFrame({"ймовірність": proba[0]}, index=STATES))
        with c2:
            over = [(SRV_LABELS[c], values[c], P95[c]) for c in SRV_COLS if c != "iops" and values[c] > P95[c]]
            st.markdown("**Показники, вищі за норму справних серверів (95-й перцентиль)**")
            if over:
                st.dataframe(pd.DataFrame(over, columns=["Показник", "Значення", "Межа норми"]).round(1),
                             hide_index=True, width="stretch")
            else:
                st.write("Усі показники в межах, типових для справних серверів.")

with tab2:
    st.write("Завантажте CSV із колонками показників (можна додати колонку `server` з назвою сервера). "
             "Нижче — шаблон з прикладом шести серверів.")
    example = df.groupby("state").sample(2, random_state=1).drop(columns="state")
    example.insert(0, "server", [f"srv-{i:02d}" for i in range(1, len(example) + 1)])
    st.download_button("⬇️ Завантажити шаблон CSV", example.to_csv(index=False).encode("utf-8-sig"),
                       "servers_metrics_template.csv", "text/csv")
    up = st.file_uploader("CSV з показниками серверів", type="csv", key="srv_csv")
    data = pd.read_csv(up) if up else example
    if not up:
        st.info("Файл не завантажено — показано результат для шаблону.")
    missing = [c for c in SRV_COLS if c not in data.columns]
    if missing:
        st.error(f"У файлі немає колонок: {', '.join(missing)}")
    else:
        state, proba = predict(data)
        res = data.copy()
        res.insert(1 if "server" in res.columns else 0, "стан", [f"{ICON[s]} {STATES[s]}" for s in state])
        res.insert(2 if "server" in res.columns else 1, "впевненість", proba.max(1).round(2))
        st.dataframe(res, hide_index=True, width="stretch")
        counts = pd.Series([STATES[s] for s in state]).value_counts()
        st.write(" · ".join(f"**{k}**: {v}" for k, v in counts.items()))
        st.download_button("⬇️ Завантажити результат", res.to_csv(index=False).encode("utf-8-sig"),
                           "servers_state_result.csv", "text/csv")

with tab3:
    c1, c2, c3 = st.columns(3)
    c1.metric("Точність на тесті", f"{metrics['test_acc']:.3f}")
    c2.metric("Macro-F1", f"{metrics['f1_macro']:.3f}")
    c3.metric("F1 «передаварійний»", f"{metrics['f1_per_class'][2]:.3f}")
    st.markdown(f"""
Навчальні дані: **{len(df)}** записів телеметрії (норма / перевантаження / передаварійний =
{' / '.join(str(x) for x in df.state.value_counts().sort_index())}), 4% шуму розмітки; поділ 70/30 зі стратифікацією.
Ознаки стандартизовано (StandardScaler). Конфігурацію мережі обрано за результатами дослідження параметрів у ПЗ2.
""")
    st.markdown("**Матриця помилок на тестовій вибірці** (рядки — справжній стан, стовпці — прогноз)")
    st.dataframe(pd.DataFrame(metrics["cm"], index=STATES, columns=STATES), width="stretch")
    st.markdown("**Розподіл станів у просторі ознак**")
    a, b = st.columns(2)
    x = a.selectbox("Вісь X", SRV_COLS, index=0)
    y = b.selectbox("Вісь Y", SRV_COLS, index=1)
    plot = df.assign(стан=df.state.map(dict(enumerate(STATES))))
    st.scatter_chart(plot, x=x, y=y, color="стан", height=380)
    st.markdown("**Середні показники за станами**")
    st.dataframe(df.groupby("state")[SRV_COLS].mean().round(1).rename(index=dict(enumerate(STATES))),
                 width="stretch")
    st.markdown("""
**Висновки (ПЗ2).** Мережа з регуляризацією та early stopping узагальнює без перенавчання (train ≈ test ≈ 0.97).
Найскладніше розпізнається рідкісний клас «передаварійний» — для моніторингу це найважливіший клас, бо пропущена
відмова дорожча за хибну тривогу, тому модель обрано за macro-F1 і F1 цього класу.
""")
