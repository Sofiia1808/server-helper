import numpy as np
import pandas as pd
import streamlit as st

from core import HOURS, PZ3_EPS, PZ3_MIN_SAMPLES, assign_profiles, load_profile_model

servers, true_kind, pca, Z, labels, names, _, metrics = load_profile_model()
mean_profiles = pd.DataFrame({names[l]: servers.values[labels == l].mean(0) for l in sorted(set(labels))}, index=HOURS)

st.title("📈 Профілі навантаження серверів")
st.caption(f"Практичне заняття №3 · навчання без учителя · PCA(2) + DBSCAN (eps={PZ3_EPS}, min_samples={PZ3_MIN_SAMPLES})")


def example_servers():
    """Кілька «нових» серверів, яких не було в навчальному парку (інше зерно генератора)."""
    rng = np.random.default_rng(2026)
    h = np.arange(24)
    shapes = {
        "web-new-01": 20 + 55 * np.exp(-((h - 14) / 4.0) ** 2),
        "batch-new-02": 15 + 70 * ((h >= 1) & (h <= 5)),
        "db-new-03": 60 + 8 * np.sin(h / 24 * 2 * np.pi),
        "backup-new-04": 5 + 2 * np.sin(h / 24 * 2 * np.pi),
        "suspicious-05": 10 + 80 * (rng.random(24) > 0.6),        # хаотичні сплески
        "hung-06": np.full(24, 97.0),                              # процес «завис» на 100% CPU
    }
    rows = {k: np.clip(v + rng.normal(0, 4, 24), 0, 100).round(1) for k, v in shapes.items()}
    return pd.DataFrame(rows, index=HOURS).T


tab1, tab2 = st.tabs(["Перевірити свої сервери", "Еталонний серверний парк (результати ПЗ3)"])

with tab1:
    st.write("Введіть або вставте добові профілі завантаження CPU (24 погодинні значення, %). "
             "Кожен рядок — один сервер. Можна редагувати таблицю прямо тут або завантажити CSV "
             "(перша колонка — назва сервера, далі 24 колонки годин).")
    up = st.file_uploader("CSV з профілями", type="csv", key="prof_csv")
    if up:
        raw = pd.read_csv(up, index_col=0)
        num = raw.select_dtypes("number")
        if num.shape[1] != 24:
            st.error(f"Очікується 24 числові колонки (години), а знайдено {num.shape[1]}.")
            st.stop()
        num.columns = HOURS
        data = num
    else:
        data = st.data_editor(example_servers(), width="stretch", num_rows="dynamic", key="prof_editor")
    st.download_button("⬇️ Шаблон CSV", example_servers().to_csv().encode("utf-8-sig"), "load_profiles_template.csv", "text/csv")

    data = data.dropna()
    if len(data):
        z, lab, dist, nm = assign_profiles(data.clip(0, 100))
        res = pd.DataFrame({"сервер": data.index, "група": [nm[l] for l in lab],
                            "аномалія": ["⚠️ так" if l == -1 else "ні" for l in lab],
                            "середнє CPU, %": data.mean(1).round(1).values,
                            "пік CPU, %": data.max(1).round(1).values,
                            "година піку": [HOURS[i] for i in data.values.argmax(1)]})
        st.subheader("Результат")
        st.dataframe(res, hide_index=True, width="stretch")
        n_anom = int((lab == -1).sum())
        if n_anom:
            st.error(f"Виявлено аномальних серверів: {n_anom}. Їхній добовий режим не схожий на жоден типовий — "
                     "перевірте процеси, розклад задач і можливе несанкціоноване використання (наприклад, майнінг).")
        else:
            st.success("Аномальних серверів не виявлено — усі профілі відповідають типовим режимам роботи.")

        pick = st.selectbox("Порівняти профіль сервера з типовим профілем його групи:", list(data.index))
        i = list(data.index).index(pick)
        chart = pd.DataFrame({f"{pick}": data.loc[pick].values}, index=HOURS)
        if lab[i] != -1:
            chart[f"типовий: {nm[lab[i]]}"] = mean_profiles[nm[lab[i]]].values
        else:
            for col in mean_profiles.columns.drop(names[-1]):
                chart[f"типовий: {col}"] = mean_profiles[col].values
        st.line_chart(chart, height=320, x_label="година доби", y_label="CPU, %")

        st.markdown("**Положення ваших серверів на карті PCA серед еталонного парку**")
        ref = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "тип": "еталонний парк"})
        new = pd.DataFrame({"PC1": z[:, 0], "PC2": z[:, 1], "тип": ["ваш сервер: аномалія" if l == -1 else "ваш сервер" for l in lab]})
        st.scatter_chart(pd.concat([ref, new]), x="PC1", y="PC2", color="тип",
                         size=None, height=380)

with tab2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Серверів у парку", len(servers))
    c2.metric("ARI (DBSCAN / k-means)", f"{metrics['ari_dbscan']:.3f} / {metrics['ari_kmeans']:.3f}")
    c3.metric("Знайдено аномалій", f"{metrics['anomalies_found']} з {metrics['anomalies_total']}")
    st.markdown(f"PCA(2) пояснює {metrics['explained'].sum():.0%} дисперсії профілів "
                f"({metrics['explained'][0]:.0%} + {metrics['explained'][1]:.0%}).")
    st.markdown("**Кластери на площині двох головних компонент**")
    st.scatter_chart(pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "кластер": [names[l] for l in labels]}),
                     x="PC1", y="PC2", color="кластер", height=420)
    st.markdown("**Середні добові профілі кластерів**")
    st.line_chart(mean_profiles, height=320, x_label="година доби", y_label="CPU, %")
    st.markdown("**Кластери DBSCAN проти справжніх типів серверів**")
    st.dataframe(pd.crosstab(pd.Series([names[l] for l in labels], name="кластер DBSCAN"),
                             pd.Series(true_kind, name="справжній тип")), width="stretch")
    st.write("Сервери, позначені як аномальні:", ", ".join(servers.index[labels == -1]))
    st.markdown("""
**Висновки (ПЗ3).** DBSCAN без розмітки відновлює 4 типи серверів і відносить до шуму 11 з 12 аномальних профілів
(один «зависший» сервер із постійним ~95% CPU потрапив до кластера БД, бо його профіль справді схожий).
На відміну від k-means, DBSCAN не потребує заздалегідь знати кількість кластерів і має поняття шуму —
це головна перевага для виявлення аномалій у моніторингу.

*Як перевіряються нові сервери:* сервер належить кластеру, якщо в радіусі eps від нього на карті PCA є ядрова
точка цього кластера (правило DBSCAN); інакше він позначається як аномалія.
""")
