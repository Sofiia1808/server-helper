import streamlit as st

st.markdown("""
<div style="background:linear-gradient(120deg,#b71c1c 0%,#8e0000 45%,#14532d 100%);border-radius:16px;
            padding:22px 28px;margin-bottom:18px;color:#fff;position:relative;overflow:hidden;
            box-shadow:0 6px 18px rgba(20,33,61,.18)">
  <div style="font-size:2.1rem;font-weight:700;line-height:1.2">🖥️ Помічник адміністратора серверів</div>
  <div style="font-size:1.05rem;margin-top:6px;opacity:.92">🎄 Святкове чергування: сервери під наглядом, поки всі зустрічають Новий рік ✨</div>
  <div style="position:absolute;right:22px;top:10px;font-size:3.4rem;opacity:.9">🎁</div>
</div>
""", unsafe_allow_html=True)
if not st.session_state.get("snow_shown"):
    st.snow()
    st.session_state.snow_shown = True
st.markdown(
    "Інтелектуальна система підтримки адміністратора серверного парку. Кожен розділ — це модель машинного "
    "навчання або LLM, побудована в практичних заняттях з дисципліни «Інтелектуальні технології». "
    "У кожному розділі можна **переглянути результати** на навчальних даних і **ввести власні дані** "
    "(реальні або згенеровані), щоб отримати результат для них."
)

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.subheader("🩺 Діагностика стану сервера")
        st.caption("ПЗ2 · класифікація · нейромережа MLP")
        st.write("За 10 показниками моніторингу (CPU, RAM, swap, диск, мережа, температура, помилки, час відгуку) "
                 "визначає стан: **норма / перевантаження / передаварійний**.")
        st.page_link("views/state.py", label="Перевірити сервер", icon="➡️")
    with st.container(border=True):
        st.subheader("⏱️ Прогноз часу усунення")
        st.caption("ПЗ1 · регресія · поліноміальна + ElasticNet")
        st.write("Прогнозує, скільки годин займе вирішення заявки/інциденту, щоб планувати SLA і завантаження інженерів.")
        st.page_link("views/resolution.py", label="Спрогнозувати час", icon="➡️")
with c2:
    with st.container(border=True):
        st.subheader("📈 Профілі навантаження")
        st.caption("ПЗ3 · кластеризація · PCA + DBSCAN")
        st.write("Групує сервери за добовим профілем CPU (веб, пакетна обробка, БД, простій) і знаходить "
                 "**аномальні сервери**, що потребують уваги.")
        st.page_link("views/profiles.py", label="Проаналізувати профілі", icon="➡️")
    with st.container(border=True):
        st.subheader("🤖 LLM-асистент інцидентів")
        st.caption("ПЗ4 · великі мовні моделі · Gemini")
        st.write("Читає текст звернення чи опис інциденту, визначає категорію і пріоритет, "
                 "формулює суть проблеми та перші кроки для адміністратора.")
        st.page_link("views/llm.py", label="Розібрати інцидент", icon="➡️")

st.divider()
st.markdown("""
**Як це пов'язано між собою.** Моніторинг знімає телеметрію → модель ПЗ2 оцінює поточний стан кожного сервера →
модель ПЗ3 виявляє сервери з нетиповим добовим режимом → при проблемі створюється заявка, яку LLM (ПЗ4) класифікує
й описує → модель ПЗ1 прогнозує час її вирішення.

**Дані.** Реальна телеметрія серверів конфіденційна, тому моделі навчено на синтетичних даних із правдоподібними
залежностями (зерно генератора = номер варіанта 3), так само як у ноутбуках Kaggle.
""")
