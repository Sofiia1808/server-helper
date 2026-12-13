import json
import re
import time

import pandas as pd
import requests
import streamlit as st

from core import CATEGORIES

st.title("🤖 LLM-асистент інцидентів")
st.caption("Практичне заняття №4 · великі мовні моделі · Google Gemini (zero-shot, системний промпт, відповідь у JSON)")

SYSTEM = (
    "Ти — черговий диспетчер служби підтримки серверної інфраструктури. Для звернення користувача або опису "
    f"інциденту визнач категорію з переліку {CATEGORIES}, пріоритет від 1 (критичний: зупинено роботу багатьох людей, "
    "сервісу або керівника) до 4 (низький, планові запити), стислий опис проблеми (до 12 слів) і 2–4 перші кроки "
    "діагностики для адміністратора. Відповідай українською і ЛИШЕ JSON у форматі "
    '{"category": "...", "priority": N, "summary": "...", "steps": ["...", "..."]}'
)
MODELS = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-flash-lite-latest", "gemini-2.5-flash-lite"]
EXAMPLES = [
    "На srv-db-02 закінчилось місце на диску /var, PostgreSQL перестав приймати записи, CRM не зберігає замовлення.",
    "Веб-сервер srv-web-01 відповідає по 8–10 секунд, у журналі nginx багато помилок 502 з 9:00.",
    "Прошу створити обліковий запис і VPN-доступ до тестового сервера для нового розробника з понеділка.",
    "Після оновлення ядра srv-backup-03 не завантажується, резервне копіювання цієї ночі не виконано.",
    "Втрата пакетів до серверної стійки №2 близько 15%, комутатор періодично перезавантажується.",
    "Потрібно встановити Docker і оновити Python до 3.12 на srv-dev-05, не терміново.",
]
PRIO = {1: "🔴 1 — критичний", 2: "🟠 2 — високий", 3: "🟡 3 — середній", 4: "🟢 4 — низький"}


def get_key():
    try:
        key = st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        key = ""
    return key or st.session_state.get("user_key", "")


# Моделі Flash за замовчуванням спершу «обмірковують» відповідь (thinking), що додає десятки секунд.
# Для класифікації звернення це не потрібно, тому вимикаємо: Gemini 3 — thinkingLevel=minimal,
# Gemini 2.5 — thinkingBudget=0; якщо модель не приймає параметр (HTTP 400), пробуємо наступний варіант.
FAST_VARIANTS = [{"thinkingConfig": {"thinkingLevel": "minimal"}}, {"thinkingConfig": {"thinkingBudget": 0}}, {}]


@st.cache_resource
def _gemini_choice():
    """Спільна для всіх відвідувачів пам'ять: яка модель і який варіант налаштувань спрацювали востаннє."""
    return {"model": None, "extra": None}


def ask_gemini(text, key, temperature):
    choice = _gemini_choice()
    order = ([choice["model"]] if choice["model"] else []) + [m for m in MODELS if m != choice["model"]]
    last = None
    for m in order:
        variants = [choice["extra"]] if m == choice["model"] and choice["extra"] is not None else FAST_VARIANTS
        for extra in variants:
            t = time.time()
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    json={"system_instruction": {"parts": [{"text": SYSTEM}]},
                          "contents": [{"role": "user", "parts": [{"text": text}]}],
                          "generationConfig": {"temperature": temperature, "responseMimeType": "application/json",
                                               **extra}},
                    timeout=30)
            except requests.exceptions.RequestException as e:
                last = f"{m}: {type(e).__name__}"
                break
            if r.status_code == 400 and extra:              # параметр thinking не підтримується → інший варіант
                continue
            if r.status_code in (404, 429, 500, 503):       # модель недоступна / перевантажена → наступна модель
                last = f"{m}: HTTP {r.status_code}"
                break
            if r.status_code in (400, 401, 403):
                raise RuntimeError("Ключ Gemini недійсний або не має доступу (HTTP %d)." % r.status_code)
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            out = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            choice["model"], choice["extra"] = m, extra
            return out, m, time.time() - t
        if choice["model"] == m:                            # запам'ятована модель перестала працювати
            choice["model"], choice["extra"] = None, None
    raise RuntimeError(f"Усі моделі Gemini зараз недоступні ({last}). Спробуйте пізніше.")


RULES = [  # базовий режим без LLM: ключові слова → категорія (за рівної кількості збігів виграє вища в списку)
    ("Облікові записи", r"парол|обліков|заблок|логін|увійти|акаунт"),
    ("Мережа", r"мереж|vpn|інтернет|пакет|комутатор|wi-?fi|dns|ping|маршрут|502|nginx|недоступн"),
    ("Обладнання", r"диск|місц[ея]|ядр[ао]|ssd|hdd|raid|принтер|монітор|блок живлен|не вмика|не завантаж|температур|вентилятор|стійк"),
    ("Доступ", r"доступ|прав[аио]? |дозвіл|папк|admin|адміністратор"),
    ("ПЗ", r"встанов|оновит|оновлен|програм|excel|docker|python|postgres|sql|crm|1с|1c|помилк"),
]


def rule_based(text):
    low = text.lower()
    scores = {c: len(re.findall(p, low)) for c, p in RULES}
    cat = max(scores, key=scores.get) if max(scores.values()) else "ПЗ"
    prio = 1 if re.search(r"вся|всі|усі|не працює|зупин|недоступн|кінець місяця|директор|не зберіга|не виконано", low) else \
        4 if re.search(r"не терміново|прошу встановити|планов|з понеділка", low) else 3
    return {"category": cat, "priority": prio, "summary": text[:80] + ("…" if len(text) > 80 else ""),
            "steps": ["Уточнити деталі у заявника", "Перевірити журнали та моніторинг відповідного сервера"]}


tab1, tab2 = st.tabs(["Розібрати інцидент", "Результати порівняння LLM (ПЗ4)"])

with tab1:
    key = get_key()
    if not key:
        with st.expander("🔑 Ключ Gemini API (безкоштовний)", expanded=True):
            st.write("Без ключа працює **базовий режим** (правила за ключовими словами). Для режиму LLM отримайте "
                     "безкоштовний ключ на https://aistudio.google.com/apikey і вставте його нижче — ключ "
                     "зберігається лише в цій сесії браузера.")
            st.text_input("GOOGLE_API_KEY", type="password", key="user_key")
        key = get_key()
    mode = "LLM (Gemini)" if key else "Базовий (правила)"
    st.write(f"Режим: **{mode}**")

    ex = st.selectbox("Приклад звернення (можна змінити текст нижче):", EXAMPLES)
    text = st.text_area("Текст звернення / опис інциденту", ex, height=110)
    temperature = st.slider("temperature (0 — стабільні відповіді, 1 — різноманітніші)", 0.0, 1.0, 0.0, 0.1,
                            disabled=not key)
    if st.button("Розібрати", type="primary") and text.strip():
        try:
            if key:
                with st.spinner("Gemini аналізує звернення…"):
                    raw, used, dt = ask_gemini(text, key, temperature)
                m = re.search(r"\{.*\}", raw, re.S)
                ans = json.loads(m.group(0)) if m else {}
                st.caption(f"Модель: {used} · {dt:.1f} с")
            else:
                ans = rule_based(text)
                st.caption("Базовий режим без LLM: категорія за ключовими словами, пріоритет за словами-маркерами терміновості.")
        except Exception as e:
            st.error(str(e))
            ans = None
        if ans:
            c1, c2 = st.columns(2)
            cat = ans.get("category", "—")
            c1.metric("Категорія", cat if cat in CATEGORIES else f"{cat} (поза переліком)")
            try:
                c2.metric("Пріоритет", PRIO.get(int(ans.get("priority")), str(ans.get("priority"))))
            except (TypeError, ValueError):
                c2.metric("Пріоритет", str(ans.get("priority")))
            st.markdown(f"**Суть проблеми:** {ans.get('summary', '—')}")
            if ans.get("steps"):
                st.markdown("**Перші кроки для адміністратора:**\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(ans["steps"], 1)))
            with st.expander("JSON-відповідь"):
                st.json(ans)
            st.info("Порада: оцінити, скільки часу займе вирішення такої заявки, можна в розділі «Прогноз часу усунення».")

with tab2:
    st.markdown("""
У практичному занятті №4 на 12 заявках служби підтримки порівнювалися локальні відкриті моделі
**Llama-3.2-1B-Instruct** і **Qwen2.5-1.5B-Instruct** (формат GGUF, llama-cpp-python, Kaggle) при temperature 0 і 1.
Метрики — точність категорії та пріоритету порівняно з розміткою експерта, частка коректного JSON, швидкість.
""")
    pz4 = pd.DataFrame([
        ["Llama-3.2-1B", 0.0, 0.167, 0.167, 0.750, 0.750, 3.44, 14.8],
        ["Llama-3.2-1B", 1.0, 0.083, 0.167, 0.333, 0.583, 3.60, 16.1],
        ["Qwen2.5-1.5B", 0.0, 0.500, 0.250, 0.417, 1.000, 3.80, 10.4],
        ["Qwen2.5-1.5B", 1.0, 0.500, 0.417, 0.500, 0.917, 3.46, 11.4],
    ], columns=["Модель", "temperature", "Точність категорії", "Точність пріоритету", "Пріоритет ±1",
                "Коректний JSON", "Сер. час, с", "Токенів/с"])
    st.dataframe(pz4, hide_index=True, width="stretch")
    st.bar_chart(pz4.assign(конфігурація=pz4["Модель"] + " T=" + pz4["temperature"].astype(str))
                 .set_index("конфігурація")[["Точність категорії", "Коректний JSON"]], stack=False, height=300)
    st.markdown("""
**Висновки (ПЗ4).** Малі локальні моделі (1–1.5 млрд параметрів) без донавчання погано визначають категорію
україномовних звернень (Llama — до 17%, Qwen — 50%), хоча Qwen майже завжди дотримується формату JSON.
Підвищення temperature не покращує якість, а робить відповіді менш стабільними. Тому на сайті використано
хмарну модель Gemini з temperature = 0 за замовчуванням, а як резерв — базовий режим за правилами.
""")
