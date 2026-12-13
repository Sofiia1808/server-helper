import random

import streamlit as st

st.set_page_config(page_title="Помічник адміністратора серверів", page_icon="🎄", layout="wide")


def festive_style():
    """Новорічне оформлення: гірлянда вгорі, сніг, що падає, зимові кольори бічної панелі."""
    rnd = random.Random(2027)
    flakes = "".join(
        f'<div class="flake" style="left:{rnd.uniform(0, 100):.1f}vw;font-size:{rnd.uniform(0.6, 1.4):.2f}rem;'
        f'animation-duration:{rnd.uniform(9, 22):.1f}s,{rnd.uniform(3, 6):.1f}s;'
        f'animation-delay:-{rnd.uniform(0, 22):.1f}s,-{rnd.uniform(0, 6):.1f}s;opacity:{rnd.uniform(0.35, 0.85):.2f}">'
        f'{rnd.choice("❄❅❆•")}</div>'
        for _ in range(40))
    bulbs = "".join(f'<span class="bulb b{i % 4}" style="animation-delay:{(i % 7) * 0.3:.1f}s"></span>' for i in range(60))
    st.markdown(f"""
<style>
/* гірлянда вгорі сторінки */
.garland {{position:fixed; top:0; left:0; right:0; height:22px; z-index:999991; pointer-events:none;
  display:flex; justify-content:space-around; align-items:flex-start;
  background:linear-gradient(#1b5e20, #1b5e20) top/100% 3px no-repeat;}}
.bulb {{width:10px; height:15px; margin-top:3px; border-radius:50% 50% 45% 45%;
  animation:twinkle 1.6s ease-in-out infinite alternate;}}
.b0 {{background:#e53935; box-shadow:0 0 8px #e53935;}} .b1 {{background:#fdd835; box-shadow:0 0 8px #fdd835;}}
.b2 {{background:#43a047; box-shadow:0 0 8px #43a047;}} .b3 {{background:#1e88e5; box-shadow:0 0 8px #1e88e5;}}
@keyframes twinkle {{from {{opacity:1;}} to {{opacity:.35;}}}}
/* сніг */
.snow {{position:fixed; inset:0; z-index:999990; pointer-events:none; overflow:hidden;}}
.flake {{position:absolute; top:-2rem; color:#9cc9ee; animation-name:fall, sway;
  animation-timing-function:linear, ease-in-out; animation-iteration-count:infinite, infinite;
  animation-direction:normal, alternate;}}
@keyframes fall {{to {{transform:translateY(110vh);}}}}
@keyframes sway {{from {{margin-left:-15px;}} to {{margin-left:15px;}}}}
/* бічна панель — ялинково-зелена */
[data-testid="stSidebar"] {{background:linear-gradient(180deg, #0f3d2e 0%, #14532d 60%, #1b5e20 100%);}}
[data-testid="stSidebar"] * {{color:#f1f8f4 !important;}}
[data-testid="stSidebarNav"] a:hover, [data-testid="stSidebarNav"] a[aria-current="page"] {{background:rgba(255,255,255,.14) !important;}}
/* заголовки й картки */
h1 {{color:#b71c1c !important;}}
h2, h3 {{color:#14532d !important;}}
[data-testid="stVerticalBlockBorderWrapper"] {{border-color:#c8a951 !important;}}
.stTabs [aria-selected="true"] {{color:#b71c1c !important;}}
.block-container {{padding-top:3rem;}}
</style>
<div class="garland">{bulbs}</div>
<div class="snow">{flakes}</div>
""", unsafe_allow_html=True)


festive_style()

pages = [
    st.Page("views/home.py", title="Головна", icon="🎄", default=True),
    st.Page("views/state.py", title="Діагностика стану сервера", icon="🩺"),
    st.Page("views/profiles.py", title="Профілі навантаження", icon="📈"),
    st.Page("views/resolution.py", title="Прогноз часу усунення", icon="⏱️"),
    st.Page("views/llm.py", title="LLM-асистент інцидентів", icon="🤖"),
]
st.navigation(pages).run()
