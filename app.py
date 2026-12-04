"""CardioSurvFormer: Streamlit entry point.  Run with:  streamlit run app.py

Navigation uses ONE source of truth, st.session_state.page. Every menu button sets that value with an
on_click callback and the page to draw is looked up from it, so a click can only open its own page."""
import uuid

import streamlit as st

from src import views
from src.config import ASSET_DIR
from src.predict import Bundle

st.set_page_config(page_title="CardioSurvFormer", page_icon="🫀", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource
def get_bundle():
    return Bundle()


PAGES = [("home", "Home"), ("patient", "Patient Information"), ("results", "Prediction Results"),
         ("explain", "Explainable AI"), ("history", "History"), ("about", "About Project")]
ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("step", 0)
ss.setdefault("session_id", uuid.uuid4().hex)
for key in views.FORM_KEYS:          # Streamlit forgets widget values when the widget is off screen; this keeps them
    if key in ss:
        ss[key] = ss[key]

css = (ASSET_DIR / "style.css").read_text()
active = f".st-key-nav_{ss.page} button{{color:#fff !important;border-bottom-color:#fff !important}}"
st.markdown(f"<style>{css}{active}</style>", unsafe_allow_html=True)

with st.container(key="topnav"):
    cols = st.columns([2.5, 0.8, 1.7, 1.6, 1.4, 0.9, 1.35, 1.35])
    cols[0].markdown('<div class="brand"><span style="color:#d9524a">♥</span> CardioSurvFormer '
                     '<small>research prototype</small></div>', unsafe_allow_html=True)
    for col, (page, label) in zip(cols[1:7], PAGES):
        col.button(label, key=f"nav_{page}", on_click=views.go_to, args=(page,))
    cols[7].button("New prediction", key="nav_new", on_click=views.new_prediction)

try:
    bundle = get_bundle()
except Exception as err:
    st.error("The trained model files could not be loaded. Run `python -m src.train` first.")
    st.caption(f"Details: {err}")
    st.stop()

views.VIEWS[ss.page](bundle)
st.markdown(f'<div class="ft">{views.DISCLAIMER}</div>', unsafe_allow_html=True)
