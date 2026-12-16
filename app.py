"""CardioSurvFormer: Streamlit entry point.  Run with:  streamlit run app.py

Navigation uses ONE source of truth, st.session_state.page. Every menu button sets that value with an
on_click callback and the page to draw is looked up from it, so a click can only open its own page."""
import streamlit as st

from src import auth, views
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
for key in views.FORM_KEYS:          # Streamlit forgets widget values when the widget is off screen; this keeps them
    if key in ss:
        ss[key] = ss[key]

css = (ASSET_DIR / "style.css").read_text()
active = f".st-key-nav_{ss.page} button{{color:#fff !important;border-bottom-color:#fff !important}}"
st.markdown(f"<style>{css}{active}</style>", unsafe_allow_html=True)

user = auth.current_user()           # nobody gets past this point without signing in
if user is None:
    auth.login_page()
    st.stop()
ss.session_id = auth.account_id(user)   # History records belong to the signed-in account

with st.container(key="topnav"):
    cols = st.columns([2.5, 0.8, 1.7, 1.6, 1.4, 0.9, 1.35, 1.35])
    cols[0].markdown('<div class="brand"><svg class="logo" width="38" height="38" viewBox="0 0 38 38" role="img" aria-label="CardioSurvFormer logo"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff6a5f"/><stop offset="1" stop-color="#c8423b"/></linearGradient></defs><rect width="38" height="38" rx="11" fill="url(#lg)"/><path d="M19 30.5 8.6 20.4a6.3 6.3 0 0 1 8.9-8.9l1.5 1.5 1.5-1.5a6.3 6.3 0 0 1 8.9 8.9z" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="1.6" stroke-linejoin="round"/><polyline points="5,19.5 13,19.5 16,13 20,25.5 23,17 25,19.5 33,19.5" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg> CardioSurvFormer</div>', unsafe_allow_html=True)
    for col, (page, label) in zip(cols[1:7], PAGES):
        col.button(label, key=f"nav_{page}", on_click=views.go_to, args=(page,))
    cols[7].button("New prediction", key="nav_new", on_click=views.new_prediction)
auth.account_bar()

try:
    bundle = get_bundle()
except Exception as err:
    st.error("The trained model files could not be loaded. Run `python -m src.train` first.")
    st.caption(f"Details: {err}")
    st.stop()

views.VIEWS[ss.page](bundle)
st.markdown(f'<div class="ft">{views.DISCLAIMER}</div>', unsafe_allow_html=True)
