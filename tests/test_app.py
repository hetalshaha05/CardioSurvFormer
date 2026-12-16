"""Clicks through the real Streamlit app with Streamlit's AppTest. Run: python -m pytest -q tests/test_app.py"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import database as db

PAGES = {"home": "An Explainable Hybrid CatBoost-Tab Transformer Framework", "patient": "Clinical data entry", "results": "Survival prognosis",
         "explain": "What drove this prediction", "history": "Saved predictions for your account",
         "about": "About the project"}


def text(at):
    return " ".join(m.value for m in at.markdown)


@pytest.fixture
def at():
    app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=90)
    app.session_state["auth_user"] = {"email": "tester@example.com", "name": "tester@example.com", "method": "pw"}
    app.run()
    assert not app.exception
    return app


def fill_patient(at, save=False):
    at.text_input(key="name").input("Test Patient")
    at.number_input(key="age").set_value(75)
    at.selectbox(key="sex").select("Male")
    at.selectbox(key="smoking").select("No").run()
    at.button(key="next_btn").click().run()
    assert at.session_state["step"] == 1
    for k, v in dict(ejection_fraction=20, serum_sodium=130, platelets=265000, serum_creatinine=2.5,
                     creatinine_phosphokinase=582).items():
        at.number_input(key=k).set_value(v)
    at.selectbox(key="diabetes").select("No")
    at.selectbox(key="anaemia").select("Yes")
    at.selectbox(key="high_blood_pressure").select("Yes")
    if save:
        at.checkbox(key="save_history").check()
    at.run()


@pytest.mark.parametrize("page", list(PAGES))
def test_each_menu_button_opens_its_own_page(at, page):
    at.button(key=f"nav_{page}").click().run()
    assert not at.exception
    assert at.session_state["page"] == page
    assert PAGES[page] in text(at)
    others = [m for p, m in PAGES.items() if p != page and p != "home"]
    assert not any(o in text(at) for o in others if o != PAGES[page])      # no other page's heading is shown


def test_menu_buttons_work_in_any_order(at):
    for page in ["about", "patient", "history", "home", "results", "explain", "patient", "about"]:
        at.button(key=f"nav_{page}").click().run()
        assert at.session_state["page"] == page and PAGES[page] in text(at)


def test_start_prediction_button_and_home_without_methodology_button(at):
    assert "Read the methodology" not in text(at)
    at.button(key="start_btn").click().run()
    assert at.session_state["page"] == "patient" and PAGES["patient"] in text(at)


def test_new_prediction_button_opens_patient_form_on_step_one(at):
    at.button(key="nav_new").click().run()
    assert at.session_state["page"] == "patient" and at.session_state["step"] == 0


def test_results_and_explain_pages_are_empty_before_any_prediction(at):
    at.button(key="nav_results").click().run()
    assert "No prediction yet" in text(at)
    at.button(key="nav_explain").click().run()
    assert "Nothing to explain yet" in text(at)


def test_empty_form_is_rejected_and_nothing_is_filled_in(at):
    at.button(key="nav_patient").click().run()
    at.button(key="next_btn").click().run()
    assert at.session_state["step"] == 0
    assert any("Full name is required" in e.value for e in at.error)
    assert any("Age is required" in e.value for e in at.error)
    assert at.number_input(key="age").value is None


def test_bad_mobile_number_is_rejected(at):
    at.button(key="nav_patient").click().run()
    at.text_input(key="name").input("A")
    at.text_input(key="mobile").input("12345")
    at.number_input(key="age").set_value(60)
    at.selectbox(key="sex").select("Female")
    at.selectbox(key="smoking").select("No").run()
    at.button(key="next_btn").click().run()
    assert at.session_state["step"] == 0 and any("10 digits" in e.value for e in at.error)


def test_full_prediction_flow_and_values_survive_navigation(at):
    at.button(key="nav_patient").click().run()
    fill_patient(at)
    at.button(key="predict_btn").click().run()
    assert not at.exception and at.session_state["page"] == "results"
    assert at.session_state["result"]["pred"]["risk_group"] in ("Low", "Moderate", "High")
    assert "Estimated survival at 250 days" in text(at) and "Patient record used" in text(at)
    at.button(key="nav_explain").click().run()
    assert "Your results explained" in text(at)
    at.button(key="nav_patient").click().run()
    assert at.session_state["step"] == 1
    assert at.number_input(key="serum_creatinine").value == 2.5      # form values kept after leaving the page
    at.button(key="tab_0").click().run()
    assert at.number_input(key="age").value == 75 and at.text_input(key="name").value == "Test Patient"


def test_glucose_level_is_checked_for_range(at):
    at.button(key="nav_patient").click().run()
    fill_patient(at)
    at.number_input(key="glucose_value").set_value(5000).run()
    at.button(key="predict_btn").click().run()
    assert any("Glucose level must be between" in e.value for e in at.error) and at.session_state["page"] == "patient"
    at.number_input(key="glucose_value").set_value(110).run()
    at.button(key="predict_btn").click().run()
    assert at.session_state["page"] == "results"


def test_weight_and_height_must_be_given_together(at):
    at.button(key="nav_patient").click().run()
    at.text_input(key="name").set_value("Test Patient")
    at.number_input(key="age").set_value(60)
    at.selectbox(key="sex").select("Male")
    at.selectbox(key="smoking").select("No")
    at.number_input(key="weight_kg").set_value(70.0).run()
    at.button(key="next_btn").click().run()
    assert any("both weight and height" in e.value for e in at.error) and at.session_state["step"] == 0
    at.number_input(key="height_cm").set_value(170.0).run()
    at.button(key="next_btn").click().run()
    assert at.session_state["step"] == 1


def test_history_saves_only_when_asked_and_can_be_deleted(at):
    at.button(key="nav_patient").click().run()
    fill_patient(at)
    at.button(key="predict_btn").click().run()
    sid = at.session_state["session_id"]
    assert db.list_records(sid) == []                              # not saved unless the box is ticked
    at.button(key="nav_patient").click().run()
    at.button(key="tab_1").click().run()
    at.checkbox(key="save_history").check().run()
    at.button(key="predict_btn").click().run()
    try:
        assert len(db.list_records(sid)) == 1
        at.button(key="nav_history").click().run()
        assert "Test Patient" in text(at)
        at.button(key="del_btn").click().run()
        assert db.list_records(sid) == []
    finally:
        db.delete_records(sid)


# ---------- sign-in gate ----------
def _fresh_app():
    return AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=90).run()


def _delete_user(email):
    with db.connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, email TEXT)")
        con.execute("DELETE FROM users WHERE email = ?", (email,))


def test_nothing_opens_without_signing_in():
    app = _fresh_app()
    assert not app.exception
    assert not any(b.key == "nav_home" for b in app.button)          # no menu
    assert any(b.key == "google_btn" for b in app.button)            # the Google button is offered
    assert "An Explainable Hybrid CatBoost-Tab Transformer Framework" not in text(app)


def test_create_account_sign_out_and_sign_in_again():
    import uuid
    email = f"ui-{uuid.uuid4().hex[:8]}@example.com"
    try:
        app = _fresh_app()
        app.text_input(key="su_email").set_value(email)
        app.text_input(key="su_password").set_value("Secret123")
        app.text_input(key="su_password2").set_value("Secret123")
        app.get("form_submit_button")[1].click().run()
        assert not app.exception and any(b.key == "nav_home" for b in app.button), "account creation should sign the user in"
        assert app.session_state["session_id"] == "pw:" + email
        app.button(key="signout_btn").click().run()
        assert not any(b.key == "nav_home" for b in app.button), "signing out must bring back the sign-in page"
        app.text_input(key="si_email").set_value(email)
        app.text_input(key="si_password").set_value("wrong-pass1")
        app.get("form_submit_button")[0].click().run()
        assert any("Incorrect email or password" in e.value for e in app.error)
        app.text_input(key="si_email").set_value(email)
        app.text_input(key="si_password").set_value("Secret123")
        app.get("form_submit_button")[0].click().run()
        assert any(b.key == "nav_home" for b in app.button)
    finally:
        _delete_user(email)


def test_sign_out_clears_the_patient_data(at):
    at.button(key="nav_patient").click().run()
    at.text_input(key="name").set_value("Someone Else").run()
    at.button(key="signout_btn").click().run()
    assert "name" not in at.session_state or not at.session_state["name"]
