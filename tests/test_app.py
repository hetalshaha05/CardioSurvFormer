"""Clicks through the real Streamlit app with Streamlit's AppTest. Run: python -m pytest -q tests/test_app.py"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import database as db

PAGES = {"home": "Why survival prediction?", "patient": "Clinical data entry", "results": "Survival prognosis",
         "explain": "What drove this prediction", "history": "Saved predictions for this browser session",
         "about": "About the project"}


def text(at):
    return " ".join(m.value for m in at.markdown)


@pytest.fixture
def at():
    app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=90)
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


def test_start_prediction_and_methodology_buttons(at):
    at.button(key="start_btn").click().run()
    assert at.session_state["page"] == "patient" and PAGES["patient"] in text(at)
    at.button(key="nav_home").click().run()
    at.button(key="meth_btn").click().run()
    assert at.session_state["page"] == "about"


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
    assert "Feature contributions" in text(at)
    at.button(key="nav_patient").click().run()
    assert at.session_state["step"] == 1
    assert at.number_input(key="serum_creatinine").value == 2.5      # form values kept after leaving the page
    at.button(key="tab_0").click().run()
    assert at.number_input(key="age").value == 75 and at.text_input(key="name").value == "Test Patient"


def test_glucose_level_needs_a_test_type(at):
    at.button(key="nav_patient").click().run()
    fill_patient(at)
    at.number_input(key="glucose_value").set_value(110).run()
    at.button(key="predict_btn").click().run()
    assert any("glucose test type" in e.value for e in at.error) and at.session_state["page"] == "patient"
    at.selectbox(key="glucose_test").select("Fasting plasma glucose").run()
    at.button(key="predict_btn").click().run()
    assert at.session_state["page"] == "results"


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
