"""Tests for the changes asked by the project guide: PDF report, pie chart, extra details, doctor search, wording."""
import io
import json
import re
from pathlib import Path

import pytest
import requests
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from src.doctors import GEOCODE_URL, NO_KEY, PLACES_URL, maps_link, search_cardiologists
from src.explain import explain
from src.extras import describe, urgent_symptoms, validate_extras
from src.predict import Bundle, predict, validate
from src.report import build_report
from tests.test_app import fill_patient, text

GOOD = dict(age=75, creatinine_phosphokinase=582, ejection_fraction=20, platelets=265000, serum_creatinine=2.5,
            serum_sodium=130, anaemia=1, diabetes=0, high_blood_pressure=1, sex=1, smoking=0)
GEO_OK = {"results": [{"lat": 18.52, "lon": 73.85, "formatted": "Pune, Maharashtra, India"}]}
PLACES_OK = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {
    "name": "Test Heart Clinic", "formatted": "Test Heart Clinic, 1 Test Road, Pune", "address_line2": "1 Test Road, Pune",
    "distance": 1234, "lat": 18.53, "lon": 73.86, "categories": ["healthcare.clinic_or_praxis.cardiology"]},
    "geometry": {"type": "Point", "coordinates": [73.86, 18.53]}}]}
NOTHING = {"type": "FeatureCollection", "features": []}


def fake_geoapify(places=PLACES_OK, hospitals=NOTHING, geo=GEO_OK, calls=None):
    """Stands in for requests.get: answers the two Geoapify calls without using the internet."""
    def fake_get(url, params=None, timeout=None):
        if calls is not None:
            calls.append((url, params))
        if url == GEOCODE_URL:
            return FakeResp(200, geo)
        return FakeResp(200, places if params["categories"].endswith("cardiology") else hospitals)
    return fake_get


class FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code, self._payload = status, payload or {}

    def json(self):
        return self._payload


def pdf_text(pdf: bytes) -> str:
    return " ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)


def make_result(bundle, extras=None, name="Test Patient", doctors=None):
    clean, _, _ = validate(GOOD, bundle.meta["ranges"])
    return {"pred": predict(bundle, clean), "explain": explain(bundle, clean), "clean": clean,
            "patient": {"name": name}, "extras": extras or {}, "doctors": doctors}


@pytest.fixture(scope="module")
def bundle():
    return Bundle()


# ---------- extra details ----------
def test_extras_valid_values_and_bmi():
    clean, errors = validate_extras(dict(weight_kg=70, height_cm=165, bp_sys=130, bp_dia=85, heart_rate=88,
                                         symptoms=["Chest pain", "Not a real symptom"], city="  Pune "))
    assert errors == [] and clean["bmi"] == 25.7 and clean["city"] == "Pune"
    assert clean["symptoms"] == ["Chest pain"] and urgent_symptoms(clean) == ["Chest pain"]
    assert ("Blood pressure", "130/85 mmHg") in describe(clean)


def test_extras_are_optional_and_checked():
    assert validate_extras({}) == ({}, [])
    assert validate_extras(dict(weight_kg=70))[1]                         # weight without height
    assert validate_extras(dict(bp_sys=120))[1]                           # one blood pressure number
    assert validate_extras(dict(bp_sys=80, bp_dia=90))[1]                 # top number must be higher
    assert validate_extras(dict(heart_rate=500))[1]                       # impossible value
    assert urgent_symptoms({"symptoms": ["Unusual tiredness"]}) == []


# ---------- PDF report ----------
def test_report_is_a_pdf_without_survival_days_or_line_graph(bundle):
    pdf = build_report(make_result(bundle), "Please talk to a doctor.")
    text_ = pdf_text(pdf)
    assert pdf.startswith(b"%PDF")
    assert "Test Patient" in text_ and "Risk group" in text_ and "Estimated to survive" in text_
    assert not re.search(r"\bdays?\b", text_, re.I), "the report must not show survival days"
    assert "Estimated survival at" not in text_ and "Time after assessment" not in text_, "no survival-over-time table"
    assert "doctor’s advice" in text_ and "not a diagnosis" in text_.lower()


def test_report_shows_extras_urgent_warning_and_doctors(bundle):
    extras, _ = validate_extras(dict(weight_kg=70, height_cm=165, symptoms=["Fainting"], city="Pune"))
    docs = [{"name": "Test Heart Clinic", "address": "1 Test Road", "kind": "Cardiology clinic", "distance_km": 1.2, "url": ""}]
    text_ = pdf_text(build_report(make_result(bundle, extras, doctors=docs), "g"))
    assert "Get medical help straight away" in text_ and "Fainting" in text_ and "25.7" in text_
    assert "Test Heart Clinic" in text_


def test_report_survives_odd_names(bundle):
    for name in ["A & B <b>bold</b>", "सानवी", "x" * 300]:
        assert build_report(make_result(bundle, name=name), "g").startswith(b"%PDF")


# ---------- doctor search (Geoapify is replaced by a fake: no real API key was available) ----------
def test_doctor_search_finds_cardiology_clinics_and_keeps_the_key_out_of_the_address(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "get", fake_geoapify(calls=calls))
    doctors, error = search_cardiologists("Pune", "secret-key")
    assert error is None and doctors[0]["name"] == "Test Heart Clinic" and doctors[0]["kind"] == "Cardiology clinic"
    assert doctors[0]["distance_km"] == 1.2 and doctors[0]["url"].startswith("https://www.google.com/maps/search/")
    (geo_url, geo_params), (places_url, places_params) = calls
    assert geo_url == GEOCODE_URL and places_url == PLACES_URL and "secret-key" not in geo_url + places_url
    assert places_params["categories"] == "healthcare.clinic_or_praxis.cardiology"
    assert places_params["filter"].startswith("circle:73.85,18.52,") and places_params["bias"] == "proximity:73.85,18.52"
    assert geo_params["text"] == "Pune" and geo_params["bias"] == "countrycode:none"      # not biased to the server's country


def test_doctor_search_falls_back_to_hospitals(monkeypatch):
    hospital = {"features": [{"properties": {"name": "City Hospital", "address_line2": "2 Main Road", "lat": 18.5, "lon": 73.8}}]}
    monkeypatch.setattr(requests, "get", fake_geoapify(places=NOTHING, hospitals=hospital))
    doctors, error = search_cardiologists("Pune", "k")
    assert error is None and doctors[0]["kind"] == "Hospital" and doctors[0]["distance_km"] is None


def test_doctor_search_handles_problems(monkeypatch):
    assert search_cardiologists("Pune", None) == ([], NO_KEY)
    assert search_cardiologists("  ", "k")[1]
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(401, {"message": "Invalid apiKey"}))
    assert "401" in search_cardiologists("Pune", "bad")[1]
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(429, {}))
    assert "daily limit" in search_cardiologists("Pune", "k")[1]
    monkeypatch.setattr(requests, "get", fake_geoapify(geo={"results": []}))
    assert "Could not find" in search_cardiologists("Nowhereville", "k")[1]
    monkeypatch.setattr(requests, "get", fake_geoapify(places=NOTHING, hospitals=NOTHING))
    assert "No cardiology clinics or hospitals" in search_cardiologists("Pune", "k")[1]

    def boom(*a, **k):
        raise requests.ConnectionError("offline https://api.geoapify.com/?apiKey=leaky")
    monkeypatch.setattr(requests, "get", boom)
    error = search_cardiologists("Pune", "k")[1]
    assert "Could not reach" in error and "leaky" not in error                 # error text never shows the key
    assert maps_link("Pune").startswith("https://www.google.com/maps/search/")


# ---------- the app ----------
@pytest.fixture
def at():
    app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=90)
    app.session_state["auth_user"] = {"email": "tester@example.com", "name": "tester@example.com", "method": "pw"}
    app.run()
    return app


def predict_in_app(at, **extras):
    at.button(key="nav_patient").click().run()
    fill_patient(at)
    for key, value in extras.items():
        (at.multiselect if key == "symptoms" else at.text_input if key == "city" else at.number_input)(key=key)
        widget = (at.multiselect if key == "symptoms" else at.text_input if key == "city" else at.number_input)(key=key)
        widget.select(value[0]) if key == "symptoms" and len(value) == 1 else widget.set_value(value)
    at.run()
    at.button(key="predict_btn").click().run()


def test_results_page_has_a_pie_chart_not_a_line_graph_and_a_pdf_button(at):
    predict_in_app(at)
    assert at.session_state["page"] == "results" and not at.exception
    charts = at.get("plotly_chart")
    assert len(charts) == 1
    assert [t["type"] for t in json.loads(charts[0].proto.spec)["data"]] == ["pie"]       # one pie, no line traces
    labels = [b.proto.label for b in at.get("download_button")]
    assert labels == ["Download report (PDF)"]


def test_extra_details_do_not_change_the_prediction(at):
    predict_in_app(at)
    plain = at.session_state["result"]["pred"]["horizons"]
    at.button(key="nav_new").click().run()
    predict_in_app(at, symptoms=["Shortness of breath"], city="Pune")
    assert at.session_state["result"]["pred"]["horizons"] == plain
    assert at.session_state["result"]["extras"]["symptoms"] == ["Shortness of breath"]


def test_non_urgent_symptom_is_explained_without_an_urgent_banner(at):
    predict_in_app(at, symptoms=["Swelling in legs or ankles"])
    assert at.session_state["page"] == "results" and not at.exception
    assert "Your symptoms" in text(at) and "Swelling in legs or ankles" in text(at)
    assert not any("Get medical help straight away</b> You reported" in m.value for m in at.markdown)


def test_symptom_notes_put_urgent_first_and_ignore_unknown():
    from src.extras import symptom_notes
    rows = symptom_notes(["Unusual tiredness", "Fainting", "Not real"])
    assert [r[0] for r in rows] == ["Fainting", "Unusual tiredness"] and rows[0][3] is True


def test_urgent_symptom_shows_warning_whatever_the_prediction(at):
    predict_in_app(at, symptoms=["Chest pain"])
    assert at.session_state["page"] == "results"
    assert any("Get medical help straight away" in m.value and "Chest pain" in m.value for m in at.markdown)


def test_doctor_search_without_a_key_offers_a_maps_link(at, monkeypatch):
    monkeypatch.delenv("GEOAPIFY_API_KEY", raising=False)
    predict_in_app(at, city="Pune")
    assert at.text_input(key="doctor_city").value == "Pune"
    at.button(key="doctor_btn").click().run()
    assert any("not switched on" in i.value for i in at.info)
    assert any("google.com/maps/search" in m.value for m in at.markdown)


def test_doctor_search_with_a_key_lists_doctors(at, monkeypatch):
    monkeypatch.setenv("GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(requests, "get", fake_geoapify())
    predict_in_app(at, city="Pune")
    at.button(key="doctor_btn").click().run()
    assert "Test Heart Clinic" in text(at) and "Open in Maps" in text(at)
    assert any("Powered by Geoapify" in c.value and "OpenStreetMap" in c.value for c in at.caption)     # required credit
    assert at.session_state["result"]["doctors"][0]["name"] == "Test Heart Clinic"


def test_the_words_research_prototype_appear_nowhere(at):
    predict_in_app(at)
    for page in ["home", "patient", "results", "explain", "history", "about"]:
        at.button(key=f"nav_{page}").click().run()
        everything = " ".join([text(at)] + [c.value for c in at.caption] + [b.proto.label for b in at.button])
        assert "prototype" not in everything.lower(), page


def test_age_outside_the_study_range_is_flagged_and_uses_the_nearest_trained_age(at):
    from src.predict import Bundle
    from src.report import build_report
    lo, hi = Bundle().meta["ranges"]["age"]
    predict_in_app(at, age=lo - 15)
    young = at.session_state["result"]
    assert young["age_note"] and "outside the" in young["age_note"] and young["clean"]["age"] == lo - 15
    assert build_report(young, "Guidance") .startswith(b"%PDF")                    # the PDF still builds and carries the notice
    at.button(key="nav_new").click().run()
    predict_in_app(at, age=lo)
    edge = at.session_state["result"]
    assert edge["age_note"] is None
    assert young["pred"]["horizons"] == edge["pred"]["horizons"]                   # the model saw the same age, so same estimate


def test_attention_list_puts_urgent_first_and_names_the_body_area():
    from src.config import FEATURES
    from src.patient_doctor import attention_html, attention_items
    clean = dict(age=75, creatinine_phosphokinase=582, ejection_fraction=20, platelets=265000, serum_creatinine=2.5,
                 serum_sodium=130, anaemia=1, diabetes=0, high_blood_pressure=1, sex=1, smoking=0)
    ex = {"values": {k: (0.58 if k == "ejection_fraction" else 0.41 if k == "serum_creatinine" else 0.05) for k in FEATURES}}
    items = attention_items(ex, clean, {"symptoms": ["Swelling in legs or ankles", "Fainting"]})
    assert items[0]["tag"] == "Urgent" and "Fainting" in items[0]["what"]
    assert (items[1]["area"], items[2]["area"]) == ("Heart (pumping strength)", "Kidneys")
    assert not any("Platelet" in i["what"] for i in items)                          # a normal result is not listed
    assert items[-1]["tag"] == "Tell your doctor"
    healthy = dict(clean, ejection_fraction=60, serum_creatinine=1.0, serum_sodium=140, creatinine_phosphokinase=100,
                   anaemia=0, high_blood_pressure=0)
    assert "None of your test results" in attention_html(attention_items(ex, healthy, {}))
