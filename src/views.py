"""All pages of the app. Each page_* function draws one page."""
import html
import os
import re
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import database as db
from .config import (ASSET_DIR, BINARY_LABELS, FIELD_INFO, GLUCOSE_TESTS, HORIZONS)
from .doctors import ATTRIBUTION, NO_KEY, maps_link, search_cardiologists
from .explain import explain
from .extras import SYMPTOMS, describe, urgent_symptoms, validate_extras
from .predict import predict, validate
from .report import build_report

ss = st.session_state

# Every input box on the Patient Information page. The key is also the model feature name where one exists.
STEP0_KEYS = ["name", "mobile", "age", "sex", "smoking", "address"]
STEP1_KEYS = ["ejection_fraction", "serum_creatinine", "serum_sodium", "creatinine_phosphokinase",
              "platelets", "anaemia", "diabetes", "high_blood_pressure", "glucose_test", "glucose_value"]
EXTRA_KEYS = ["weight_kg", "height_cm", "bp_sys", "bp_dia", "heart_rate", "symptoms", "city"]   # optional, not used by the model
FORM_KEYS = STEP0_KEYS + STEP1_KEYS + EXTRA_KEYS + ["save_history"]
TEAM = []   # e.g. ["Name 1", "Name 2", "Name 3", "Name 4"]; shown on the About page when filled in
DISCLAIMER = ("These are statistical estimates from a model trained on 299 patients. They have not been clinically "
              "validated, do not diagnose any condition, and do not replace a doctor’s advice.")


# ---------- small helpers ----------
def go_to(page):
    ss.page = page


def set_step(step):
    ss.step = step


def new_prediction():
    for k in FORM_KEYS:
        ss.pop(k, None)
    ss.pop("result", None)
    ss.step, ss.page = 0, "patient"


def band(step, title, text):
    s = f'<div class="step">{step}</div>' if step else ""
    st.markdown(f'<div class="ph">{s}<h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="t"><tr>{head}</tr>{body}</table>'


def pct(x):
    return f"{x * 100:.1f}%"


def label_of(key):
    return FIELD_INFO[key][0] if key in FIELD_INFO else BINARY_LABELS[key]


def show_value(key, v):
    if key == "sex":
        return "Male" if v == 1 else "Female"
    if key in BINARY_LABELS:
        return "Yes" if v == 1 else "No"
    return f"{v:,.2f}".rstrip("0").rstrip(".") + f" {FIELD_INFO[key][1]}"


def yes_no(key, label, hint=""):
    v = st.selectbox(label, ["No", "Yes"], index=None, placeholder="Select", key=key)
    if hint:
        st.caption(hint)
    return None if v is None else int(v == "Yes")


def num(key, bundle, step=1.0, fmt="%.0f"):
    label, unit, normal, _ = FIELD_INFO[key]
    v = st.number_input(f"{label} ({unit})", value=None, step=step, format=fmt, key=key)
    lo, hi = bundle.meta["ranges"][key]
    st.caption(f"{normal + '. ' if normal else ''}In our data: {lo:,.10g} to {hi:,.10g}")
    return v


# ---------- Home ----------
def page_home(bundle):
    with st.container(key="hero"):
        left, right = st.columns([1.1, 0.9], gap="large")
        with left:
            st.markdown(
                '<h1 class="hero-title">CardioSurvFormer</h1>'
                '<h3 class="hero-sub">An Explainable Hybrid CatBoost–TabTransformer Framework for Early Heart '
                'Failure Survival Prediction Using Clinical Records</h3>'
                '<p class="hero-text">Enter a heart-failure patient’s baseline clinical record and see how the '
                'estimated probability of survival evolves over the following months, together with an '
                'explanation of which factors drive it.</p>', unsafe_allow_html=True)
            a, b = st.columns([1, 1.6])
            a.button("Start prediction", key="start_btn", on_click=go_to, args=("patient",))
            b.button("Read the methodology", key="meth_btn", on_click=go_to, args=("about",))
        with right:
            st.image(str(ASSET_DIR / "heart.jpg"))
            m = bundle.meta
            st.markdown(f'<div class="cap">Data: UCI Heart Failure Clinical Records, {m["n_patients"]} patients, '
                        f'{m["n_events"]} deaths.</div>', unsafe_allow_html=True)
    with st.container(key="intro"):
        a, b = st.columns(2, gap="large")
        a.markdown(
            "## Why survival prediction?\n\nHeart failure affects more than 60 million people worldwide. Knowing "
            "whether a patient may die is not enough, clinicians want to know when risk is highest. Survival "
            "analysis answers this while correctly handling patients whose follow-up ended before any event "
            "(censoring).")
        b.markdown(
            "## What we set out to do\n\n"
            "1. Estimate survival probability over time from baseline clinical records, using censoring-aware "
            "survival analysis.\n2. Compare a tree model (CatBoost) with a deep model (TabTransformer), and "
            "combine them in a justified hybrid.\n3. Evaluate with C-index, Brier score and calibration under "
            "cross-validation.\n4. Explain each prediction with SHAP.")


# ---------- Patient information ----------
def collect(bundle):
    """Reads the form values from session state (None = left empty)."""
    raw = {k: ss.get(k) for k in STEP0_KEYS + STEP1_KEYS + EXTRA_KEYS}
    for k, yes in (("sex", "Male"), ("smoking", "Yes"), ("anaemia", "Yes"), ("diabetes", "Yes"),
                   ("high_blood_pressure", "Yes")):
        v = raw[k]
        raw[k] = None if v is None else int(v == yes)
    return raw


def step0_errors(raw):
    errors = []
    if not (raw["name"] or "").strip():
        errors.append("Full name is required.")
    mobile = (raw["mobile"] or "").strip()
    if mobile and not re.fullmatch(r"\d{10}", mobile):
        errors.append("Mobile number must be exactly 10 digits (or leave it empty).")
    return errors


def glucose_errors(raw):
    test, val = raw["glucose_test"], raw["glucose_value"]
    if test is None and val is None:
        return []
    if test is None:
        return ["Choose the glucose test type, or clear the glucose level."]
    unit, lo, hi = GLUCOSE_TESTS[test]
    if val is None:
        return ["Enter the glucose level, or set the test type back to empty."]
    if not lo <= val <= hi:
        return [f"{test} must be between {lo:g} and {hi:g} {unit}."]
    return []


def run_prediction(bundle, raw):
    errors = step0_errors(raw) + glucose_errors(raw)
    extras, extra_errors = validate_extras(raw)
    errors += extra_errors
    clean, model_errors, warnings = validate(raw, bundle.meta["ranges"])
    errors += model_errors
    if errors:
        return errors
    with st.spinner("Running the models and working out the explanation..."):
        pred = predict(bundle, clean)
        expl = explain(bundle, clean)
    patient = {"name": (raw["name"] or "").strip(), "mobile": (raw["mobile"] or "").strip(),
               "address": (raw["address"] or "").strip(),
               "glucose_test": raw["glucose_test"], "glucose_value": raw["glucose_value"]}
    ss.result = {"pred": pred, "explain": expl, "clean": clean, "warnings": warnings, "patient": patient, "extras": extras, "saved": False}
    ss.doctor_city = extras.get("city", "")
    if ss.get("save_history"):
        try:
            db.save_record(ss.session_id, patient, clean, pred)
            ss.result["saved"] = True
        except Exception:
            ss.result["save_error"] = True
    ss.page = "results"
    return []


def page_patient(bundle):
    band("Step 1 of 3", "Clinical data entry",
         "Fill this in from the patient’s file. There are two steps, and all 11 clinical fields are needed for the prediction.")
    with st.container(key="body"):
        main, side = st.columns([1, 0.33], gap="large")
        with main.container(key="formbox"):
            t0, t1, _ = st.columns([1, 1, 3])
            t0.button("1. Patient info", key="tab_0", on_click=set_step, args=(0,))
            t1.button("2. Heart details", key="tab_1", on_click=set_step, args=(1,))
            st.markdown(f"<style>div.st-key-tab_{ss.step} button{{color:#17252f!important;"
                        f"border-bottom-color:#25628d!important}}</style>", unsafe_allow_html=True)
            if ss.step == 0:
                st.markdown("## Patient info")
                st.caption("Name, mobile and address are only for the record. The model does not use them.")
                a, b = st.columns(2)
                a.text_input("Full name", key="name")
                b.text_input("Mobile number (10 digits, optional)", key="mobile", max_chars=10)
                with a:
                    num("age", bundle)
                with b:
                    st.selectbox("Sex", ["Female", "Male"], index=None, placeholder="Select", key="sex")
                    st.caption("Biological sex")
                with a:
                    st.selectbox("Smoking", ["No", "Yes"], index=None, placeholder="Select", key="smoking")
                    st.caption("Current smoker")
                with b:
                    st.text_area("Address (optional)", key="address", height=90)
                errors = []
                if st.button("Next: heart details", type="primary", key="next_btn"):
                    raw = collect(bundle)
                    _, e, _ = validate(raw, bundle.meta["ranges"])
                    # only the errors for the fields on this tab (the other tab is checked at Predict)
                    errors = step0_errors(raw) + [x for x in e if x.split(" ")[0] in ("Age", "Sex", "Smoking")]
                    if not errors:
                        ss.step = 1
                        st.rerun()
                for e in errors:
                    st.error(e)
            else:
                st.markdown("## Heart details")
                st.caption("Heart-related measurements and history. Values outside the range of our data are allowed but flagged.")
                a, b = st.columns(2)
                with a:
                    num("ejection_fraction", bundle)
                    num("serum_sodium", bundle)
                    num("platelets", bundle)
                    yes_no("diabetes", "Diabetes", "Diagnosed diabetes")
                with b:
                    num("serum_creatinine", bundle, step=0.1, fmt="%.2f")
                    num("creatinine_phosphokinase", bundle)
                    yes_no("anaemia", "Anaemia", "Low red blood cells or haemoglobin")
                    yes_no("high_blood_pressure", "High blood pressure", "Diagnosed hypertension")
                with a:
                    st.selectbox("Blood glucose test (optional)", list(GLUCOSE_TESTS), index=None,
                                 placeholder="Not available", key="glucose_test")
                with b:
                    t = ss.get("glucose_test")
                    unit = GLUCOSE_TESTS[t][0] if t else "pick a test first"
                    st.number_input(f"Glucose level ({unit})", value=None, step=0.1, format="%.1f", key="glucose_value")
                st.caption("Glucose is only recorded. The prediction model does not use it.")
                with st.expander("More details for your report and doctor suggestions (optional)"):
                    st.caption("The prediction model does not use these answers. It was trained on the 11 fields above only, so "
                               "extra answers cannot change the estimate. They appear in the report, symptoms trigger the "
                               "urgent-care warning, and the city is used to suggest doctors.")
                    x, y = st.columns(2)
                    with x:
                        st.number_input("Weight (kg)", value=None, step=0.5, format="%.1f", key="weight_kg")
                        st.number_input("Systolic blood pressure, top number (mmHg)", value=None, step=1.0, format="%.0f", key="bp_sys")
                        st.number_input("Resting heart rate (beats/min)", value=None, step=1.0, format="%.0f", key="heart_rate")
                    with y:
                        st.number_input("Height (cm)", value=None, step=1.0, format="%.0f", key="height_cm")
                        st.number_input("Diastolic blood pressure, bottom number (mmHg)", value=None, step=1.0, format="%.0f", key="bp_dia")
                        st.text_input("City or area (to find cardiologists)", key="city", max_chars=80)
                    st.multiselect("Symptoms you have right now", SYMPTOMS, key="symptoms")
                    st.caption("If you have chest pain, severe difficulty breathing or fainting, get medical help straight away.")
                st.checkbox("Save this record to History (name, mobile and address are included if filled in)",
                            key="save_history")
                c1, c2, _ = st.columns([1, 1.4, 3])
                c1.button("Back", key="back_btn", on_click=set_step, args=(0,))
                if c2.button("Predict survival", type="primary", key="predict_btn"):
                    errors = run_prediction(bundle, collect(bundle))
                    if errors:
                        for e in errors:
                            st.error(e)
                    else:
                        st.rerun()
        with side.container(key="sidebox"):
            st.markdown("### Before you predict")
            st.caption("The CatBoost and TabTransformer models each give a survival curve, which are then combined. "
                       "SHAP shows which values mattered.")
            st.caption("Follow-up time is not an input. Estimates are statistical and are not a diagnosis.")


# ---------- Results ----------
GUIDANCE = {
    "High": "The model places this record in the highest-risk third of the training cohort. Please talk to a "
            "doctor soon about these results and about follow-up.",
    "Moderate": "The model places this record in the middle third of the training cohort. Please go over the "
                "results with a doctor and keep up regular follow-up.",
    "Low": "The model places this record in the lowest-risk third of the training cohort. That is not the same "
           "as having no heart disease, so keep up regular check-ups.",
}


def top_factors(expl):
    ups = sorted(((v, k) for k, v in expl["values"].items() if v > 0), reverse=True)[:2]
    return [label_of(k) for _, k in ups]


def api_key():
    """Geoapify key from Streamlit secrets or an environment variable. It is never stored in the code."""
    try:
        key = st.secrets.get("GEOAPIFY_API_KEY")
    except Exception:            # no secrets file on this computer
        key = None
    return key or os.environ.get("GEOAPIFY_API_KEY")


def doctor_section(res, p):
    with st.container(key="doctorbox"):
        st.markdown("## Find a cardiologist near you")
        if p["risk_group"] == "High" or urgent_symptoms(res.get("extras", {})):
            st.markdown("Because of this result, it is a good idea to book a visit with a cardiologist soon.")
        st.caption("Results come from OpenStreetMap map data, so some clinics may be missing. They are not recommendations: "
                   "please check a doctor’s qualifications and book through the clinic.")
        city = st.text_input("City or area (add the state or country if you can)", key="doctor_city")
        if st.button("Find cardiologists", key="doctor_btn"):
            with st.spinner("Searching..."):
                res["doctors"], res["doctor_error"] = search_cardiologists(city, api_key())
            res["doctor_place"] = city.strip()
        error, place = res.get("doctor_error"), res.get("doctor_place") or city.strip()
        doctors = res.get("doctors") or []
        if error == NO_KEY:
            st.info("Doctor search is not switched on for this site yet.")
        elif error:
            st.error(error)
        if doctors and all(d["kind"] == "Hospital" for d in doctors):
            st.caption("No cardiology clinics are listed in the map data near this place, so these are the nearest hospitals.")
        for d in doctors:
            line = [d["kind"]] + ([f"{d['distance_km']} km away"] if d.get("distance_km") is not None else [])
            if d["address"]:
                line.append(html.escape(d["address"]))
            link = f"  \n[Open in Maps]({d['url']})" if str(d.get("url", "")).startswith("https://") else ""
            st.markdown(f"**{html.escape(d['name'])}**  \n{' · '.join(line)}{link}")
        if place and (error or doctors):
            st.markdown(f"[Search for cardiologists near {place} on Google Maps]({maps_link(place)})")
        st.caption(ATTRIBUTION)


def page_results(bundle):
    band("Step 2 of 3", "Survival prognosis",
         "Estimated by the hybrid CatBoost and TabTransformer survival ensemble trained on the UCI heart failure cohort.")
    res = ss.get("result")
    with st.container(key="body"):
        if not res:
            st.markdown('<div class="empty"><b>No prediction yet.</b> Fill in the patient form and press '
                        'Predict survival.</div>', unsafe_allow_html=True)
            st.button("Go to the patient form", on_click=go_to, args=("patient",), key="to_patient")
            return
        p, h = res["pred"], res["pred"]["horizons"]
        c1, c2, c3, _ = st.columns([1, 1.2, 1.6, 3])
        c1.button("Edit inputs", on_click=go_to, args=("patient",), key="edit_btn")
        c2.button("Why this result?", on_click=go_to, args=("explain",), key="why_btn", type="primary")
        try:
            c3.download_button("Download report (PDF)", data=build_report(res, GUIDANCE[p["risk_group"]]),
                               file_name=f"CardioSurvFormer_report_{datetime.now():%Y%m%d}.pdf", mime="application/pdf",
                               key="dl_btn", on_click="ignore")
        except Exception:
            c3.error("The report could not be created.")
        for w in res["warnings"]:
            st.warning(w)
        if res.get("saved"):
            st.success("Saved to History for this browser session.")
        if res.get("save_error"):
            st.error("The record could not be saved to History.")
        urgent = urgent_symptoms(res.get("extras", {}))
        if urgent:
            st.markdown('<div class="urgent"><b>Get medical help straight away.</b> You reported: ' + html.escape(", ".join(urgent))
                        + ". These symptoms need urgent care whatever the estimate below says.</div>", unsafe_allow_html=True)
        a, b = st.columns([1, 2.1], gap="large")
        with a:
            s250 = h["hybrid"][250]
            st.markdown(
                f'<div class="box"><div class="lab">Estimated survival at 250 days</div>'
                f'<div class="big">{pct(s250)}</div><div class="mut">Hybrid ensemble · estimated mortality {pct(1 - s250)}</div>'
                f'<p style="margin:10px 0"><span class="pill {p["risk_group"]}">{p["risk_group"]} risk group</span></p>'
                f'<div class="mut">Relative hazard: <b>{p["relative_hazard"]:.2f}×</b> · log-hazard score: '
                f'<b>{p["log_hazard"]:.3f}</b></div>'
                f'<p class="mut" style="margin-top:10px">Risk group = which third of the training cohort this record falls in, '
                f'by predicted hazard. Among the {p["group_info"]["n"]} training patients in that group, observed mortality '
                f'by 250 days was {pct(p["group_info"]["observed_mortality_250d"])}.</p></div>', unsafe_allow_html=True)
        with b:
            rows = [[f"{d} days", pct(h["hybrid"][d]), pct(h["catboost"][d]), pct(h["tabtransformer"][d])] for d in HORIZONS]
            st.markdown('<div class="box"><h2>Estimated survival</h2><p class="mut">Probability of being alive at each time point.</p>'
                        + table(["Time after assessment", "Hybrid", "CatBoost", "TabTransformer"], rows) + "</div>",
                        unsafe_allow_html=True)
        survive = h["hybrid"][250]
        fig = go.Figure(go.Pie(labels=["Estimated to survive", "Estimated death"], values=[survive, 1 - survive], hole=0.45,
                               sort=False, direction="clockwise", textinfo="label+percent", textposition="outside", textfont=dict(size=15),
                               marker=dict(colors=["#25628d", "#c8423b"], line=dict(color="#fff", width=2))))
        fig.update_layout(height=360, margin=dict(l=120, r=120, t=30, b=30), paper_bgcolor="#fff", showlegend=False,
                          font=dict(family="Source Sans 3"))
        with st.container(key="curvebox"):
            st.markdown("## Estimated outcome")
            st.caption("Chance of survival compared with chance of death over the follow-up period of the study the model was "
                       "trained on (roughly the first eight months after assessment).")
            st.plotly_chart(fig, width="stretch")
        a, b = st.columns([1.5, 1], gap="large")
        factors = top_factors(res["explain"])
        factor_text = (f"The factors that pushed the estimated risk up the most were {' and '.join(f.lower() for f in factors)}. "
                       "See the Explainable AI page for the full breakdown." if factors else
                       "No single factor pushed the estimated risk up. See the Explainable AI page for the breakdown.")
        a.markdown(
            f'<div class="box"><h2>What does this mean?</h2><ul style="color:#566878">'
            f'<li>The model estimates that about {h["hybrid"][90] * 100:.0f} out of 100 patients with a record like this would be alive '
            f'at 90 days, and about {h["hybrid"][250] * 100:.0f} out of 100 at 250 days.</li>'
            f'<li>The estimated hazard is {p["relative_hazard"]:.2f}× that of an average patient in the training cohort, which '
            f'places this record in the {p["risk_group"].lower()}-risk third.</li><li>{factor_text}</li>'
            f'<li>These are statistical estimates from a small research dataset. They describe groups of similar patients, '
            f'not a certain outcome for one person.</li></ul></div>', unsafe_allow_html=True)
        rec = "".join(f'<tr><td>{label_of(k)}</td><td><b>{show_value(k, v)}</b></td></tr>' for k, v in res["clean"].items())
        more = describe(res.get("extras", {}))
        rec += "".join(f"<tr><td>{l}</td><td><b>{html.escape(t)}</b></td></tr>" for l, t in more)
        note = " Weight, blood pressure, heart rate, symptoms and city were not used by the model." if more else ""
        b.markdown(f'<div class="box"><h2>Patient record used</h2><p class="mut">Kept only in this browser tab unless you chose to save it.{note}</p>'
                   f'<table class="t">{rec}</table></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="box"><h2>Next steps</h2><p>{GUIDANCE[p["risk_group"]]} General information only: it does not '
            f'change the model’s result and is not medical advice. Healthy habits such as balanced food, suitable activity and '
            f'not smoking support care but do not replace treatment.</p>'
            f'<div class="urgent"><b>Get medical help straight away</b> for chest pain, severe difficulty breathing, fainting or '
            f'other sudden serious symptoms. This tool cannot detect emergencies.</div></div>', unsafe_allow_html=True)
        doctor_section(res, p)


# ---------- Explainable AI ----------
def page_explain(bundle):
    band("Step 3 of 3", "What drove this prediction", "SHAP values worked out for the patient you entered.")
    res = ss.get("result")
    with st.container(key="body"):
        if not res:
            st.markdown('<div class="empty"><b>Nothing to explain yet.</b> Run a prediction first.</div>', unsafe_allow_html=True)
            st.button("Go to the patient form", on_click=go_to, args=("patient",), key="to_patient2")
            return
        ex, clean = res["explain"], res["clean"]
        items = sorted(ex["values"].items(), key=lambda kv: abs(kv[1]))
        fig = go.Figure(go.Bar(
            x=[v for _, v in items], y=[f"{label_of(k)} = {show_value(k, clean[k])}" for k, _ in items], orientation="h",
            marker_color=["#c8423b" if v > 0 else "#25628d" for _, v in items]))
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff",
                          xaxis=dict(title="Effect on the hybrid log-hazard score (right = higher risk)", gridcolor="#eef2f5", zeroline=True),
                          yaxis=dict(automargin=True),
                          font=dict(family="Source Sans 3"))
        with st.container(key="explainbox"):
            st.markdown("## Feature contributions")
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Average score of the 25 background patients: {ex['base']:.3f}. This patient’s score: "
                       f"{ex['prediction']:.3f}. The bars add up exactly to the difference.")
        st.markdown(
            '<div class="box"><h2>How to read this</h2><ul style="color:#566878">'
            '<li>Red bars pushed this patient’s estimated risk up, blue bars pushed it down, compared with the background patients.</li>'
            '<li>These are SHAP values for the hybrid model’s score. They show how the <b>model</b> reached its answer.</li>'
            '<li>They do not show what causes survival or death, and they do not show what would happen if a value were changed.</li>'
            '<li>The background is 25 real training patients, so the values depend a little on that choice.</li></ul></div>',
            unsafe_allow_html=True)


# ---------- History ----------
def page_history(bundle):
    band("", "History", "Saved predictions for this browser session.")
    with st.container(key="body"):
        try:
            rows = db.list_records(ss.session_id)
        except Exception:
            st.error("The history database could not be opened.")
            return
        if not rows:
            st.markdown('<div class="empty"><b>Nothing saved yet.</b> Tick “Save this record to History” before you press Predict survival.</div>',
                        unsafe_allow_html=True)
        else:
            import json
            data = []
            for r in rows:
                res = json.loads(r["result_json"])
                g = f'{r["glucose_test"]}: {r["glucose_value"]:g}' if r["glucose_test"] else ""
                data.append([r["created_at"].replace("T", " ")[:16], html.escape(r["patient_name"] or "-"), res["risk_group"],
                             pct(res["survival"]["hybrid"]["250"]), g or "-"])
            st.markdown('<div class="box">' + table(["Saved (UTC)", "Patient", "Risk group", "Hybrid survival at 250 days", "Glucose"], data) + "</div>",
                        unsafe_allow_html=True)
            if st.button("Delete my saved records", key="del_btn"):
                db.delete_records(ss.session_id)
                st.rerun()
        st.caption("History is tied to this browser session, not to a login, so it is not secure account storage. "
                   "On Streamlit Community Cloud it is also cleared whenever the app restarts.")


# ---------- About ----------
def metric_cell(summary, name, key):
    v = summary[name][key]
    return f'{v["mean"]:.3f} ± {v["sd"]:.3f}' if key in ("c_index", "ibs") else f'{v["mean"]:.3f}'


def page_about(bundle):
    band("", "About the project", "")
    m = bundle.metrics
    with st.container(key="body"):
        hc = m.get("summary", {}).get("hybrid", {}).get("c_index")
        c_text = f" In nested 5-fold cross-validation the hybrid reached a concordance index of {hc['mean']:.3f} ± {hc['sd']:.3f}." if hc else ""
        st.markdown(
            '<div class="box"><h2>Abstract</h2><p>CardioSurvFormer estimates how the chance of survival changes after assessment for '
            'people with heart failure, using 11 routine clinical values. It is trained on the UCI Heart Failure Clinical Records '
            'dataset (299 patients, 96 deaths). A CatBoost model and a TabTransformer, both trained with a Cox survival objective, '
            'are combined into a hybrid, and each prediction is explained with SHAP values.' + c_text +
            ' With only 299 patients and no external validation, the estimates are indicative and have not been clinically '
            'validated.</p></div>', unsafe_allow_html=True)
        if "summary" in m:
            s, cal = m["summary"], m["calibration_180d"]
            names = [("catboost", "CatBoost (Cox)"), ("tabtransformer", "TabTransformer (Cox)"), ("hybrid", "CardioSurvFormer hybrid")]
            rows = [[label] + [metric_cell(s, n, k) for k in ["c_index", "brier_30", "brier_90", "brier_180", "brier_250", "ibs"]]
                    + [f'{cal[n]["ece_180d"]:.3f}'] for n, label in names]
            w = m["final_stack_weights"]
            st.markdown(
                '<div class="box"><h2>Model evaluation</h2><p class="mut">Nested 5-fold cross-validation, run on '
                f'{m["created_utc"][:10]}. C-index and IBS are mean ± SD over the 5 outer folds; higher C-index and lower Brier, IBS '
                'and ECE are better. ECE uses predictions pooled over all outer test folds.</p>'
                + table(["Model", "C-index", "Brier 30d", "Brier 90d", "Brier 180d", "Brier 250d", "IBS", "ECE @180d"], rows)
                + f'<p class="mut" style="margin-top:12px">Hybrid weights (Cox stacking on standardised log-hazard scores): '
                  f'CatBoost {w["catboost"]:.3f}, TabTransformer {w["tabtransformer"]:.3f}. The folds vary a lot with only 299 patients, '
                  'so differences between the three models are smaller than the fold-to-fold spread and none can be called '
                  'clearly better.</p></div>', unsafe_allow_html=True)
        else:
            st.warning("No evaluation results found. Run `python -m src.train` to create models/metrics.json.")
        st.markdown(
            '<div class="box"><h2>Method in short</h2><p>CatBoost is trained with its Cox objective and the TabTransformer with a Cox '
            'partial-likelihood loss. Both give a log-hazard score. The hybrid is a Cox model fitted on the two standardised, '
            'out-of-fold scores, which keeps survival curves valid (between 0 and 1 and never rising). Survival curves come from a '
            'Breslow baseline hazard. Follow-up time is never used as an input.</p></div>'
            '<div class="box"><h2>Dataset and limits</h2><p>Heart Failure Clinical Records, UCI Machine Learning Repository '
            '(Chicco and Jurman, 2020, DOI 10.24432/C5Z89R, CC BY 4.0): 299 patients, 96 deaths, follow-up 4 to 285 days. '
            'The dataset is small, comes from one place, and has no external validation. The TabTransformer’s training length was chosen '
            'on inner validation folds of one training split. Risk groups are thirds of the training cohort, not clinical cut-offs. '
            'No pretrained model was used: no pretrained heart-failure survival model was verified for this project.</p></div>',
            unsafe_allow_html=True)
        if TEAM:
            st.markdown('<div class="box"><h2>Team</h2><p>' + ", ".join(TEAM) + "</p></div>", unsafe_allow_html=True)
        st.markdown(f'<div class="empty">{DISCLAIMER}</div>', unsafe_allow_html=True)


VIEWS = {"home": page_home, "patient": page_patient, "results": page_results,
         "explain": page_explain, "history": page_history, "about": page_about}
