"""All pages of the app. Each page_* function draws one page."""
import html
import os
import re
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from . import database as db
from .config import (ASSET_DIR, BINARY_LABELS, FIELD_INFO, GLUCOSE_TESTS)
from .doctors import ATTRIBUTION, NO_KEY, maps_link, search_cardiologists
from .explain import explain
from .patient_doctor import render_enhanced
from .extras import SYMPTOMS, describe, symptom_notes, urgent_symptoms, validate_extras
from .predict import predict, validate
from .report import build_report

ss = st.session_state

# Every input box on the Patient Information page. The key is also the model feature name where one exists.
STEP0_KEYS = ["name", "mobile", "age", "sex", "smoking", "address"]
STEP1_KEYS = ["ejection_fraction", "serum_creatinine", "serum_sodium", "creatinine_phosphokinase",
              "platelets", "anaemia", "diabetes", "high_blood_pressure", "glucose_value"]
EXTRA_KEYS = ["weight_kg", "height_cm", "symptoms", "city"]   # optional, not used by the model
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


STATUS_KEYS = ["ejection_fraction", "serum_creatinine", "serum_sodium", "creatinine_phosphokinase", "platelets",
               "anaemia", "diabetes", "high_blood_pressure", "smoking"]


def status_word(key, v):
    from .patient_doctor import plain
    level, _ = plain(key, v)
    if key in BINARY_LABELS:
        return "Present" if v == 1 else "Not present"
    return "Within usual range" if level == "ok" else "Needs attention"


def status_html(key, v):
    word = status_word(key, v)
    cls = "st-bad" if word == "Needs attention" else ("st-ok" if word == "Within usual range" else "")
    return f'<span class="{cls}">{word}</span>'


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
    more = " Other adult ages are accepted, but the estimate is then only a rough guide." if key == "age" else ""
    st.caption(f"{normal + '. ' if normal else ''}In our data: {lo:,.10g} to {hi:,.10g}.{more}")
    return v


# ---------- Home ----------
def page_home(bundle):
    with st.container(key="hero"):
        left, right = st.columns([1.1, 0.9], gap="large")
        with left:
            st.markdown(
                '<h1 class="hero-title">CardioSurvFormer</h1>'
                '<h3 class="hero-sub">An Explainable Hybrid CatBoost-Tab Transformer Framework for Early Heart Failure '
                'Survival Prediction Using Clinical Records</h3>'
                '<p class="hero-text">Enter a heart-failure patient\'s baseline clinical record to inspect estimated survival '
                'probability over the study follow-up period, exact SHAP factor contributions, and nearby cardiology care options</p>',
                unsafe_allow_html=True)
            st.button("Start prediction  →", key="start_btn", on_click=go_to, args=("patient",), icon=":material/favorite:")
        with right:
            with st.container(key="heartbox"):
                st.image(str(ASSET_DIR / "heart_beat.jpg"))


# ---------- Patient information ----------
def collect(bundle):
    """Reads the form values from session state (None = left empty)."""
    raw = {k: ss.get(k) for k in STEP0_KEYS + STEP1_KEYS + EXTRA_KEYS}
    for k, yes in (("sex", "Male"), ("smoking", "Yes"), ("anaemia", "Yes"), ("diabetes", "Yes"),
                   ("high_blood_pressure", "Yes")):
        v = raw[k]
        raw[k] = None if v is None else int(v == yes)
    raw["glucose_test"] = "Blood glucose" if raw.get("glucose_value") is not None else None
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
    val = raw.get("glucose_value")
    if val is None:
        return []
    unit, lo, hi = GLUCOSE_TESTS["Blood glucose"]
    if not lo <= val <= hi:
        return [f"Glucose level must be between {lo:g} and {hi:g} {unit}."]
    return []


def age_notice(entered, used, lo, hi):
    return (f"Your age ({entered:g} years) is outside the {lo:g} to {hi:g} years of the patients this tool learned from. "
            f"The estimate was worked out as if the age were {used:g}, so use it only as a rough guide. The health status "
            "table, the areas that need attention and the symptom advice do not depend on this and still apply. A reliable "
            "estimate for this age needs the tool to be retrained with patient data that includes it.")


def run_prediction(bundle, raw):
    errors = step0_errors(raw) + glucose_errors(raw)
    extras, extra_errors = validate_extras(raw)
    errors += extra_errors
    clean, model_errors, warnings = validate(raw, bundle.meta["ranges"])
    errors += model_errors
    if errors:
        return errors
    lo, hi = bundle.meta["ranges"]["age"]
    model_clean = dict(clean, age=min(max(clean["age"], lo), hi))   # the models never see an age they were not trained on
    age_note = age_notice(clean["age"], model_clean["age"], lo, hi) if model_clean["age"] != clean["age"] else None
    with st.spinner("Running the models and working out the explanation..."):
        pred = predict(bundle, model_clean)
        expl = explain(bundle, model_clean)
    if age_note:
        warnings = [w for w in warnings if not w.startswith("Age (")]
    patient = {"name": (raw["name"] or "").strip(), "mobile": (raw["mobile"] or "").strip(),
               "address": (raw["address"] or "").strip(),
               "glucose_test": raw["glucose_test"], "glucose_value": raw["glucose_value"]}
    ss.result = {"pred": pred, "explain": expl, "clean": clean, "warnings": warnings, "patient": patient, "extras": extras, "saved": False,
                "age_note": age_note}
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
            t0.button("1. Patient information", key="tab_0", on_click=set_step, args=(0,))
            t1.button("2. Heart details", key="tab_1", on_click=set_step, args=(1,))
            st.markdown(f"<style>div.st-key-tab_{ss.step} button{{color:#005A8D!important;"
                        f"border-bottom-color:#005A8D!important}}</style>", unsafe_allow_html=True)
            if ss.step == 0:
                st.markdown("## Patient information")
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
                    st.number_input("Weight (kg)", value=None, step=0.1, format="%.1f", key="weight_kg")
                    st.caption("Optional. Allowed 20 to 300 kg")
                with b:
                    st.number_input("Height (cm)", value=None, step=1.0, format="%.0f", key="height_cm")
                    st.caption("Optional. Allowed 100 to 230 cm")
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
                    _, body_errors = validate_extras(raw)
                    errors = step0_errors(raw) + [x for x in e if x.split(" ")[0] in ("Age", "Sex", "Smoking")]
                    errors += [x for x in body_errors if x.startswith(("Weight", "Height", "Enter both weight"))]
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
                    st.number_input("Glucose level (mg/dL)", value=None, step=0.1, format="%.1f", key="glucose_value")
                st.markdown("### Symptoms")
                st.caption("Tick any heart-related symptoms you have right now. This is optional and does not change the "
                           "prediction. It is used to give you advice and is included in your report.")
                st.multiselect("Symptoms you have right now", SYMPTOMS, key="symptoms", placeholder="Choose one or more")
                for sym, meaning, todo, urgent in symptom_notes(ss.get("symptoms") or []):
                    (st.error if urgent else st.info)(f"**{sym}.** {meaning} {todo}")
                st.text_input("City or area (to suggest cardiologists near you)", key="city", max_chars=80)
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
            st.caption("The tool compares your results with records of past heart-failure patients and explains which "
                       "results matter most.")
            st.caption("Follow-up time is not an input. Estimates are statistical and are not a diagnosis.")


# ---------- Results ----------
GUIDANCE = {
    "High": "Your results are in the group with the most concern among the study patients. Please talk to a "
            "doctor soon about these results and about follow-up.",
    "Moderate": "Your results are in the middle group among the study patients. Please go over the "
                "results with a doctor and keep up regular follow-up.",
    "Low": "Your results are in the group with the least concern among the study patients. That is not the same "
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
         "Your health status, based on records of past heart-failure patients.")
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
        if res.get("age_note"):
            st.warning(res["age_note"])
        for w in res["warnings"]:
            st.warning(w)
        if res.get("saved"):
            st.success("Saved to your History.")
        if res.get("save_error"):
            st.error("The record could not be saved to History.")
        urgent = urgent_symptoms(res.get("extras", {}))
        if urgent:
            st.markdown('<div class="urgent"><b>Get medical help straight away.</b> You reported: ' + html.escape(", ".join(urgent))
                        + ". These symptoms need urgent care whatever the estimate below says.</div>", unsafe_allow_html=True)
        n_att = sum(status_word(k, x) == "Needs attention" for k, x in res["clean"].items() if k in STATUS_KEYS)
        n_all = sum(1 for k in res["clean"] if k in STATUS_KEYS and k not in BINARY_LABELS)
        tops = top_factors(res["explain"])
        st.markdown(
            f'<div class="key {p["risk_group"]}"><div class="keyh">The main points</div><ul>'
            f'<li><b>{p["risk_group"]} risk group.</b> {GUIDANCE[p["risk_group"]]}</li>'
            f'<li><b>{n_att} of your {n_all} test results need attention</b> compared with the usual range.</li>'
            + (f'<li><b>Most important for you:</b> {" and ".join(f.lower() for f in tops)}.</li>' if tops else "") +
            '<li><b>Next step:</b> take this page to your doctor. Press “Why this result?” to understand it.</li></ul></div>',
            unsafe_allow_html=True)
        a, b = st.columns([1, 2.1], gap="large")
        with a:
            s250 = h["hybrid"][250]
            st.markdown(
                f'<div class="box"><div class="lab">Estimated survival at 250 days</div>'
                f'<div class="big">{pct(s250)}</div><div class="mut">Estimated chance of not surviving: {pct(1 - s250)}</div>'
                f'<p style="margin:10px 0"><span class="pill {p["risk_group"]}">{p["risk_group"]} risk group</span></p>'
                f'<p class="mut" style="margin-top:10px">Patients in the study were split into three equal groups, from least to most '
                f'concern. This record falls in the {p["risk_group"].lower()}-risk group. Among the {p["group_info"]["n"]} study patients '
                f'in that group, {pct(p["group_info"]["observed_mortality_250d"])} did not survive the follow-up period.</p></div>',
                unsafe_allow_html=True)
        with b:
            rows = "".join(
                f'<tr><td>{label_of(k)}</td><td><b>{show_value(k, v_)}</b></td><td>{status_html(k, v_)}</td></tr>'
                for k, v_ in res["clean"].items() if k in STATUS_KEYS)
            st.markdown('<div class="box"><h2>Your health status at a glance</h2>'
                        '<p class="mut">Each result compared with the usual range for healthy adults.</p>'
                        f'<table class="t"><tr><th>Measurement</th><th>Your value</th><th>Status</th></tr>{rows}</table></div>',
                        unsafe_allow_html=True)
        survive = h["hybrid"][250]
        fig = go.Figure(go.Pie(labels=["Estimated to survive", "Estimated death"], values=[survive, 1 - survive], hole=0.45,
                               sort=False, direction="clockwise", textinfo="label+percent", textposition="outside", textfont=dict(size=15),
                               marker=dict(colors=["#005A8D", "#E14B5A"], line=dict(color="#FFFFFF", width=3))))
        fig.update_layout(height=360, margin=dict(l=120, r=120, t=30, b=30), paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                          font=dict(family="PT Sans", color="#1A1C1E"))
        with st.container(key="curvebox"):
            st.markdown("## Estimated outcome")
            st.caption("Chance of survival compared with chance of death over the follow-up period of the study the model was "
                       "trained on (roughly the first eight months after assessment).")
            st.plotly_chart(fig, width="stretch")
        a, b = st.columns([1.5, 1], gap="large")
        factors = top_factors(res["explain"])
        factor_text = (f"The results that concern the tool most are {' and '.join(f.lower() for f in factors)}. "
                       "Press “Why this result?” to understand it." if factors else
                       "No single result stood out. Press “Why this result?” to understand it.")
        a.markdown(
            f'<div class="box"><h2>What does this mean?</h2><ul>'
            f'<li>Out of 100 past patients with results like these, about {h["hybrid"][250] * 100:.0f} were still alive at the end '
            f'of the study follow-up.</li><li>{factor_text}</li>'
            f'<li>These are statistical estimates from a small research dataset. They describe groups of similar patients, '
            f'not a certain outcome for one person.</li></ul></div>', unsafe_allow_html=True)
        rec = "".join(f'<tr><td>{label_of(k)}</td><td><b>{show_value(k, v)}</b></td></tr>' for k, v in res["clean"].items())
        more = describe(res.get("extras", {}))
        rec += "".join(f"<tr><td>{l}</td><td><b>{html.escape(t)}</b></td></tr>" for l, t in more)
        note = " Symptoms and city were not used by the model." if more else ""
        b.markdown(f'<div class="box"><h2>Patient record used</h2><p class="mut">Kept only in this browser tab unless you chose to save it.{note}</p>'
                   f'<table class="t">{rec}</table></div>', unsafe_allow_html=True)
        notes = symptom_notes(res.get("extras", {}).get("symptoms", []))
        if notes:
            items = "".join(
                f'<li><b>{html.escape(s)}</b>{" (urgent)" if u else ""}: {html.escape(m)} <i>{html.escape(t)}</i></li>'
                for s, m, t, u in notes)
            st.markdown(f'<div class="box"><h2>Your symptoms</h2><p class="mut">What you told us. '
                        f'This does not change the estimate above.</p><ul>{items}</ul></div>',
                        unsafe_allow_html=True)
        st.markdown(
            f'<div class="box"><h2>Next steps</h2><p>{GUIDANCE[p["risk_group"]]} General information only: it does not '
            f'change the model’s result and is not medical advice. Healthy habits such as balanced food, suitable activity and '
            f'not smoking support care but do not replace treatment.</p>'
            f'<div class="urgent"><b>Get medical help straight away</b> for chest pain, severe difficulty breathing, fainting or '
            f'other sudden serious symptoms. This tool cannot detect emergencies.</div></div>', unsafe_allow_html=True)
        doctor_section(res, p)


# ---------- Explainable AI ----------
def shap_expander(res):
    ex, clean = res["explain"], res["clean"]
    with st.expander("Technical details (SHAP chart)"):
        items = sorted(ex["values"].items(), key=lambda kv: abs(kv[1]))
        fig = go.Figure(go.Bar(
            x=[x for _, x in items], y=[f"{label_of(k)} = {show_value(k, clean[k])}" for k, _ in items], orientation="h",
            marker_color=["#E14B5A" if x > 0 else "#005A8D" for _, x in items]))
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)", font=dict(family="PT Sans", color="#1A1C1E"),
                          xaxis=dict(title="Effect on the model's risk score (right = higher risk)", gridcolor="#D8DCE3",
                                     zeroline=True, zerolinecolor="#74777F"),
                          yaxis=dict(automargin=True))
        st.markdown("## Feature contributions")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"SHAP values for the hybrid model, measured against 25 real training patients. Average score of those "
                   f"patients: {ex['base']:.3f}. This patient: {ex['prediction']:.3f}. They show how the model reached its "
                   "answer, not what causes survival.")


def page_explain(bundle):
    band("Step 3 of 3", "What drove this prediction", "What your results mean for you.")
    res = ss.get("result")
    with st.container(key="body"):
        if not res:
            st.markdown('<div class="empty"><b>Nothing to explain yet.</b> Run a prediction first.</div>', unsafe_allow_html=True)
            st.button("Go to the patient form", on_click=go_to, args=("patient",), key="to_patient2")
            return
        render_enhanced(bundle, res, technical=lambda: shap_expander(res))


# ---------- History ----------
def page_history(bundle):
    band("", "History", "Saved predictions for your account.")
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
            st.markdown('<div class="box">' + table(["Saved (UTC)", "Patient", "Risk group", "Estimated survival", "Glucose"], data) + "</div>",
                        unsafe_allow_html=True)
            if st.button("Delete my saved records", key="del_btn"):
                db.delete_records(ss.session_id)
                st.rerun()
        st.caption("These records belong to your account and are private to it. This is a student project, so it is not certified "
                   "medical-record storage, and on Streamlit Community Cloud it is cleared whenever the app restarts.")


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
        st.markdown(
            '<div class="box"><h2>Why survival prediction?</h2><p>Heart failure affects more than 60 million people worldwide. Knowing '
            'whether a patient may die is not enough, clinicians want to know when risk is highest. Survival analysis answers this '
            'while correctly handling patients whose follow-up ended before any event (censoring).</p></div>'
            '<div class="box"><h2>What we set out to do</h2><ol>'
            '<li>Estimate survival probability over time from baseline clinical records, using censoring-aware survival analysis.</li>'
            '<li>Compare a tree model (CatBoost) with a deep model (TabTransformer), and combine them in a justified hybrid.</li>'
            '<li>Evaluate with C-index, Brier score and calibration under cross-validation.</li>'
            '<li>Explain each prediction with SHAP.</li></ol>'
            f'<p class="mut">Data: UCI Heart Failure Clinical Records, {bundle.meta["n_patients"]} patients, {bundle.meta["n_events"]} deaths.</p></div>',
            unsafe_allow_html=True)
        st.markdown(
            '<div class="box"><h2>How CardioSurvFormer works</h2><div class="steps">'
            '<div class="stepcard"><div class="num">1</div><h3>Enter your results</h3>'
            '<p>Fill in a short two-step form from your medical file, and tick any symptoms you have.</p></div>'
            '<div class="stepcard"><div class="num">2</div><h3>See your health status</h3>'
            '<p>Each result is shown against its usual range, with a clear estimate and risk group.</p></div>'
            '<div class="stepcard"><div class="num">3</div><h3>Understand why</h3>'
            '<p>Read in everyday words what matters most, and what to ask your doctor.</p></div></div>'
            '<h2>What you get</h2><div class="feats">'
            '<div class="feat"><b>Health status at a glance</b><span>Which results are normal and which need attention.</span></div>'
            '<div class="feat"><b>A clear explanation</b><span>Easy-to-read findings with no medical jargon.</span></div>'
            '<div class="feat"><b>Symptom guidance</b><span>What each symptom can mean, and when to get urgent help.</span></div>'
            '<div class="feat"><b>Cardiologists near you</b><span>Suggestions for your city, plus a downloadable PDF report.</span></div></div>'
            '</div></div>', unsafe_allow_html=True)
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
