"""Patient / doctor explanation layer for the Explainable AI page.

Content of the 'What drove this prediction' page:
  - Patient view: everyday-word findings, usual-range strips, what to do, questions for the doctor
  - Doctor view: clinical summary table (value, usual range, status, importance)
  - a simple daily tracker with red-flag warnings
No model names or technical terms are shown here (they live on the About page). No survival days.
"""
import datetime as dt
import html

import pandas as pd
import streamlit as st

from .config import BINARY_LABELS, FIELD_INFO
from .extras import SYMPTOM_AREA, SYMPTOM_INFO, URGENT_SYMPTOMS

ss = st.session_state
EMERGENCY = "In India call 112 (ambulance 108 in many states)."

WHY = {
    "ejection_fraction": "How much blood the heart pumps out with each beat. A lower value means a weaker pump.",
    "serum_creatinine": "A kidney marker. Heart failure can strain the kidneys, so a higher value is a warning sign.",
    "serum_sodium": "The salt balance in the blood. Low sodium is common in more severe heart failure.",
    "age": "The risk of heart failure complications generally rises with age.",
    "creatinine_phosphokinase": "An enzyme released when muscle, including heart muscle, is stressed.",
    "platelets": "Blood cells that help clotting.",
    "anaemia": "Low red blood cells can add to tiredness and breathlessness.",
    "diabetes": "High blood sugar can damage blood vessels and the heart over time.",
    "high_blood_pressure": "Long-term high pressure makes the heart work harder.",
    "smoking": "Smoking damages blood vessels and the heart.",
    "sex": "Recorded because the dataset records it. It is not something a patient can act on.",
}
ASK = {
    "ejection_fraction": "What does my ejection fraction mean for my treatment, and when should it be checked again?",
    "serum_creatinine": "Is my kidney function affecting my heart medicines? Do I need more kidney tests?",
    "serum_sodium": "Is my sodium level a concern? Should I change how much salt or fluid I take?",
    "anaemia": "Does my anaemia need treatment?",
    "diabetes": "How should I manage my blood sugar alongside my heart condition?",
    "high_blood_pressure": "What blood pressure should I aim for?",
    "smoking": "What help is available to stop smoking?",
}
RED_FLAGS = ["Chest pain", "Fainting", "Severe breathlessness at rest"]
OTHER_SYMPTOMS = ["More breathless than usual", "Swollen ankles", "Needing more pillows to sleep"]


def _label(k):
    return FIELD_INFO[k][0] if k in FIELD_INFO else BINARY_LABELS[k]


def _value(k, v):
    if k == "sex":
        return "Male" if v == 1 else "Female"
    if k in BINARY_LABELS:
        return "Yes" if v == 1 else "No"
    return f"{v:,.2f}".rstrip("0").rstrip(".") + f" {FIELD_INFO[k][1]}"


def _typical(k):
    return FIELD_INFO[k][2] if k in FIELD_INFO and FIELD_INFO[k][2] else "-"


def _top(ex, n=3):
    return sorted(ex["values"].items(), key=lambda kv: -abs(kv[1]))[:n]


# ---------- explainable AI ----------
# usual range (low, high) and the span drawn on the strip, in the same units as the form
USUAL = {"ejection_fraction": (50, 70, 0, 90), "serum_creatinine": (0.7, 1.3, 0, 6),
         "serum_sodium": (135, 145, 110, 160), "creatinine_phosphokinase": (10, 120, 0, 2000),
         "platelets": (150000, 450000, 0, 800000)}
NAME = {"ejection_fraction": "How well your heart pumps", "serum_creatinine": "How well your kidneys are working",
        "serum_sodium": "Salt level in your blood", "creatinine_phosphokinase": "Muscle enzyme (CPK)",
        "platelets": "Blood clotting cells", "age": "Your age", "anaemia": "Anaemia",
        "diabetes": "Diabetes", "high_blood_pressure": "High blood pressure", "smoking": "Smoking"}


def plain(k, v):
    """(level, sentence) in everyday words. level: 'low'/'high'/'ok'/'info'."""
    if k == "ejection_fraction":
        if v < 40:
            return "low", f"Your heart pushes out about {v:g} out of every 100 parts of the blood it holds with each beat. Usually it is 50 to 70. A lower number means the heart is pumping less strongly than it should."
        if v < 50:
            return "low", f"Your heart pumps out about {v:g}% of its blood each beat. Usually it is 50 to 70, so yours is a little low."
        return "ok", f"Your heart pumps out about {v:g}% of its blood each beat, which is in the usual range."
    if k == "serum_creatinine":
        if v > 1.3:
            return "high", f"Your level is {v:g}. Usually it is 0.7 to 1.3. A higher level means the kidneys are clearing waste less well, and weak hearts often strain the kidneys."
        return "ok", f"Your level is {v:g}, which is in the usual range. Your kidneys look fine on this test."
    if k == "serum_sodium":
        if v < 135:
            return "low", f"Your level is {v:g}. Usually it is 135 to 145. A low level often means the body is holding on to extra water, which is common when the heart is struggling."
        return "ok", f"Your level is {v:g}, which is in the usual range."
    if k == "age":
        return ("high" if v >= 65 else "ok"), (f"You are {v:g}. Age cannot be changed. Hearts generally have less reserve as we get older, so doctors watch older patients more closely."
                                              if v >= 65 else f"You are {v:g}. Younger patients generally cope better with heart problems.")
    if k == "creatinine_phosphokinase":
        return ("high" if v > 120 else "ok"), (f"Your level is {v:g}. Usually it is 10 to 120. Higher levels can mean muscle, including heart muscle, was recently strained."
                                              if v > 120 else f"Your level is {v:g}, which is in the usual range.")
    if k == "platelets":
        lo, hi = USUAL[k][:2]
        return ("ok" if lo <= v <= hi else "high"), (f"Your count is {v:,.0f}, which is in the usual range ({lo:,} to {hi:,})."
                                                      if lo <= v <= hi else f"Your count is {v:,.0f}, outside the usual range ({lo:,} to {hi:,}). Your doctor can explain why this matters for you.")
    yes = v == 1
    text = {"anaemia": ("You have anaemia, which means fewer red blood cells to carry oxygen. It can make you tired and breathless.",
                        "You do not have anaemia, which is good for you."),
            "diabetes": ("You have diabetes. High blood sugar over many years can damage the heart and blood vessels.",
                         "You do not have diabetes, which is good for you."),
            "high_blood_pressure": ("You have high blood pressure, which makes the heart work harder every day.",
                                    "You do not have high blood pressure, which is good for you."),
            "smoking": ("You smoke. Stopping is one of the most helpful things you can do for your heart.",
                        "You do not smoke, which is good for your heart.")}
    if k in text:
        return ("high" if yes else "ok"), text[k][0 if yes else 1]
    return "info", ""


def strip_html(k, v):
    """A small bar showing where the value sits compared with the usual range."""
    if k not in USUAL:
        return ""
    lo, hi, a, b = USUAL[k]
    pos = lambda x: max(0, min(100, (x - a) / (b - a) * 100))
    colour = "#116B3E" if lo <= v <= hi else "#BA1A1A"
    return ('<div style="position:relative;height:12px;background:#D8DCE3;border-radius:6px;margin:6px 0 2px">'
            f'<div style="position:absolute;left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%;height:100%;background:rgba(17,107,62,.28);border-radius:6px"></div>'
            f'<div style="position:absolute;left:{pos(v):.1f}%;top:-3px;width:6px;height:18px;margin-left:-3px;background:{colour};border-radius:3px"></div></div>'
            '<div style="font-size:.78rem;color:#44474E">Green band = usual range. The marker is you.</div>')


GROUP_TEXT = {"Low": "In the study this tool learned from, patients with results like yours mostly did better than the average patient.",
              "Moderate": "In the study this tool learned from, patients with results like yours did about as well as the average patient.",
              "High": "In the study this tool learned from, patients with results like yours more often had serious problems than the average patient."}


def patient_view(ex, clean, group=None):
    st.markdown("#### In short")
    if group in GROUP_TEXT:
        st.info(GROUP_TEXT[group] + " This is a general pattern from past patients. It cannot say what will happen to you.")
    items = [(k, s) for k, s in sorted(ex["values"].items(), key=lambda kv: -abs(kv[1])) if k in NAME]
    worry = [(k, s) for k, s in items if s > 0 and plain(k, clean[k])[0] != "ok"][:4]
    good = [(k, s) for k, s in items if s < 0 or plain(k, clean[k])[0] == "ok"]
    good = [(k, s) for k, s in good if (k, s) not in worry][:3]
    st.markdown("#### What the tool is most concerned about")
    if not worry:
        st.write("Nothing stood out strongly in your results.")
    for k, s in worry:
        st.markdown(f"**{NAME[k]}**")
        st.write(plain(k, clean[k])[1])
        h = strip_html(k, float(clean[k]))
        if h:
            st.markdown(h, unsafe_allow_html=True)
        if k in ASK:
            st.caption("You could ask your doctor: " + ASK[k])
        st.divider()
    st.markdown("#### What is working in your favour")
    for k, s in good:
        st.markdown(f"- **{NAME[k]}:** {plain(k, clean[k])[1]}")
    if not good:
        st.write("Nothing stood out strongly here.")
    st.markdown("#### What you can do now")
    st.markdown("- Take your medicines exactly as your doctor prescribed.\n- Weigh yourself every morning and write it down.\n"
                "- Take this page to your next appointment and ask the questions below.\n"
                f"- Go to hospital straight away for chest pain, fainting or severe breathlessness. {EMERGENCY}")


# ---------- where the patient needs attention ----------
AREA = {"ejection_fraction": "Heart (pumping strength)", "serum_creatinine": "Kidneys",
        "serum_sodium": "Blood salt and fluid balance", "creatinine_phosphokinase": "Muscles, including the heart muscle",
        "platelets": "Blood (clotting cells)", "anaemia": "Blood (red blood cells)", "diabetes": "Blood sugar",
        "high_blood_pressure": "Blood vessels and blood pressure", "smoking": "Lungs and blood vessels"}


def finding(k, v):
    level, _ = plain(k, v)
    if k == "ejection_fraction":
        return f"Pumping strength is lower than usual ({v:g}%, usual 50 to 70)"
    if k == "serum_creatinine":
        return f"Kidney marker is higher than usual ({v:g}, usual 0.7 to 1.3)"
    if k == "serum_sodium":
        return f"Blood salt level is low ({v:g}, usual 135 to 145)"
    if k == "creatinine_phosphokinase":
        return f"Muscle enzyme is higher than usual ({v:g}, usual 10 to 120)"
    if k == "platelets":
        return f"Platelet count is {'lower' if v < USUAL[k][0] else 'higher'} than usual ({v:,.0f})"
    return {"anaemia": "You have anaemia (fewer red blood cells)", "diabetes": "You have diabetes",
            "high_blood_pressure": "You have high blood pressure", "smoking": "You smoke"}.get(k, "")


def attention_items(ex, clean, extras=None):
    """What needs attention and where. Urgent symptoms first, then results outside the usual range by importance."""
    extras = extras or {}
    syms = extras.get("symptoms") or []
    items = [{"tag": "Urgent", "cls": "urgent", "area": SYMPTOM_AREA[s], "what": f"You reported: {s}",
              "why": SYMPTOM_INFO[s][0], "todo": "Get medical help straight away."}
             for s in syms if s in URGENT_SYMPTOMS]
    ranked = [(k, s) for k, s in sorted(ex["values"].items(), key=lambda kv: -abs(kv[1]))
              if k in AREA and plain(k, clean[k])[0] != "ok"]
    for i, (k, s) in enumerate(ranked):
        items.append({"tag": "Most important" if i < 2 else "Needs attention", "cls": "major" if i < 2 else "watch",
                      "area": AREA[k], "what": finding(k, clean[k]), "why": WHY[k],
                      "todo": ("Ask your doctor: " + ASK[k]) if k in ASK else "Tell your doctor about this result."})
    for s in syms:
        if s in SYMPTOM_INFO and s not in URGENT_SYMPTOMS:
            items.append({"tag": "Tell your doctor", "cls": "tell", "area": SYMPTOM_AREA[s], "what": f"You reported: {s}",
                          "why": SYMPTOM_INFO[s][0], "todo": SYMPTOM_INFO[s][1]})
    return items


def attention_html(items):
    if not items:
        return ('<div class="attn-none">None of your test results are outside the usual range, and you reported no symptoms. '
                'Keep up your regular check-ups.</div>')
    rows = "".join(
        f'<div class="attn-row {i["cls"]}"><div class="attn-tag">{html.escape(i["tag"])}</div><div class="attn-body">'
        f'<div class="attn-area">{html.escape(i["area"])}</div><div class="attn-what">{html.escape(i["what"])}</div>'
        f'<div class="attn-why">{html.escape(i["why"])}</div><div class="attn-todo">{html.escape(i["todo"])}</div></div></div>'
        for i in items)
    return f'<div class="attn">{rows}</div>'


def clinician_table(ex, clean):
    """Plain clinical summary: value, usual range, status and how much it mattered for the estimate."""
    ranked = sorted(ex["values"].items(), key=lambda kv: -abs(kv[1]))
    rows = []
    for i, (k, s) in enumerate(ranked):
        if k not in NAME:
            continue
        level, _ = plain(k, clean[k])
        weight = "Major" if i < 2 else ("Moderate" if i < 5 else "Minor")
        rows.append({"Measurement": _label(k), "Value": _value(k, clean[k]), "Usual range": _typical(k),
                     "Status": ("Present" if clean[k] == 1 else "Not present") if k in BINARY_LABELS
                               else ("Within usual range" if level == "ok" else "Needs attention"),
                     "Importance for this estimate": weight,
                     "Effect": "adds to concern" if s > 0 else "reduces concern"})
    return pd.DataFrame(rows)


def questions(ex, clean):
    ranked = sorted(ex["values"].items(), key=lambda kv: -abs(kv[1]))
    qs = [ASK[k] for k, s in ranked if k in ASK and s > 0][:4]
    return qs + ["Which warning signs mean I should call you or go to hospital?",
                 "Which medicines should I take, and what are their side effects?"]


# ---------- tracker ----------
def red_flag_messages(log):
    msgs = []
    recent = [r for r in log if (dt.date.today() - r["date"]).days <= 3]
    if len(recent) >= 2 and recent[-1]["weight"] - recent[0]["weight"] >= 2:
        msgs.append("Weight is up 2 kg or more within 3 days, which can mean fluid build-up. Contact your care team today.")
    if log and log[-1]["symptoms"]:
        msgs.append("You reported: " + ", ".join(log[-1]["symptoms"]) + f". Seek urgent care now. {EMERGENCY}")
    return msgs


def tracker():
    log = ss.setdefault("hf_log", [])
    with st.form("hf_log_form", clear_on_submit=True):
        c = st.columns(3)
        w = c[0].number_input("Weight (kg)", 20.0, 250.0, 70.0, 0.1)
        bp = c[1].text_input("Blood pressure (for example 120/80)")
        hr = c[2].number_input("Resting heart rate", 30, 220, 75)
        sym = st.multiselect("Anything today?", RED_FLAGS + OTHER_SYMPTOMS)
        if st.form_submit_button("Save today"):
            log.append({"date": dt.date.today(), "weight": float(w), "bp": bp, "hr": int(hr),
                        "symptoms": [s for s in sym if s in RED_FLAGS]})
    for m in red_flag_messages(log):
        st.error(m)
    if log:
        df = pd.DataFrame(log)
        st.line_chart(df.set_index("date")[["weight"]])
        st.dataframe(df.drop(columns=["symptoms"]), width="stretch")
    st.caption("Kept only in this browser session and lost on restart. These are common self-care rules; "
               "confirm your own limits with your doctor.")


# ---------- entry point (called at the end of page_explain) ----------
def render_enhanced(bundle, res, technical=None):
    ex, clean = res["explain"], res["clean"]
    st.markdown("## Your results explained")
    st.warning("A statistical estimate from a small research dataset. Not a diagnosis and not clinically validated. "
               f"Chest pain, fainting or severe breathlessness need urgent care. {EMERGENCY}")
    if res.get("age_note"):
        st.warning(res["age_note"])
    mode = st.radio("View", ["Patient view", "Doctor view"], horizontal=True, key="hf_mode")
    st.markdown("#### Where you need attention")
    st.caption("What needs a closer look, which part of the body it relates to, and what to do about it.")
    st.markdown(attention_html(attention_items(ex, clean, res.get("extras"))), unsafe_allow_html=True)
    qs = questions(ex, clean)
    if mode == "Patient view":
        patient_view(ex, clean, (res.get("pred") or {}).get("risk_group"))
        st.markdown("#### Questions to ask your doctor")
        for q in qs:
            st.markdown("- " + q)
        st.download_button("Download questions (txt)", "Questions for my doctor\n" + "\n".join(f"- {q}" for q in qs),
                           "questions_for_doctor.txt", key="dl_questions")
    else:
        st.markdown("#### Clinical summary")
        st.dataframe(clinician_table(ex, clean), width="stretch", hide_index=True)
        st.caption("Importance shows how much each result shaped the estimate for this patient. It describes the "
                   "estimate, not the cause of the outcome.")
        extras = res.get("extras") or {}
        if extras.get("symptoms"):
            st.markdown("**Symptoms reported:** " + ", ".join(extras["symptoms"]))
            st.caption("Symptoms and city were recorded but not used in the estimate.")
        with st.expander("Daily tracker and warning signs"):
            tracker()
        if technical:
            technical()
