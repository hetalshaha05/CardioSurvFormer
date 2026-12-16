"""Extra details asked on the form (weight, height, blood pressure, heart rate, symptoms, city).

IMPORTANT: the prediction model does NOT use these. It was trained on a dataset that only has the 11 clinical
fields, so extra answers cannot make its prediction more accurate. They are shown in the report, the
urgent-symptom warning uses them, and the city is used to suggest doctors."""

# symptom -> (what it can mean in plain words, what to do). The last three need urgent care.
SYMPTOM_INFO = {
    "Shortness of breath": ("Feeling out of breath when walking or doing normal tasks is common when the heart is not pumping well, because fluid can back up into the lungs.",
                            "Tell your doctor, especially if it is getting worse."),
    "Breathless when lying flat or waking up breathless at night": ("This can mean fluid is collecting in the lungs when you lie down.",
                            "Tell your doctor soon. Needing extra pillows to sleep is worth mentioning."),
    "Swelling in legs or ankles": ("Fluid can collect in the legs, ankles and feet when the heart pumps weakly.",
                            "Weigh yourself every morning and tell your doctor if the swelling or your weight keeps rising."),
    "Sudden weight gain": ("Gaining 2 kg or more within 3 days can be fluid building up rather than real weight.",
                            "Contact your care team today."),
    "Unusual tiredness": ("When the heart pumps less blood, the body and muscles get less than they need, so you feel tired or weak.",
                            "Tell your doctor, especially if you can do less than before."),
    "Palpitations (racing or irregular heartbeat)": ("A racing, pounding or uneven heartbeat can have many causes, and some are linked to heart problems.",
                            "Tell your doctor. Get urgent help if it comes with chest pain, dizziness or fainting."),
    "Dizziness or light-headedness": ("This can happen with low blood pressure, an uneven heartbeat, or as a side effect of some heart medicines.",
                            "Sit or lie down, and tell your doctor. Get urgent help if you faint."),
    "Persistent cough or wheeze": ("A cough that does not go away, sometimes worse at night, can come from fluid in the lungs.",
                            "Tell your doctor, especially if you also feel breathless."),
    "Poor appetite or swollen belly": ("Fluid can build up around the stomach and gut, making you feel full, bloated or sick.",
                            "Tell your doctor, and mention it if your weight is going up."),
    "Chest pain": ("Pain, pressure or tightness in the chest can be a sign of a heart attack or another serious heart problem.",
                            "Get medical help straight away."),
    "Severe difficulty breathing": ("Struggling to breathe, even at rest, can mean the lungs are filling with fluid.",
                            "Get medical help straight away."),
    "Fainting": ("Passing out can be caused by a dangerous heartbeat or very low blood flow to the brain.",
                            "Get medical help straight away."),
}
# symptom -> the part of the body it relates to
SYMPTOM_AREA = {
    "Shortness of breath": "Lungs and heart",
    "Breathless when lying flat or waking up breathless at night": "Lungs (fluid build-up)",
    "Swelling in legs or ankles": "Legs and ankles (fluid build-up)",
    "Sudden weight gain": "Whole body (fluid build-up)",
    "Unusual tiredness": "Whole body (energy)",
    "Palpitations (racing or irregular heartbeat)": "Heart rhythm",
    "Dizziness or light-headedness": "Blood pressure and heart rhythm",
    "Persistent cough or wheeze": "Lungs",
    "Poor appetite or swollen belly": "Stomach and gut (fluid build-up)",
    "Chest pain": "Heart",
    "Severe difficulty breathing": "Lungs and heart",
    "Fainting": "Heart rhythm and blood flow to the brain",
}
SYMPTOMS = list(SYMPTOM_INFO)
URGENT_SYMPTOMS = ["Chest pain", "Severe difficulty breathing", "Fainting"]


def symptom_notes(symptoms):
    """[(symptom, meaning, what to do, is_urgent)] for the chosen symptoms, urgent ones first."""
    rows = [(s, *SYMPTOM_INFO[s], s in URGENT_SYMPTOMS) for s in symptoms if s in SYMPTOM_INFO]
    return sorted(rows, key=lambda r: not r[3])


# key: (label, unit, lowest allowed, highest allowed)
LIMITS = {"weight_kg": ("Weight", "kg", 20, 300), "height_cm": ("Height", "cm", 100, 230),
          "bp_sys": ("Systolic blood pressure", "mmHg", 70, 250),
          "bp_dia": ("Diastolic blood pressure", "mmHg", 40, 150),
          "heart_rate": ("Resting heart rate", "beats/min", 30, 220)}


def validate_extras(raw: dict):
    """Returns (clean values, error messages). Every field is optional, but values must make sense."""
    clean, errors = {}, []
    for key, (label, unit, lo, hi) in LIMITS.items():
        v = raw.get(key)
        if v is None:
            continue
        if not lo <= v <= hi:
            errors.append(f"{label} must be between {lo} and {hi} {unit} (or leave it empty).")
        else:
            clean[key] = float(v)
    if (raw.get("weight_kg") is None) != (raw.get("height_cm") is None):
        errors.append("Enter both weight and height, or leave both empty.")
    if (raw.get("bp_sys") is None) != (raw.get("bp_dia") is None):
        errors.append("Enter both blood pressure numbers, or leave both empty.")
    if "bp_sys" in clean and "bp_dia" in clean and clean["bp_sys"] <= clean["bp_dia"]:
        errors.append("Systolic blood pressure (the top number) must be higher than diastolic (the bottom number).")
    if "weight_kg" in clean and "height_cm" in clean:
        clean["bmi"] = round(clean["weight_kg"] / (clean["height_cm"] / 100) ** 2, 1)
    chosen = [s for s in (raw.get("symptoms") or []) if s in SYMPTOMS]
    if chosen:
        clean["symptoms"] = chosen
    city = (raw.get("city") or "").strip()[:80]
    if city:
        clean["city"] = city
    return clean, errors


def urgent_symptoms(extras: dict) -> list:
    """Symptoms that need immediate medical care. This does NOT depend on the model's prediction."""
    return [s for s in extras.get("symptoms", []) if s in URGENT_SYMPTOMS]


def describe(extras: dict):
    """(label, text) rows for showing the extra details on screen and in the report."""
    rows = []
    if "weight_kg" in extras:
        rows.append(("Weight / height", f'{extras["weight_kg"]:g} kg / {extras["height_cm"]:g} cm'))
        rows.append(("Body mass index (BMI)", f'{extras["bmi"]:g}'))
    if "bp_sys" in extras:
        rows.append(("Blood pressure", f'{extras["bp_sys"]:g}/{extras["bp_dia"]:g} mmHg'))
    if "heart_rate" in extras:
        rows.append(("Resting heart rate", f'{extras["heart_rate"]:g} beats/min'))
    if extras.get("symptoms"):
        rows.append(("Symptoms reported", ", ".join(extras["symptoms"])))
    if extras.get("city"):
        rows.append(("City or area", extras["city"]))
    return rows
