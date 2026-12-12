"""Extra details asked on the form (weight, height, blood pressure, heart rate, symptoms, city).

IMPORTANT: the prediction model does NOT use these. It was trained on a dataset that only has the 11 clinical
fields, so extra answers cannot make its prediction more accurate. They are shown in the report, the
urgent-symptom warning uses them, and the city is used to suggest doctors."""

SYMPTOMS = ["Shortness of breath", "Swelling in legs or ankles", "Unusual tiredness",
            "Palpitations (racing or irregular heartbeat)", "Chest pain",
            "Severe difficulty breathing", "Fainting"]
URGENT_SYMPTOMS = ["Chest pain", "Severe difficulty breathing", "Fainting"]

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
