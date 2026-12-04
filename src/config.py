"""Shared settings. If you rename a feature or change the time horizons, do it here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "heart_failure_clinical_records_dataset.csv"
DB_PATH = ROOT / "data" / "cardiosurv.db"
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"

TIME_COL = "time"            # follow-up days (NEVER used as an input feature)
EVENT_COL = "DEATH_EVENT"    # 1 = died during follow-up, 0 = censored

CONTINUOUS = ["age", "creatinine_phosphokinase", "ejection_fraction",
              "platelets", "serum_creatinine", "serum_sodium"]
BINARY = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]
FEATURES = CONTINUOUS + BINARY
LOG_COLS = ["creatinine_phosphokinase", "serum_creatinine"]   # skewed, log-transformed for the TabTransformer

HORIZONS = [30, 90, 180, 250]    # days shown on the results page
CURVE_END = 280                  # survival curve is drawn up to this day
SEED = 42

# label, unit, typical clinical range (text), hard limits (min, max) used to reject impossible values
FIELD_INFO = {
    "age": ("Age", "years", "", (18, 110)),
    "ejection_fraction": ("Ejection fraction", "%", "Normal 50 to 70", (5, 90)),
    "serum_creatinine": ("Serum creatinine", "mg/dL", "Normal 0.7 to 1.3", (0.1, 20)),
    "serum_sodium": ("Serum sodium", "mEq/L", "Normal 135 to 145", (90, 170)),
    "creatinine_phosphokinase": ("Creatinine phosphokinase (CPK)", "mcg/L", "Normal 10 to 120", (1, 30000)),
    "platelets": ("Platelets", "platelets/mL", "Normal 150,000 to 450,000", (5000, 1500000)),
}
BINARY_LABELS = {"anaemia": "Anaemia", "diabetes": "Diabetes",
                 "high_blood_pressure": "High blood pressure", "sex": "Sex", "smoking": "Smoking"}
GLUCOSE_TESTS = {"Fasting plasma glucose": ("mg/dL", 20, 600), "HbA1c": ("%", 3, 20)}
