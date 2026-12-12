"""Tests for the data, models, survival maths, explanations and database. Run: python -m pytest -q"""
import numpy as np
import pytest

from src import database as db
from src.config import FEATURES, HORIZONS, TIME_COL, EVENT_COL
from src.data import load_data
from src.explain import explain
from src.predict import Bundle, predict, validate
from src.survival import breslow_baseline, survival_curve

GOOD = dict(age=75, creatinine_phosphokinase=582, ejection_fraction=20, platelets=265000, serum_creatinine=2.5,
            serum_sodium=130, anaemia=1, diabetes=0, high_blood_pressure=1, sex=1, smoking=0)


@pytest.fixture(scope="module")
def bundle():
    return Bundle()


def test_dataset_shape_and_no_leakage():
    df = load_data()
    assert df.shape == (299, 13) and int(df[EVENT_COL].sum()) == 96
    assert TIME_COL not in FEATURES and EVENT_COL not in FEATURES and len(FEATURES) == 11


def test_validation_rejects_missing_and_impossible_values(bundle):
    bad = dict(GOOD, age=None, serum_sodium=500, sex=None)
    _, errors, _ = validate(bad, bundle.meta["ranges"])
    assert len(errors) == 3
    clean, errors, warnings = validate(GOOD, bundle.meta["ranges"])
    assert errors == [] and warnings == [] and len(clean) == 11


def test_out_of_range_value_is_flagged_not_blocked(bundle):
    _, errors, warnings = validate(dict(GOOD, age=100), bundle.meta["ranges"])
    assert errors == [] and len(warnings) == 1


def test_survival_curves_are_valid(bundle):
    clean, _, _ = validate(GOOD, bundle.meta["ranges"])
    r = predict(bundle, clean)
    for name, curve in r["curves"].items():
        c = np.array(curve)
        assert c[0] == 1.0 and c.min() >= 0 and c.max() <= 1, name
        assert (np.diff(c) <= 1e-12).all(), f"{name} survival must never increase"
    assert r["risk_group"] in ("Low", "Moderate", "High")


def test_sicker_profile_has_lower_survival_than_healthier_profile(bundle):
    sick, _, _ = validate(GOOD, bundle.meta["ranges"])
    well, _, _ = validate(dict(age=50, creatinine_phosphokinase=100, ejection_fraction=55, platelets=250000,
                               serum_creatinine=0.9, serum_sodium=138, anaemia=0, diabetes=0,
                               high_blood_pressure=0, sex=0, smoking=0), bundle.meta["ranges"])
    s, w = predict(bundle, sick), predict(bundle, well)
    assert all(w["horizons"]["hybrid"][h] > s["horizons"]["hybrid"][h] for h in HORIZONS)


def test_breslow_survival_matches_hand_calculation():
    t, e, lp = np.array([1.0, 2.0, 3.0]), np.array([1, 1, 0]), np.zeros(3)
    base = breslow_baseline(t, e, lp)
    assert np.allclose(base[1], [1 / 3, 1 / 3 + 1 / 2])
    assert np.allclose(survival_curve(base, np.array([0.0]), [0, 1, 2, 3])[0], np.exp(-np.array([0, 1 / 3, 5 / 6, 5 / 6])))


def test_shap_values_add_up_to_the_model_output(bundle):
    clean, _, _ = validate(GOOD, bundle.meta["ranges"])
    ex = explain(bundle, clean)
    assert abs(ex["base"] + sum(ex["values"].values()) - ex["prediction"]) < 1e-6
    assert set(ex["values"]) == set(FEATURES)


def test_database_round_trip_and_session_separation(tmp_path, bundle):
    path = tmp_path / "t.db"
    clean, _, _ = validate(GOOD, bundle.meta["ranges"])
    pred = predict(bundle, clean)
    db.save_record("session-A", {"name": "Test", "glucose_test": "HbA1c", "glucose_value": 6.1}, clean, pred, path)
    assert len(db.list_records("session-A", path)) == 1
    assert db.list_records("session-B", path) == []          # another session sees nothing
    db.delete_records("session-A", path)
    assert db.list_records("session-A", path) == []
