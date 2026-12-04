"""Loads the saved models and turns one patient record into survival predictions."""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from . import models as M
from . import survival as S
from .config import (BINARY, BINARY_LABELS, CURVE_END, FEATURES, FIELD_INFO, HORIZONS, MODEL_DIR)

RISK_NAMES = ["Low", "Moderate", "High"]


class Bundle:
    """Everything the app needs, loaded once from the models/ folder."""
    def __init__(self, model_dir=MODEL_DIR):
        self.cb = CatBoostRegressor()
        self.cb.load_model(str(model_dir / "catboost_cox.cbm"))
        self.tt = M.load_tabtransformer(model_dir / "tabtransformer.pt")
        st = json.loads((model_dir / "stack.json").read_text())
        self.mu, self.sd, self.w, self.centre = (np.array(st[k]) for k in ("mu", "sd", "w", "centre"))
        self.base = {k: (np.array(v["times"]), np.array(v["cumhaz"])) for k, v in st["base"].items()}
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.background = pd.read_csv(model_dir / "background.csv")
        mp = model_dir / "metrics.json"
        self.metrics = json.loads(mp.read_text()) if mp.exists() else {}

    def lps(self, X):
        """Centred log-hazard scores of the three models (higher = higher risk)."""
        X = X[FEATURES]
        s = np.column_stack([M.score_catboost(self.cb, X), M.score_tabtransformer(self.tt, X)])
        z = (s - self.mu) / self.sd
        c = self.centre
        return {"catboost": s[:, 0] - c[0], "tabtransformer": s[:, 1] - c[1], "hybrid": z @ self.w - c[2]}

    def hybrid_lp(self, X):
        return self.lps(X)["hybrid"]


def validate(raw: dict, ranges: dict):
    """Checks the form values. Returns (clean values, errors, warnings). Nothing is filled in silently."""
    clean, errors, warnings = {}, [], []
    for key, (label, unit, _, (lo, hi)) in FIELD_INFO.items():
        v = raw.get(key)
        if v is None:
            errors.append(f"{label} is required.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number.")
            continue
        if not np.isfinite(v) or v < lo or v > hi:
            errors.append(f"{label} must be between {lo:g} and {hi:g} {unit}.")
            continue
        a, b = ranges.get(key, [None, None])
        if a is not None and (v < a or v > b):
            warnings.append(f"{label} ({v:g}) is outside the range in our training data ({a:g} to {b:g}), "
                            "so the estimate is less reliable.")
        clean[key] = v
    for key in BINARY:
        v = raw.get(key)
        if v not in (0, 1):
            errors.append(f"{BINARY_LABELS[key]} is required.")
        else:
            clean[key] = int(v)
    return clean, errors, warnings


def to_frame(clean: dict) -> pd.DataFrame:
    return pd.DataFrame([{k: float(clean[k]) for k in FEATURES}])[FEATURES]


def predict(bundle: Bundle, clean: dict) -> dict:
    lps = bundle.lps(to_frame(clean))
    days = np.arange(0, CURVE_END + 1)
    curves = {n: S.survival_curve(bundle.base[n], lps[n], days)[0] for n in lps}
    lp = float(lps["hybrid"][0])
    group = RISK_NAMES[int(np.digitize(lp, bundle.meta["risk_cutpoints"]))]
    return {
        "days": days.tolist(),
        "curves": {n: c.tolist() for n, c in curves.items()},
        "horizons": {n: {h: float(c[h]) for h in HORIZONS} for n, c in curves.items()},
        "log_hazard": lp,
        "relative_hazard": float(np.exp(lp)),
        "risk_group": group,
        "group_info": bundle.meta["risk_groups"][group],
    }
