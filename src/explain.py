"""Patient-level SHAP explanation of the hybrid model's log-hazard score.

With 11 features SHAP can enumerate every feature combination, so these are exact SHAP values
for the hybrid model's output, measured against 25 real training rows (models/background.csv).
They describe how the MODEL reached its score. They do not prove what causes survival."""
import numpy as np
import pandas as pd
import shap

from .config import FEATURES
from .predict import Bundle, to_frame


def explain(bundle: Bundle, clean: dict) -> dict:
    x = to_frame(clean).to_numpy(float)
    f = lambda A: bundle.hybrid_lp(pd.DataFrame(A, columns=FEATURES))
    explainer = shap.KernelExplainer(f, bundle.background[FEATURES].to_numpy(float))
    values = np.ravel(explainer.shap_values(x, silent=True))
    return {"base": float(np.ravel(explainer.expected_value)[0]),
            "prediction": float(f(x)[0]),
            "values": {k: float(v) for k, v in zip(FEATURES, values)}}
