"""Trains the models, evaluates them with nested cross-validation and saves everything.

Run from the project folder:   python -m src.train
Only numbers that this script actually computes are written to models/metrics.json.
"""
import json
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import catboost
from lifelines import KaplanMeierFitter
from sklearn.model_selection import StratifiedKFold

from . import models as M
from .config import FEATURES, HORIZONS, MODEL_DIR, SEED, TIME_COL, EVENT_COL
from .data import load_data, split_xy, training_ranges
from . import survival as S

EVAL_GRID = np.arange(10, 251, 10)       # days used for the integrated Brier score
NAMES = ["catboost", "tabtransformer", "hybrid"]


# ---------- base models ----------
def fit_base(df):
    X, t, e = split_xy(df)
    return {"cb": M.fit_catboost(X, t, e), "tt": M.fit_tabtransformer(X, t, e)}


def score_base(models, X):
    return np.column_stack([M.score_catboost(models["cb"], X), M.score_tabtransformer(models["tt"], X)])


def oof_scores(df, k, seed):
    """Out-of-fold scores: every patient is scored by a model that never saw them."""
    X, _, e = split_xy(df)
    out = np.zeros((len(df), 2))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, e):
        out[te] = score_base(fit_base(df.iloc[tr]), X.iloc[te])
    return out


# ---------- hybrid ("stack") ----------
def make_stack(oof, time, event):
    mu, sd = oof.mean(0), oof.std(0)
    z = (oof - mu) / sd
    w = S.fit_stack_weights(z, time, event)
    hy = z @ w
    centre = np.array([oof[:, 0].mean(), oof[:, 1].mean(), hy.mean()])
    lps = {"catboost": oof[:, 0] - centre[0], "tabtransformer": oof[:, 1] - centre[1], "hybrid": hy - centre[2]}
    base = {k: S.breslow_baseline(time, event, v) for k, v in lps.items()}
    return {"mu": mu, "sd": sd, "w": w, "centre": centre, "base": base, "oof_hybrid_lp": lps["hybrid"]}


def lps_from_scores(stack, scores):
    z = (scores - stack["mu"]) / stack["sd"]
    c = stack["centre"]
    return {"catboost": scores[:, 0] - c[0], "tabtransformer": scores[:, 1] - c[1], "hybrid": z @ stack["w"] - c[2]}


# ---------- evaluation ----------
def evaluate_fold(stack, scores_test, dtr, dte):
    lps = lps_from_scores(stack, scores_test)
    G = S.censoring_function(dtr[TIME_COL].to_numpy(float), dtr[EVENT_COL].to_numpy(int))
    t, e = dte[TIME_COL].to_numpy(float), dte[EVENT_COL].to_numpy(int)
    grid = np.array(sorted(set(EVAL_GRID) | set(HORIZONS) | {180}))
    keep = np.isin(grid, EVAL_GRID)
    metrics, surv180 = {}, {}
    for name, lp in lps.items():
        surv = S.survival_curve(stack["base"][name], lp, grid)
        col = lambda d: surv[:, int(np.where(grid == d)[0][0])]
        m = {"c_index": S.c_index(t, e, lp)}
        for h in HORIZONS:
            m[f"brier_{h}"] = S.brier_at(h, t, e, col(h), G)
        m["ibs"] = S.integrated_brier(t, e, surv[:, keep], grid[keep], G)
        metrics[name], surv180[name] = m, col(180)
    return metrics, surv180


def nested_cv(df, outer=5, inner=3, seed=SEED):
    X, _, e = split_xy(df)
    folds, pooled_t, pooled_e = [], [], []
    pooled_s = {n: [] for n in NAMES}
    for i, (tr, te) in enumerate(StratifiedKFold(outer, shuffle=True, random_state=seed).split(X, e)):
        dtr, dte = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        oof = oof_scores(dtr, inner, seed + i)
        stack = make_stack(oof, dtr[TIME_COL].to_numpy(float), dtr[EVENT_COL].to_numpy(int))
        scores_te = score_base(fit_base(dtr), dte[FEATURES])
        m, s180 = evaluate_fold(stack, scores_te, dtr, dte)
        folds.append({"fold": i + 1, "n_test": len(dte), "events_test": int(dte[EVENT_COL].sum()),
                      "stack_weights": stack["w"].tolist(), "models": m})
        pooled_t += dte[TIME_COL].tolist()
        pooled_e += dte[EVENT_COL].tolist()
        for n in NAMES:
            pooled_s[n] += s180[n].tolist()
        print(f"  outer fold {i + 1}/{outer} done  hybrid C={m['hybrid']['c_index']:.3f}", flush=True)
    keys = ["c_index"] + [f"brier_{h}" for h in HORIZONS] + ["ibs"]
    summary = {n: {k: {"mean": float(np.mean([f["models"][n][k] for f in folds])),
                       "sd": float(np.std([f["models"][n][k] for f in folds], ddof=1))} for k in keys} for n in NAMES}
    pt, pe = np.array(pooled_t), np.array(pooled_e)
    calib = {}
    for n in NAMES:
        groups, ece = S.calibration_groups(pt, pe, 1 - np.array(pooled_s[n]), 180)
        calib[n] = {"groups": groups, "ece_180d": ece}
    return {"folds": folds, "summary": summary, "calibration_180d": calib}


# ---------- final models ----------
def risk_groups(hybrid_oof_lp, df):
    """Low / Moderate / High = thirds of the training cohort by out-of-fold hybrid score."""
    cuts = np.quantile(hybrid_oof_lp, [1 / 3, 2 / 3])
    label = np.digitize(hybrid_oof_lp, cuts)
    out = {}
    for i, name in enumerate(["Low", "Moderate", "High"]):
        d = df[label == i]
        km = KaplanMeierFitter().fit(d[TIME_COL], d[EVENT_COL])
        out[name] = {"n": int(len(d)), "observed_mortality_250d": float(1 - km.survival_function_at_times(250).iloc[0])}
    return cuts.tolist(), out


def train_final(df, seed=SEED):
    X, t, e = split_xy(df)
    oof = oof_scores(df, 5, seed)
    stack = make_stack(oof, t, e)
    models = fit_base(df)
    MODEL_DIR.mkdir(exist_ok=True)
    models["cb"].save_model(str(MODEL_DIR / "catboost_cox.cbm"))
    M.save_tabtransformer(models["tt"], MODEL_DIR / "tabtransformer.pt")
    ser = {"mu": stack["mu"].tolist(), "sd": stack["sd"].tolist(), "w": stack["w"].tolist(),
           "centre": stack["centre"].tolist(),
           "base": {k: {"times": v[0].tolist(), "cumhaz": v[1].tolist()} for k, v in stack["base"].items()}}
    (MODEL_DIR / "stack.json").write_text(json.dumps(ser))
    cuts, groups = risk_groups(stack["oof_hybrid_lp"], df)
    meta = {"ranges": training_ranges(df), "risk_cutpoints": cuts, "risk_groups": groups,
            "n_patients": int(len(df)), "n_events": int(e.sum())}
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    X.sample(25, random_state=seed).to_csv(MODEL_DIR / "background.csv", index=False)  # real rows, used by SHAP
    return stack


def main():
    df = load_data()
    print(f"Loaded {len(df)} patients, {int(df[EVENT_COL].sum())} deaths", flush=True)
    results = {}
    if "--skip-cv" not in sys.argv:
        print("Nested 5-fold cross-validation (inner 3-fold)...", flush=True)
        results = nested_cv(df)
    print("Training final models on all data...", flush=True)
    stack = train_final(df)
    metrics = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "versions": {"python": platform.python_version(), "torch": torch.__version__.split("+")[0],
                            "catboost": catboost.__version__},
               "settings": {"seed": SEED, "outer_folds": 5, "inner_folds": 3,
                            "catboost": "Cox, 300 iterations, depth 3, lr 0.03, l2 5",
                            "tabtransformer": "2 layers, d=16, 30 epochs, AdamW, 3 seeds averaged"},
               "final_stack_weights": {"catboost": float(stack["w"][0]), "tabtransformer": float(stack["w"][1])},
               **results}
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print("Saved models and metrics to", MODEL_DIR, flush=True)


if __name__ == "__main__":
    main()
