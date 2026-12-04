"""Survival-analysis helpers: baseline hazard, survival curves, stacking weights and metrics."""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index


# ---------- turning a risk score into a survival curve ----------
def breslow_baseline(time, event, lp):
    """Cumulative baseline hazard H0(t) at each event time (Breslow estimator).
    `lp` is the (centred) log-hazard score of each training patient."""
    risk = np.exp(lp)
    times = np.unique(time[event == 1])
    h = [((time == t) & (event == 1)).sum() / risk[time >= t].sum() for t in times]
    return times, np.cumsum(h)


def cumhaz_at(base, t):
    times, H = base
    idx = np.searchsorted(times, t, side="right") - 1
    return np.where(idx >= 0, H[np.clip(idx, 0, None)], 0.0)


def survival_curve(base, lp, t_grid):
    """S(t | x) = exp(-H0(t) * exp(lp)). Rows = patients, columns = days."""
    H = cumhaz_at(base, np.asarray(t_grid, float))
    return np.exp(-np.outer(np.exp(np.atleast_1d(lp)), H))


# ---------- combining two models ----------
def fit_stack_weights(z, time, event):
    """Cox regression on the two standardised log-hazard scores.
    Combining on the log-hazard scale keeps the result a valid Cox model,
    so survival curves stay between 0 and 1 and never go up over time."""
    d = pd.DataFrame(z, columns=["catboost", "tabtransformer"])
    d["T"], d["E"] = time, event
    cph = CoxPHFitter(penalizer=0.01).fit(d, "T", "E")
    return cph.params_[["catboost", "tabtransformer"]].to_numpy()


# ---------- metrics ----------
def c_index(time, event, lp):
    return float(concordance_index(time, -lp, event))


def censoring_function(train_time, train_event):
    """Kaplan-Meier estimate of the censoring distribution G(t), used for IPCW Brier scores."""
    km = KaplanMeierFitter().fit(train_time, 1 - train_event)
    return lambda t: np.clip(km.survival_function_at_times(np.atleast_1d(t)).to_numpy(), 0.05, 1.0)


def brier_at(t0, time, event, surv_t0, G):
    """Inverse-probability-of-censoring-weighted Brier score at day t0 (lower is better)."""
    died = (time <= t0) & (event == 1)
    alive = time > t0
    w = np.zeros(len(time))
    w[died] = 1 / G(time[died])
    w[alive] = 1 / G(t0)[0]
    err = np.where(died, surv_t0 ** 2, 0.0) + np.where(alive, (1 - surv_t0) ** 2, 0.0)
    return float(np.mean(w * err))


def integrated_brier(time, event, S_grid, grid, G):
    bs = [brier_at(g, time, event, S_grid[:, i], G) for i, g in enumerate(grid)]
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0]))


def calibration_groups(time, event, pred_mortality, t0, n_groups=3):
    """Splits patients into thirds by predicted mortality at day t0 and compares with Kaplan-Meier.
    Returns the groups and the expected calibration error (ECE)."""
    order = np.argsort(pred_mortality)
    rows = []
    for g in np.array_split(order, n_groups):
        km = KaplanMeierFitter().fit(time[g], event[g])
        obs = 1 - float(km.survival_function_at_times(t0).iloc[0])
        rows.append({"n": int(len(g)), "predicted": float(pred_mortality[g].mean()), "observed": obs})
    ece = sum(r["n"] * abs(r["predicted"] - r["observed"]) for r in rows) / len(time)
    return rows, float(ece)
