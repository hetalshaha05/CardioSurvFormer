"""Loads the UCI Heart Failure Clinical Records data and checks it."""
import pandas as pd
from .config import DATA_PATH, FEATURES, TIME_COL, EVENT_COL, CONTINUOUS


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = FEATURES + [TIME_COL, EVENT_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if df[needed].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if TIME_COL in FEATURES or EVENT_COL in FEATURES:      # leakage guard
        raise ValueError("Follow-up time / event must never be model inputs")
    return df[needed].reset_index(drop=True)


def split_xy(df: pd.DataFrame):
    """Returns features, follow-up time and event indicator."""
    return df[FEATURES].copy(), df[TIME_COL].to_numpy(float), df[EVENT_COL].to_numpy(int)


def training_ranges(df: pd.DataFrame) -> dict:
    return {c: [float(df[c].min()), float(df[c].max())] for c in CONTINUOUS}
