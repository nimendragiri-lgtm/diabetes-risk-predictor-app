"""Data loading and cleaning for the diabetes risk predictor.

Key fix vs. the original script: imputation values are computed ONLY from
the training split (not the full dataset, and not conditioned on the
target `Outcome`, which wouldn't be known for a new patient at inference
time). The same imputation values are then reused for the test set and
for any new patient passed to `predict.py` / the Streamlit app, so
training and inference are consistent and there's no leakage.
"""
import pandas as pd

from src import config


def load_raw(path: str = None) -> pd.DataFrame:
    """Load the CSV and replace biologically-impossible zeros with NaN
    (but do NOT impute yet — that happens after the train/test split)."""
    path = path or config.DATA_PATH
    df = pd.read_csv(path)
    df[config.ZERO_INVALID_COLS] = df[config.ZERO_INVALID_COLS].replace(0, pd.NA)
    for col in config.ZERO_INVALID_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def compute_impute_values(df_train: pd.DataFrame) -> dict:
    """Compute per-column median from the TRAINING split only.

    Uses the overall training median (not split by Outcome) because a new
    patient's Outcome is exactly what we're trying to predict — it can't
    be used as an input to imputation.
    """
    return {col: float(df_train[col].median()) for col in config.ZERO_INVALID_COLS}


def apply_imputation(df: pd.DataFrame, impute_values: dict) -> pd.DataFrame:
    """Fill missing values using pre-computed (training-only) medians."""
    df = df.copy()
    for col, value in impute_values.items():
        df[col] = df[col].fillna(value)
    return df


def clean_single_patient(patient: dict, impute_values: dict) -> dict:
    """Apply the same zero -> NaN -> median-impute logic to a single new
    patient's raw inputs, using the medians learned during training."""
    cleaned = dict(patient)
    for col in config.ZERO_INVALID_COLS:
        if col in cleaned and (cleaned[col] is None or cleaned[col] == 0):
            cleaned[col] = impute_values[col]
    return cleaned
