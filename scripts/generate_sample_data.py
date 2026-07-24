"""Generate a synthetic PIMA-Indians-Diabetes-like dataset for testing the
pipeline when the real Kaggle CSV isn't available yet. NOT real medical data.

Usage: python scripts/generate_sample_data.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config


def main(n_rows=768, seed=42):
    rng = np.random.default_rng(seed)

    outcome = rng.binomial(1, 0.35, n_rows)

    pregnancies = rng.poisson(3, n_rows)
    glucose = np.where(outcome == 1, rng.normal(145, 30, n_rows), rng.normal(110, 25, n_rows))
    bp = np.where(outcome == 1, rng.normal(74, 12, n_rows), rng.normal(70, 11, n_rows))
    skin = rng.normal(25, 10, n_rows)
    insulin = np.where(outcome == 1, rng.normal(120, 100, n_rows), rng.normal(80, 90, n_rows))
    bmi = np.where(outcome == 1, rng.normal(34, 7, n_rows), rng.normal(29, 6, n_rows))
    dpf = np.abs(rng.normal(0.47, 0.33, n_rows))
    age = np.where(outcome == 1, rng.normal(38, 11, n_rows), rng.normal(29, 10, n_rows))

    # Sprinkle in some zeros to mimic the real dataset's "missing" encoding
    def zero_out(arr, frac):
        arr = arr.copy()
        idx = rng.choice(len(arr), size=int(len(arr) * frac), replace=False)
        arr[idx] = 0
        return arr

    glucose = zero_out(np.clip(glucose, 0, None), 0.01)
    bp = zero_out(np.clip(bp, 0, None), 0.05)
    skin = zero_out(np.clip(skin, 0, None), 0.30)
    insulin = zero_out(np.clip(insulin, 0, None), 0.45)
    bmi = zero_out(np.clip(bmi, 0, None), 0.01)

    df = pd.DataFrame({
        "Pregnancies": np.clip(pregnancies, 0, None).astype(int),
        "Glucose": glucose.round(1),
        "BloodPressure": bp.round(1),
        "SkinThickness": skin.round(1),
        "Insulin": insulin.round(1),
        "BMI": bmi.round(1),
        "DiabetesPedigreeFunction": dpf.round(3),
        "Age": np.clip(age, 21, None).astype(int),
        "Outcome": outcome,
    })
    df.to_csv(config.DATA_PATH, index=False)
    print(f"Wrote {df.shape[0]} rows to {config.DATA_PATH}")


if __name__ == "__main__":
    main()
