"""Single-patient prediction using saved, trained model artifacts.

Applies the exact same zero -> median imputation learned during training,
so a raw patient input (e.g. SkinThickness=0, meaning "not recorded") is
handled consistently with how the model was trained — fixing the
train/inference mismatch in the original script.
"""
import os

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_loader import clean_single_patient


def load_artifacts():
    missing = [p for p in (config.RF_MODEL_PATH, config.LR_MODEL_PATH,
                            config.SCALER_PATH, config.IMPUTE_VALUES_PATH)
               if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts: " + ", ".join(missing) +
            ". Run `python -m src.train` first."
        )
    rf_model = joblib.load(config.RF_MODEL_PATH)
    lr_model = joblib.load(config.LR_MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    impute_values = joblib.load(config.IMPUTE_VALUES_PATH)
    return rf_model, lr_model, scaler, impute_values


def predict_patient(patient: dict, model_choice: str = "Random Forest") -> dict:
    """
    patient: dict with keys matching config.FEATURE_COLS.
    model_choice: "Random Forest" (default, no scaling needed) or "Logistic Regression".
    """
    rf_model, lr_model, scaler, impute_values = load_artifacts()

    cleaned = clean_single_patient(patient, impute_values)
    arr = pd.DataFrame([[cleaned[col] for col in config.FEATURE_COLS]], columns=config.FEATURE_COLS)

    if model_choice == "Logistic Regression":
        arr_input = scaler.transform(arr)
        model = lr_model
    else:
        arr_input = arr
        model = rf_model

    prediction = int(model.predict(arr_input)[0])
    probability = float(model.predict_proba(arr_input)[0][1])

    return {
        "prediction": "DIABETIC" if prediction == 1 else "NOT DIABETIC",
        "prediction_label": prediction,
        "risk_probability": probability,
        "cleaned_input": cleaned,
        "model_used": model_choice,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict diabetes risk for one patient")
    parser.add_argument("--pregnancies", type=float, default=1)
    parser.add_argument("--glucose", type=float, default=120)
    parser.add_argument("--bp", type=float, default=70)
    parser.add_argument("--skin", type=float, default=20)
    parser.add_argument("--insulin", type=float, default=80)
    parser.add_argument("--bmi", type=float, default=28.0)
    parser.add_argument("--dpf", type=float, default=0.5)
    parser.add_argument("--age", type=float, default=30)
    parser.add_argument("--model", choices=["Random Forest", "Logistic Regression"],
                         default="Random Forest")
    args = parser.parse_args()

    patient = {
        "Pregnancies": args.pregnancies, "Glucose": args.glucose,
        "BloodPressure": args.bp, "SkinThickness": args.skin,
        "Insulin": args.insulin, "BMI": args.bmi,
        "DiabetesPedigreeFunction": args.dpf, "Age": args.age,
    }
    result = predict_patient(patient, model_choice=args.model)

    print("\n-- Patient Prediction --")
    for col, val in patient.items():
        print(f"  {col:<28}: {val}")
    print(f"\n  Model used   : {result['model_used']}")
    print(f"  Prediction   : {result['prediction']}")
    print(f"  Diabetes Risk: {result['risk_probability'] * 100:.1f}%")
