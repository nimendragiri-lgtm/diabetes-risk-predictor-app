"""Streamlit app: Diabetes Risk Predictor.

Run with:
    streamlit run app.py

Expects trained artifacts in models/ (created by `python -m src.train`).
"""
import os

import joblib
import pandas as pd
import streamlit as st

from src import config
from src.data_loader import clean_single_patient

st.set_page_config(page_title="Diabetes Risk Predictor", layout="wide")


@st.cache_resource
def load_artifacts():
    paths = (config.RF_MODEL_PATH, config.LR_MODEL_PATH, config.SCALER_PATH, config.IMPUTE_VALUES_PATH)
    if any(not os.path.exists(p) for p in paths):
        return None
    rf_model = joblib.load(config.RF_MODEL_PATH)
    lr_model = joblib.load(config.LR_MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    impute_values = joblib.load(config.IMPUTE_VALUES_PATH)
    return rf_model, lr_model, scaler, impute_values


@st.cache_data
def load_comparison():
    if not os.path.exists(config.COMPARISON_PATH):
        return None
    return pd.read_csv(config.COMPARISON_PATH)


def main():
    st.title("🩺 Diabetes Risk Predictor")
    st.caption("Random Forest / Logistic Regression classifier — PIMA Indians Diabetes dataset.")

    artifacts = load_artifacts()
    comparison = load_comparison()

    if artifacts is None:
        st.warning(
            "No trained model found yet.\n\n"
            "1. Put `diabetes.csv` in the `data/` folder "
            "(or run `python scripts/generate_sample_data.py` for a quick demo dataset).\n"
            "2. Run `python -m src.train`.\n"
            "3. Reload this app."
        )
        st.stop()

    rf_model, lr_model, scaler, impute_values = artifacts

    tab_predict, tab_models = st.tabs(["Predict", "Model Comparison"])

    with tab_predict:
        st.subheader("Enter patient details")
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
            glucose = st.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=120)
            bp = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70)
            skin = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
        with col2:
            insulin = st.number_input("Insulin (mu U/mL)", min_value=0, max_value=900, value=80)
            bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=28.0, format="%.1f")
            dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0,
                                    value=0.5, format="%.3f")
            age = st.number_input("Age", min_value=1, max_value=120, value=30)

        model_choice = st.radio("Model", ["Random Forest", "Logistic Regression"], horizontal=True)
        st.caption("Enter 0 for a field if it wasn't measured — it will be imputed using the "
                   "training-set median, same as during model training.")

        if st.button("Predict risk", type="primary"):
            patient = {
                "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp,
                "SkinThickness": skin, "Insulin": insulin, "BMI": bmi,
                "DiabetesPedigreeFunction": dpf, "Age": age,
            }
            cleaned = clean_single_patient(patient, impute_values)
            arr = pd.DataFrame([[cleaned[c] for c in config.FEATURE_COLS]], columns=config.FEATURE_COLS)

            if model_choice == "Logistic Regression":
                arr_input = scaler.transform(arr)
                model = lr_model
            else:
                arr_input = arr
                model = rf_model

            prediction = int(model.predict(arr_input)[0])
            probability = float(model.predict_proba(arr_input)[0][1])

            label = "DIABETIC" if prediction == 1 else "NOT DIABETIC"
            if prediction == 1:
                st.error(f"**Prediction: {label}**  —  Risk: {probability * 100:.1f}%")
            else:
                st.success(f"**Prediction: {label}**  —  Risk: {probability * 100:.1f}%")

            st.progress(min(max(probability, 0.0), 1.0))

            any_imputed = any(patient[c] == 0 for c in config.ZERO_INVALID_COLS if c in patient)
            if any_imputed:
                st.caption("Note: one or more fields were 0 and have been replaced with the "
                           "training-set median before prediction.")

            st.markdown("**This is not a medical diagnosis.** Consult a healthcare professional "
                        "for any actual health concerns.")

    with tab_models:
        st.subheader("Model comparison (test set)")
        if comparison is not None:
            st.dataframe(comparison, use_container_width=True)
            st.bar_chart(comparison.set_index("Model")[["AUC", "Recall_Diabetes"]])
        else:
            st.info("Run `python -m src.train` to generate the comparison report.")

        plot_dir = config.PLOTS_DIR
        if os.path.isdir(plot_dir):
            plot_files = sorted(f for f in os.listdir(plot_dir) if f.endswith(".png"))
            if plot_files:
                st.subheader("EDA & evaluation plots")
                cols = st.columns(2)
                for i, fname in enumerate(plot_files):
                    with cols[i % 2]:
                        st.image(os.path.join(plot_dir, fname), caption=fname, use_container_width=True)


if __name__ == "__main__":
    main()
