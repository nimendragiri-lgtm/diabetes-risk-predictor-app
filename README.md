# Diabetes Risk Predictor

Random Forest / Logistic Regression classifier on the PIMA Indians Diabetes
dataset, packaged into a modular pipeline + Streamlit demo app.

## What changed vs. the original single-file script

1. **Fixed data leakage in imputation.** The original computed medians
   *per Outcome class* using the *entire* dataset (before any split), which
   (a) leaks test-set information into training and (b) can't be replicated
   for a real new patient, since their `Outcome` is unknown — that's exactly
   what the model is predicting. This version splits into train/test **first**,
   then computes imputation medians from the **training split only**, using
   overall (not class-conditioned) medians so it works identically for a new
   patient at inference time.
2. **Consistent train/inference cleaning.** The same learned medians are
   saved (`models/impute_values.pkl`) and reused for the test set, the CLI
   `--predict` command, and the Streamlit app — so a `0` entered anywhere is
   handled the same way it was during training.
3. **Model persistence.** Models, scaler, and imputation values are saved
   with `joblib` so you train once and predict many times without retraining.
4. **Added recall/precision for the "Diabetes" class** to the comparison
   table — often more clinically relevant than accuracy/AUC alone.
5. **Streamlit app** for an interactive, shareable demo.

## Project structure

```
diabetes_predictor/
├── app.py                        # Streamlit app
├── data/                         # put diabetes.csv here
├── models/                       # saved model artifacts (created by training)
├── plots/                        # EDA + evaluation charts (created by training)
├── reports/                      # model_comparison.csv (created by training)
├── scripts/
│   └── generate_sample_data.py   # synthetic data for a quick smoke-test
├── src/
│   ├── config.py                 # paths, feature list, hyperparameters
│   ├── data_loader.py             # loading + leak-free imputation
│   ├── plots.py                   # EDA / evaluation plots
│   ├── train.py                   # training pipeline
│   └── predict.py                 # single-patient CLI prediction
└── requirements.txt
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Get data

Download the Kaggle **PIMA Indians Diabetes Dataset** as `diabetes.csv` and
place it in `data/`. No dataset yet? Generate synthetic data to test the
pipeline:

```bash
python scripts/generate_sample_data.py
```

## 2. Train

```bash
python -m src.train
```

Prints CV/test accuracy, AUC, and recall/precision for the "Diabetes" class
per model; saves plots to `plots/`, the comparison table to
`reports/model_comparison.csv`, and model artifacts to `models/`.

## 3. Predict from the command line

```bash
python -m src.predict --pregnancies 2 --glucose 138 --bp 62 \
  --skin 35 --insulin 100 --bmi 33.6 --dpf 0.127 --age 47
```

## 4. Run the Streamlit app

```bash
streamlit run app.py
```

- **Predict tab** — enter patient values, pick a model, get a risk %.
- **Model Comparison tab** — metrics table + all EDA/evaluation plots.

## Disclaimer

This is a learning/portfolio project, not a medical device. Predictions are
not a diagnosis — always consult a healthcare professional.
