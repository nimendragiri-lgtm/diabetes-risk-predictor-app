"""End-to-end training pipeline for the diabetes risk predictor.

Usage:
    python -m src.train
    python -m src.train --data path/to/diabetes.csv
    python -m src.train --no-plots
"""
import argparse

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              roc_auc_score, recall_score, precision_score)
from sklearn.preprocessing import StandardScaler

from src import config
from src.data_loader import load_raw, compute_impute_values, apply_imputation


def train_and_evaluate(df: pd.DataFrame):
    X = df[config.FEATURE_COLS]
    y = df[config.TARGET_COL]

    # 1. Split FIRST, before any imputation, so no test-set information
    #    leaks into the values used to fill missing training data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    # 2. Compute imputation medians from the TRAINING split only.
    impute_values = compute_impute_values(X_train)
    X_train = apply_imputation(X_train, impute_values)
    X_test = apply_imputation(X_test, impute_values)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    models = {
        "Logistic Regression": LogisticRegression(**config.LR_PARAMS),
        "Random Forest": RandomForestClassifier(**config.RF_PARAMS),
    }

    results = {}
    rows = []

    print("\n-- Model Comparison --")
    print(f"{'Model':<22} {'CV Acc':>10} {'Test Acc':>10} {'AUC':>8} {'Recall(Diab)':>14}")
    print("-" * 68)

    for name, clf in models.items():
        use_scaled = name == "Logistic Regression"
        X_tr = X_train_sc if use_scaled else X_train
        X_te = X_test_sc if use_scaled else X_test

        cv_scores = cross_val_score(clf, X_tr, y_train, cv=cv, scoring="accuracy")
        clf.fit(X_tr, y_train)

        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        recall_diab = recall_score(y_test, y_pred, pos_label=1)
        precision_diab = precision_score(y_test, y_pred, pos_label=1)

        print(f"{name:<22} {cv_scores.mean():>6.4f}±{cv_scores.std():.3f} "
              f"{acc:>9.4f} {auc:>8.4f} {recall_diab:>13.4f}")

        results[name] = {
            "model": clf, "y_test": y_test, "y_pred": y_pred, "y_prob": y_prob,
            "acc": acc, "auc": auc, "recall_diabetes": recall_diab,
            "precision_diabetes": precision_diab,
        }
        rows.append({
            "Model": name, "CV_Accuracy_Mean": cv_scores.mean(), "CV_Accuracy_Std": cv_scores.std(),
            "Test_Accuracy": acc, "AUC": auc,
            "Recall_Diabetes": recall_diab, "Precision_Diabetes": precision_diab,
        })

    print()
    best_name = max(results, key=lambda k: results[k]["auc"])
    best = results[best_name]
    print(f"Best model by AUC: {best_name}")
    print(classification_report(best["y_test"], best["y_pred"],
                                 target_names=["No Diabetes", "Diabetes"]))

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(config.COMPARISON_PATH, index=False)

    return results, scaler, impute_values, models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to diabetes.csv")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plot images")
    args = parser.parse_args()

    print("Loading and cleaning data...")
    df = load_raw(args.data)
    print(f"Records: {df.shape[0]}  |  Features: {df.shape[1] - 1}")
    counts = df[config.TARGET_COL].value_counts()
    print(f"No Diabetes: {counts.get(0, 0)}  |  Diabetes: {counts.get(1, 0)}")

    results, scaler, impute_values, models = train_and_evaluate(df)

    # Full training set gets the same imputation treatment for plotting
    df_imputed = apply_imputation(df, impute_values)

    if not args.no_plots:
        from src.plots import save_all_plots
        save_all_plots(df_imputed, results, models["Random Forest"])

    print("\nSaving model artifacts...")
    joblib.dump(models["Random Forest"], config.RF_MODEL_PATH)
    joblib.dump(models["Logistic Regression"], config.LR_MODEL_PATH)
    joblib.dump(scaler, config.SCALER_PATH)
    joblib.dump(impute_values, config.IMPUTE_VALUES_PATH)
    print(f"  {config.RF_MODEL_PATH}")
    print(f"  {config.LR_MODEL_PATH}")
    print(f"  {config.SCALER_PATH}")
    print(f"  {config.IMPUTE_VALUES_PATH}")
    print(f"  {config.COMPARISON_PATH}")

    print("\nDone.")


if __name__ == "__main__":
    main()
