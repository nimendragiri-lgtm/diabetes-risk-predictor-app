"""Plotting utilities — EDA and model-evaluation charts."""
import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve

from src import config


def _savefig(name: str):
    path = os.path.join(config.PLOTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_outcome_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x="Outcome", hue="Outcome", data=df, palette=config.INT_PALETTE,
                  legend=False, ax=ax)
    ax.set_title("Outcome Distribution", fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Diabetes", "Diabetes"])
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}",
                     (p.get_x() + p.get_width() / 2, p.get_height()),
                     ha="center", va="bottom")
    return _savefig("plot1_outcome_distribution.png")


def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=0.5, square=True, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold")
    return _savefig("plot2_correlation_heatmap.png")


def plot_glucose_vs_bmi(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x="Glucose", y="BMI", hue="Outcome", data=df,
                     palette=config.INT_PALETTE, alpha=0.7, ax=ax)
    ax.set_title("Glucose vs BMI by Outcome", fontweight="bold")
    ax.legend(labels=["No Diabetes", "Diabetes"])
    return _savefig("plot3_glucose_vs_bmi.png")


def plot_feature_distributions(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Key Feature Distributions by Outcome", fontweight="bold")
    for i, feat in enumerate(["Glucose", "BloodPressure", "BMI", "Age"]):
        ax = axes[i // 2][i % 2]
        sns.histplot(data=df, x=feat, hue="Outcome", kde=True,
                     ax=ax, palette=config.INT_PALETTE, alpha=0.6)
        ax.set_title(feat)
        ax.legend(labels=["No Diabetes", "Diabetes"])
    return _savefig("plot4_feature_distributions.png")


def plot_confusion_matrices(results: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(res["y_test"], res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                     xticklabels=["No Diabetes", "Diabetes"],
                     yticklabels=["No Diabetes", "Diabetes"])
        ax.set_title(f"{name} — Confusion Matrix", fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    return _savefig("plot5_confusion_matrices.png")


def plot_roc_curves(results: dict):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#3498DB", "#E67E22"]
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(res["y_test"], res["y_prob"])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {res['auc']:.3f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison", fontweight="bold")
    ax.legend()
    return _savefig("plot6_roc_curves.png")


def plot_feature_importance(rf_model):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    feat_sorted = np.array(config.FEATURE_COLS)[indices]
    sns.barplot(x=importances[indices], y=feat_sorted, hue=feat_sorted,
                palette="Blues_r", legend=False, ax=ax)
    ax.set_title("Random Forest — Feature Importances", fontweight="bold")
    ax.set_xlabel("Importance Score")
    return _savefig("plot7_feature_importance.png")


def save_all_plots(df, results, rf_model):
    plot_outcome_distribution(df)
    plot_correlation_heatmap(df)
    plot_glucose_vs_bmi(df)
    plot_feature_distributions(df)
    plot_confusion_matrices(results)
    plot_roc_curves(results)
    plot_feature_importance(rf_model)
    print(f"Plots saved to {config.PLOTS_DIR}/ (plot1 through plot7)")
