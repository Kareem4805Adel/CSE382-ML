"""Unified Task B (IsCanceled Classification) pipeline wrapper.

Orchestrates the existing Decision Tree, Logistic Regression, and Random Forest
baseline and tuned experiments (Original, PCA, and LDA feature spaces), saves
joblib artifacts, confusion matrices, ROC curves, and selected-model metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

from src.classification.Decision_Tree.dt_baseline import run_dt_baseline
from src.classification.Decision_Tree.dt_tuned import run_dt_tuned
from src.classification.Logistic_Regression.baseline import run_lr_baseline
from src.classification.Logistic_Regression.tuned_logistic_regression import run_lr_tuned
from src.classification.Random_Forest.rf_baseline import run_rf_baseline
from src.classification.Random_Forest.rf_tuned import run_rf_tuned
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_classification


def _plot_pca_explained_variance(pca_step, output_path: Path) -> None:
    cum_var = np.cumsum(pca_step.explained_variance_ratio_)
    components = np.arange(1, len(cum_var) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(components, cum_var, marker="o", linewidth=2, label="Cumulative Explained Variance")
    ax.axhline(y=0.95, color="r", linestyle="--", label="95% Variance Threshold")
    ax.axvline(
        x=pca_step.n_components_,
        color="g",
        linestyle=":",
        label=f"Retained Components ({pca_step.n_components_})",
    )
    ax.set_title("PCA Cumulative Explained Variance (Task B - Classification)")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance Ratio")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_classification_comparison(table: pd.DataFrame, output_path: Path) -> None:
    plot_df = table.sort_values("cv_f1_mean", ascending=True)
    colors = ["#2b6cb0" if "Tuned" in m else "#90cdf4" for m in plot_df["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6))
    axes[0].barh(plot_df["model"], plot_df["test_f1"], color=colors)
    axes[0].set_title("Classification Models: Test F1-Score")
    axes[0].set_xlabel("F1-Score")
    axes[0].set_xlim(0, 1)
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(plot_df["model"], plot_df["test_roc_auc"], color=colors)
    axes[1].set_title("Classification Models: Test ROC-AUC")
    axes[1].set_xlabel("ROC-AUC")
    axes[1].set_xlim(0, 1)
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_roc_curves(pipes_dict: dict, X_test_proc, y_test, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label, pipe in pipes_dict.items():
        proba = pipe.predict_proba(X_test_proc)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC = {roc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance")
    ax.set_title("ROC Curves — Tuned Classification Models (Original Space)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def run_classification_pipeline(
    artifact_dir: str = "artifacts",
    output_dir: str = "outputs",
    progress_cb=None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Run all Task B classification experiments and persist artifacts/metrics/plots."""
    art_path = Path(artifact_dir)
    out_path = Path(output_dir)
    fig_path = out_path / "classification"
    art_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    def _notify(msg: str):
        print(msg)
        if progress_cb is not None:
            progress_cb(msg)

    _notify("[Classification 1/4] Preprocessing & Leakage Audit...")
    df = general_preprocessing()
    top_countries = sorted([c for c in df["Country"].unique() if c != "Other"])
    X_train, X_test, y_train, y_test, prep = preprocess_classification(df)

    joblib.dump({"top_countries": top_countries}, art_path / "classification_metadata.joblib")

    _notify("[Classification 2/4] Decision Tree (Baseline & Tuned across Original, PCA, LDA)...")
    _, dt_base = run_dt_baseline(X_train, X_test, y_train, y_test, preprocessor=prep, artifact_dir=artifact_dir)
    dt_tuned_pipes, dt_tuned = run_dt_tuned(X_train, X_test, y_train, y_test, preprocessor=prep, artifact_dir=artifact_dir)

    _notify("[Classification 3/4] Logistic Regression (Baseline & Tuned across Original, PCA, LDA)...")
    _, lr_base = run_lr_baseline(X_train, X_test, y_train, y_test, preprocessor=prep, artifact_dir=artifact_dir)
    lr_tuned_pipes, lr_tuned = run_lr_tuned(X_train, X_test, y_train, y_test, preprocessor=prep, artifact_dir=artifact_dir)

    _notify("[Classification 4/4] Random Forest (Baseline & Tuned across Original, PCA, LDA)...")
    _, rf_base = run_rf_baseline(X_train, X_test, y_train, y_test, preprocessor=prep, artifact_dir=artifact_dir)
    rf_tuned_pipes, rf_tuned = run_rf_tuned(X_train, X_test, y_train, y_test, preprocessor=prep, artifact_dir=artifact_dir)

    all_rows = (
        list(dt_base.values())
        + list(dt_tuned.values())
        + list(lr_base.values())
        + list(lr_tuned.values())
        + list(rf_base.values())
        + list(rf_tuned.values())
    )
    table = pd.DataFrame(all_rows)
    confusion_map = {r["model"]: r["confusion_matrix"] for r in all_rows}

    table.drop(columns=["confusion_matrix", "best_params"], errors="ignore").to_csv(
        out_path / "classification_results.csv", index=False
    )

    best_params = {
        "DecisionTree": {k: v["best_params"] for k, v in dt_tuned.items()},
        "LogisticRegression": {k: v["best_params"] for k, v in lr_tuned.items()},
        "RandomForest": {k: v["best_params"] for k, v in rf_tuned.items()},
    }
    with open(out_path / "classification_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)

    with open(out_path / "classification_confusion_matrices.json", "w") as f:
        json.dump(confusion_map, f, indent=2)

    # Select winning model strictly by CV F1 (never by test score)
    best_row = table.loc[table["cv_f1_mean"].idxmax()]
    prefix_map = {
        "DecisionTree": "dt",
        "LogisticRegression": "lr",
        "RandomForest": "rf",
    }
    parts = str(best_row["model"]).split("_")  # e.g. RandomForest_Tuned_Original
    art_file = f"{prefix_map[parts[0]]}_{parts[1].lower()}_{parts[2].lower()}_artifact.joblib"

    selected_info = {
        "selected_model": str(best_row["model"]),
        "artifact_file": art_file,
        "selection_criterion": "Highest 5-fold CV F1-score (validation-only selection; test set untouched during selection)",
        "cv_f1_mean": float(best_row["cv_f1_mean"]),
        "cv_roc_auc_mean": float(best_row["cv_roc_auc_mean"]),
        "test_accuracy": float(best_row["test_accuracy"]),
        "test_precision": float(best_row["test_precision"]),
        "test_recall": float(best_row["test_recall"]),
        "test_f1": float(best_row["test_f1"]),
        "test_roc_auc": float(best_row["test_roc_auc"]),
        "test_pr_auc": float(best_row["test_pr_auc"]),
    }
    with open(out_path / "classification_selected_model.json", "w") as f:
        json.dump(selected_info, f, indent=2)

    _plot_pca_explained_variance(
        dt_tuned_pipes["PCA"].named_steps["pca"],
        out_path / "pca_explained_variance.png",
    )
    _plot_classification_comparison(table, fig_path / "classification_comparison.png")
    _plot_roc_curves(
        {
            "DecisionTree (Tuned)": dt_tuned_pipes["Original"],
            "LogisticRegression (Tuned)": lr_tuned_pipes["Original"],
            "RandomForest (Tuned)": rf_tuned_pipes["Original"],
        },
        X_test,
        y_test,
        fig_path / "roc_curves.png",
    )

    return table, best_params, selected_info


if __name__ == "__main__":
    tbl, _, sel = run_classification_pipeline()
    cols = ["model", "cv_f1_mean", "cv_roc_auc_mean", "test_f1", "test_roc_auc", "train_time_sec"]
    print("\n" + tbl[cols].to_string(index=False))
    print("\nSelected Classification Model:", sel)
