import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing.Preprocessing import general_preprocessing, preprocess_classification
from src.classification.Decision_Tree.dt_baseline import run_dt_baseline
from src.classification.Decision_Tree.dt_tuned import run_dt_tuned
from src.classification.Logistic_Regression.baseline import run_lr_baseline
from src.classification.Logistic_Regression.tuned_logistic_regression import run_lr_tuned
from src.classification.Random_Forest.rf_baseline import run_rf_baseline
from src.classification.Random_Forest.rf_tuned import run_rf_tuned


def plot_pca_explained_variance(pca_step, output_path: str = "outputs/pca_explained_variance.png"):
    """Generates and saves the cumulative explained-variance curve for Section 9."""
    cum_var = np.cumsum(pca_step.explained_variance_ratio_)
    components = np.arange(1, len(cum_var) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(components, cum_var, marker="o", linewidth=2, label="Cumulative Explained Variance")
    plt.axhline(y=0.95, color="r", linestyle="--", label="95% Variance Threshold")
    plt.axvline(
        x=pca_step.n_components_,
        color="g",
        linestyle=":",
        label=f"Retained Components ({pca_step.n_components_})",
    )
    plt.title("PCA Cumulative Explained Variance (Task B - Classification)")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance Ratio")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    # 1. Load cleaned H2 dataset and run Task B leakage-audited preprocessing
    df = general_preprocessing()
    X_train, X_test, y_train, y_test, prep = preprocess_classification(df)

    cancel_rate = round(float(y_train.mean()), 4)
    print(f"Verified Cancel Rate (train): {cancel_rate} ({cancel_rate * 100:.2f}%)\n")

    # 2. Run Decision Tree (Baseline + Tuned across Original, PCA, LDA)
    print("--- Running Decision Tree (Baseline & Tuned) ---")
    _, dt_base = run_dt_baseline(X_train, X_test, y_train, y_test, preprocessor=prep)
    dt_tuned_pipes, dt_tuned = run_dt_tuned(X_train, X_test, y_train, y_test, preprocessor=prep)

    # 3. Run Logistic Regression (Baseline + Tuned across Original, PCA, LDA)
    print("\n--- Running Logistic Regression (Baseline & Tuned) ---")
    _, lr_base = run_lr_baseline(X_train, X_test, y_train, y_test, preprocessor=prep)
    _, lr_tuned = run_lr_tuned(X_train, X_test, y_train, y_test, preprocessor=prep)

    # 4. Run Random Forest (Baseline + Tuned across Original, PCA, LDA)
    print("\n--- Running Random Forest (Baseline & Tuned) ---")
    _, rf_base = run_rf_baseline(X_train, X_test, y_train, y_test, preprocessor=prep)
    _, rf_tuned = run_rf_tuned(X_train, X_test, y_train, y_test, preprocessor=prep)

    # 5. Select winning feature spaces strictly by CV F1 (never by test score)
    best_dt_space = max(dt_tuned.keys(), key=lambda k: dt_tuned[k]["cv_f1_mean"])
    best_lr_space = max(lr_tuned.keys(), key=lambda k: lr_tuned[k]["cv_f1_mean"])
    best_rf_space = max(rf_tuned.keys(), key=lambda k: rf_tuned[k]["cv_f1_mean"])

    print(
        f"\nSelected Decision Tree Space (by cv_f1_mean): {best_dt_space} "
        f"(CV F1 = {dt_tuned[best_dt_space]['cv_f1_mean']}, Test F1 = {dt_tuned[best_dt_space]['test_f1']})"
    )
    print(
        f"Selected Logistic Regression Space (by cv_f1_mean): {best_lr_space} "
        f"(CV F1 = {lr_tuned[best_lr_space]['cv_f1_mean']}, Test F1 = {lr_tuned[best_lr_space]['test_f1']})"
    )
    print(
        f"Selected Random Forest Space (by cv_f1_mean): {best_rf_space} "
        f"(CV F1 = {rf_tuned[best_rf_space]['cv_f1_mean']}, Test F1 = {rf_tuned[best_rf_space]['test_f1']})"
    )

    # 6. Save combined comparison table, best hyperparameters, and PCA plot
    os.makedirs("outputs", exist_ok=True)
    all_rows = (
        list(dt_base.values())
        + list(dt_tuned.values())
        + list(lr_base.values())
        + list(lr_tuned.values())
        + list(rf_base.values())
        + list(rf_tuned.values())
    )
    table = pd.DataFrame(all_rows)
    table.drop(columns=["confusion_matrix", "best_params"], errors="ignore").to_csv(
        "outputs/classification_results.csv", index=False
    )

    with open("outputs/classification_best_params.json", "w") as f:
        json.dump(
            {
                "DecisionTree": {k: v["best_params"] for k, v in dt_tuned.items()},
                "LogisticRegression": {k: v["best_params"] for k, v in lr_tuned.items()},
                "RandomForest": {k: v["best_params"] for k, v in rf_tuned.items()},
            },
            f,
            indent=2,
            default=str,
        )

    plot_pca_explained_variance(
        dt_tuned_pipes["PCA"].named_steps["pca"],
        output_path="outputs/pca_explained_variance.png",
    )

    # 7. Print full 18-row comparison summary
    cols = ["model", "cv_f1_mean", "cv_roc_auc_mean", "test_f1", "test_roc_auc", "train_time_sec"]
    print("\n" + table[cols].to_string(index=False))


if __name__ == "__main__":
    main()