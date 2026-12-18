"""Unified Task A (ADR Regression) pipeline calling the team's regression scripts directly.

Does NOT re-create or alter the model scripts' implementations: executes each
script in src/regression/ as-is, extracts its fitted model, preprocessor,
cross-validation metrics, test metrics, and best hyperparameters, then saves
reusable .joblib inference artifacts and comparison tables/plots.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing.Preprocessing import general_preprocessing
from src.regression.baseline import run_baseline_regression
from src.regression.tuned import run_tuned_regression
from src.utils.script_runner import run_model_script

REG_DIR = Path(__file__).resolve().parent


def _extract_untuned_row(
    model_name: str,
    family: str,
    feature_space: str,
    ns: dict,
    elapsed_sec: float,
) -> dict:
    cv_res = ns["cv_res"]
    row = {
        "model": model_name,
        "family": family,
        "variant": "Baseline",
        "feature_space": feature_space,
        "preprocessing": "Preprocessing.py (Leakage-Audited)",
        "cv_mae": round(float(-cv_res["test_mae"].mean()), 4),
        "cv_mse": round(float(-cv_res["test_mse"].mean()), 4),
        "cv_rmse": round(float(np.sqrt(-cv_res["test_mse"]).mean()), 4),
        "cv_r2": round(float(cv_res["test_r2"].mean()), 4),
        "test_mae": round(float(ns["mae"]), 4),
        "test_mse": round(float(ns["mse"]), 4),
        "test_rmse": round(float(ns["rmse"]), 4),
        "test_r2": round(float(ns["r2"]), 4),
        "runtime_sec": round(elapsed_sec, 2),
        "n_components": None,
        "explained_variance": None,
    }
    if "pca" in ns:
        pca_step = ns["pca"]
        row["n_components"] = int(pca_step.n_components_)
        row["explained_variance"] = round(float(np.sum(pca_step.explained_variance_ratio_)), 4)
    return row


def _extract_tuned_row(
    model_name: str,
    family: str,
    feature_space: str,
    ns: dict,
    elapsed_sec: float,
) -> tuple[dict, dict]:
    grid = ns["grid"]
    best_idx = ns["best_idx"]
    cv_res = ns["cv_res"]
    row = {
        "model": model_name,
        "family": family,
        "variant": "Tuned",
        "feature_space": feature_space,
        "preprocessing": "Preprocessing.py (Leakage-Audited)",
        "cv_mae": round(float(-cv_res["mean_test_mae"][best_idx]), 4),
        "cv_mse": round(float(-cv_res["mean_test_mse"][best_idx]), 4),
        "cv_rmse": round(float(np.sqrt(-cv_res["mean_test_mse"][best_idx])), 4),
        "cv_r2": round(float(cv_res["mean_test_r2"][best_idx]), 4),
        "test_mae": round(float(ns["mae"]), 4),
        "test_mse": round(float(ns["mse"]), 4),
        "test_rmse": round(float(ns["rmse"]), 4),
        "test_r2": round(float(ns["r2"]), 4),
        "runtime_sec": round(elapsed_sec, 2),
        "n_components": None,
        "explained_variance": None,
    }
    return row, grid.best_params_


def _parse_metric(text: str, label: str) -> float | None:
    m = re.search(rf"{re.escape(label)}:\s*([-+]?\d*\.?\d+)", text)
    return float(m.group(1)) if m else None


def run_regression_pipeline(
    artifact_dir: str = "artifacts",
    output_dir: str = "outputs",
    progress_cb=None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Execute all existing Task A regression scripts and save artifacts/tables/plots."""
    art_path = Path(artifact_dir)
    out_path = Path(output_dir)
    fig_path = out_path / "regression"
    art_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    # Clear stale regression artifacts before saving current ones
    for old_f in art_path.glob("reg_*.joblib"):
        old_f.unlink()

    def _notify(msg: str):
        print(msg)
        if progress_cb is not None:
            progress_cb(msg)

    df_clean = general_preprocessing()
    top_countries = sorted([c for c in df_clean["Country"].unique() if c != "Other"])

    rows = []
    best_params = {}
    artifacts_to_save = {}
    last_eval_preds = {}

    # 1. LinearRegression_BaseLine.py
    _notify("[Regression 1/8] Running src/regression/LinearRegression_BaseLine.py...")
    t0 = time.perf_counter()
    ns_lr, _ = run_model_script(REG_DIR / "LinearRegression_BaseLine.py")
    rows.append(_extract_untuned_row("LinearRegression_Baseline_Original", "LinearRegression", "Original", ns_lr, time.perf_counter() - t0))
    artifacts_to_save["linear_baseline_original"] = {"preprocessor": ns_lr["preprocessor"], "model": ns_lr["model"]}
    last_eval_preds["LinearRegression_Baseline_Original"] = (ns_lr["y_test"], ns_lr["model"].predict(ns_lr["X_test"]))

    # 2. LinearRegression_PCA.py
    _notify("[Regression 2/8] Running src/regression/LinearRegression_PCA.py...")
    t0 = time.perf_counter()
    ns_lr_pca, _ = run_model_script(REG_DIR / "LinearRegression_PCA.py")
    rows.append(_extract_untuned_row("LinearRegression_Baseline_PCA", "LinearRegression", "PCA", ns_lr_pca, time.perf_counter() - t0))
    lr_pca_pipe = Pipeline([("pca", ns_lr_pca["pca"]), ("reg", ns_lr_pca["model"])])
    artifacts_to_save["linear_baseline_pca"] = {"preprocessor": ns_lr_pca["preprocessor"], "model": lr_pca_pipe}
    last_eval_preds["LinearRegression_Baseline_PCA"] = (ns_lr_pca["y_test"], ns_lr_pca["model"].predict(ns_lr_pca["X_test_pca"]))

    # 3. DecisionTree_Baseline.py
    _notify("[Regression 3/8] Running src/regression/DecisionTree_Baseline.py...")
    t0 = time.perf_counter()
    ns_dt_b, _ = run_model_script(REG_DIR / "DecisionTree_Baseline.py")
    rows.append(_extract_untuned_row("DecisionTree_Baseline_Original", "DecisionTree", "Original", ns_dt_b, time.perf_counter() - t0))
    artifacts_to_save["dt_baseline_original"] = {"preprocessor": ns_dt_b["preprocessor"], "model": ns_dt_b["model"]}
    last_eval_preds["DecisionTree_Baseline_Original"] = (ns_dt_b["y_test"], ns_dt_b["model"].predict(ns_dt_b["X_test"]))

    # 4. DecisionTree_Tuned.py
    _notify("[Regression 4/8] Running src/regression/DecisionTree_Tuned.py...")
    t0 = time.perf_counter()
    ns_dt_t, _ = run_model_script(REG_DIR / "DecisionTree_Tuned.py")
    dt_row, dt_bp = _extract_tuned_row("DecisionTree_Tuned_Original", "DecisionTree", "Original", ns_dt_t, time.perf_counter() - t0)
    rows.append(dt_row)
    best_params["DecisionTree_Tuned_Original"] = dt_bp
    artifacts_to_save["dt_tuned_original"] = {"preprocessor": ns_dt_t["preprocessor"], "model": ns_dt_t["best_model"]}
    last_eval_preds["DecisionTree_Tuned_Original"] = (ns_dt_t["y_test"], ns_dt_t["best_model"].predict(ns_dt_t["X_test"]))

    # 5. NeuralNetReg.py (MLPRegressor Baseline)
    _notify("[Regression 5/8] Running src/regression/NeuralNetReg.py...")
    t0 = time.perf_counter()
    ns_mlp_b, _ = run_model_script(REG_DIR / "NeuralNetReg.py")
    rows.append(_extract_untuned_row("MLPRegressor_Baseline_Original", "MLPRegressor", "Original", ns_mlp_b, time.perf_counter() - t0))
    artifacts_to_save["mlp_baseline_original"] = {"preprocessor": ns_mlp_b["preprocessor"], "model": ns_mlp_b["model"]}
    last_eval_preds["MLPRegressor_Baseline_Original"] = (ns_mlp_b["y_test"], ns_mlp_b["model"].predict(ns_mlp_b["X_test"]))

    # 6. NeuralNetRegTuned.py (MLPRegressor Tuned)
    _notify("[Regression 6/8] Running src/regression/NeuralNetRegTuned.py...")
    t0 = time.perf_counter()
    ns_mlp_t, _ = run_model_script(REG_DIR / "NeuralNetRegTuned.py")
    mlp_row, mlp_bp = _extract_tuned_row("MLPRegressor_Tuned_Original", "MLPRegressor", "Original", ns_mlp_t, time.perf_counter() - t0)
    rows.append(mlp_row)
    best_params["MLPRegressor_Tuned_Original"] = mlp_bp
    artifacts_to_save["mlp_tuned_original"] = {"preprocessor": ns_mlp_t["preprocessor"], "model": ns_mlp_t["best_model"]}
    last_eval_preds["MLPRegressor_Tuned_Original"] = (ns_mlp_t["y_test"], ns_mlp_t["best_model"].predict(ns_mlp_t["X_test"]))

    # 7. baseline.py (RandomForestRegressor Baseline via src/preprocessing/preprocess.py)
    _notify("[Regression 7/8] Calling src/regression/baseline.py (RandomForest Baseline)...")
    t0 = time.perf_counter()
    buf_rf_b = io.StringIO()
    with contextlib.redirect_stdout(buf_rf_b):
        rf_baseline_pipe = run_baseline_regression()
    rf_b_text = buf_rf_b.getvalue()
    print(rf_b_text, end="")
    rows.append({
        "model": "RandomForest_Baseline_LegacyPrep",
        "family": "RandomForest",
        "variant": "Baseline",
        "feature_space": "Original",
        "preprocessing": "preprocess.py (Legacy)",
        "cv_mae": _parse_metric(rf_b_text, "Baseline MAE"),
        "cv_mse": _parse_metric(rf_b_text, "Baseline MSE"),
        "cv_rmse": _parse_metric(rf_b_text, "Baseline RMSE"),
        "cv_r2": _parse_metric(rf_b_text, "Baseline R2"),
        "test_mae": None,
        "test_mse": None,
        "test_rmse": None,
        "test_r2": None,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_components": None,
        "explained_variance": None,
    })
    artifacts_to_save["rf_baseline_legacy"] = {
        "preprocessor": rf_baseline_pipe.named_steps["preprocessor"],
        "model": rf_baseline_pipe.named_steps["regressor"],
    }

    # 8. tuned.py (RandomForestRegressor Tuned via src/preprocessing/preprocess.py)
    _notify("[Regression 8/8] Calling src/regression/tuned.py (RandomForest Tuned)...")
    t0 = time.perf_counter()
    buf_rf_t = io.StringIO()
    with contextlib.redirect_stdout(buf_rf_t):
        rf_tuned_pipe = run_tuned_regression()
    rf_t_text = buf_rf_t.getvalue()
    print(rf_t_text, end="")
    rows.append({
        "model": "RandomForest_Tuned_LegacyPrep",
        "family": "RandomForest",
        "variant": "Tuned",
        "feature_space": "Original",
        "preprocessing": "preprocess.py (Legacy)",
        "cv_mae": None,
        "cv_mse": None,
        "cv_rmse": None,
        "cv_r2": None,
        "test_mae": _parse_metric(rf_t_text, "Test MAE"),
        "test_mse": _parse_metric(rf_t_text, "Test MSE"),
        "test_rmse": _parse_metric(rf_t_text, "Test RMSE"),
        "test_r2": _parse_metric(rf_t_text, "Test R2"),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_components": None,
        "explained_variance": None,
    })
    best_params["RandomForest_Tuned_LegacyPrep"] = rf_tuned_pipe.named_steps["regressor"].get_params()
    artifacts_to_save["rf_tuned_legacy"] = {
        "preprocessor": rf_tuned_pipe.named_steps["preprocessor"],
        "model": rf_tuned_pipe.named_steps["regressor"],
    }

    # Save all artifacts with top_countries metadata
    for key, payload in artifacts_to_save.items():
        joblib.dump(
            {
                "preprocessor": payload["preprocessor"],
                "model": payload["model"],
                "top_countries": top_countries,
                "task": "regression",
            },
            art_path / f"reg_{key}_artifact.joblib",
        )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_path / "regression_results.csv", index=False)

    with open(out_path / "regression_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)

    # Select deployed model strictly among leakage-audited Preprocessing.py models by lowest CV RMSE
    audited_df = results_df[
        (results_df["preprocessing"] == "Preprocessing.py (Leakage-Audited)")
        & results_df["cv_rmse"].notna()
    ]
    best_row = audited_df.loc[audited_df["cv_rmse"].idxmin()]
    name_to_key = {
        "LinearRegression_Baseline_Original": "linear_baseline_original",
        "LinearRegression_Baseline_PCA": "linear_baseline_pca",
        "DecisionTree_Baseline_Original": "dt_baseline_original",
        "DecisionTree_Tuned_Original": "dt_tuned_original",
        "MLPRegressor_Baseline_Original": "mlp_baseline_original",
        "MLPRegressor_Tuned_Original": "mlp_tuned_original",
    }
    selected_key = name_to_key[str(best_row["model"])]
    selected_info = {
        "selected_model": str(best_row["model"]),
        "artifact_file": f"reg_{selected_key}_artifact.joblib",
        "selection_criterion": "Lowest 5-fold CV RMSE among leakage-audited Preprocessing.py models",
        "cv_rmse": float(best_row["cv_rmse"]),
        "cv_mae": float(best_row["cv_mae"]),
        "cv_r2": float(best_row["cv_r2"]),
        "test_rmse": float(best_row["test_rmse"]),
        "test_mae": float(best_row["test_mae"]),
        "test_r2": float(best_row["test_r2"]),
    }
    with open(out_path / "regression_selected_model.json", "w") as f:
        json.dump(selected_info, f, indent=2)

    # Plots
    _plot_regression_comparison(results_df, fig_path / "regression_comparison.png")
    y_test_sel, y_pred_sel = last_eval_preds[str(best_row["model"])]
    _plot_actual_vs_predicted(y_test_sel, y_pred_sel, str(best_row["model"]), fig_path / "regression_actual_vs_pred.png")

    return results_df, best_params, selected_info


def _plot_regression_comparison(df: pd.DataFrame, path: Path) -> None:
    plot_df = df[df["test_rmse"].notna()].sort_values("test_rmse", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#2b6cb0" if v == "Tuned" else "#90cdf4" for v in plot_df["variant"]]
    axes[0].barh(plot_df["model"], plot_df["test_rmse"], color=colors)
    axes[0].set_title("Regression Models: Test RMSE (Lower is Better)")
    axes[0].set_xlabel("RMSE (EUR)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(plot_df["model"], plot_df["test_r2"], color=colors)
    axes[1].set_title("Regression Models: Test R² (Higher is Better)")
    axes[1].set_xlabel("R² Score")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_actual_vs_predicted(y_test, y_pred, model_name: str, path: Path) -> None:
    y_test_arr = np.asarray(y_test)
    y_pred_arr = np.asarray(y_pred)
    residuals = y_test_arr - y_pred_arr

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(y_test_arr, y_pred_arr, s=8, alpha=0.35, color="#2b6cb0")
    lims = [0, min(550, float(max(y_test_arr.max(), y_pred_arr.max())))]
    axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Ideal Fit (y = x)")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_title(f"Actual vs. Predicted ADR ({model_name})")
    axes[0].set_xlabel("Actual ADR (EUR)")
    axes[0].set_ylabel("Predicted ADR (EUR)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].hist(residuals, bins=60, range=(-150, 150), color="#dd6b20", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title(f"Prediction Residuals Distribution ({model_name})")
    axes[1].set_xlabel("Residual (Actual - Predicted ADR)")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    res_df, _, sel = run_regression_pipeline()
    print("\n=== Regression Summary ===")
    print(res_df[["model", "cv_rmse", "cv_r2", "test_rmse", "test_mae", "test_r2"]].to_string(index=False))
    print("\nSelected Regression Model:", sel)
