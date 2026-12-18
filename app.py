"""Streamlit GUI for the CSE382 City Hotel (H2) End-to-End Machine Learning System.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.classification.classification_pipeline import run_classification_pipeline
from src.clustering.clustering_pipeline import run_clustering_pipeline
from src.data.eda import run_eda
from src.inference.predictor import (
    get_selected_artifact_name,
    list_artifacts,
    predict_classification,
    predict_cluster,
    predict_regression,
)
from src.preprocessing.Preprocessing import DATA_PATH
from src.regression.regression_pipeline import run_regression_pipeline

OUTPUTS_DIR = Path("outputs")
ARTIFACTS_DIR = Path("artifacts")

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
TOP_COUNTRIES = [
    "PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BRA",
    "BEL", "NLD", "USA", "CHE", "AUT", "CHN", "SWE", "Other",
]
MEALS = ["BB", "HB", "FB", "SC"]
MARKET_SEGMENTS = [
    "Online TA", "Offline TA/TO", "Groups", "Direct",
    "Corporate", "Complementary", "Aviation", "Undefined",
]
DIST_CHANNELS = ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
ROOM_TYPES = ["A", "B", "C", "D", "E", "F", "G"]
DEPOSIT_TYPES = ["No Deposit", "Non Refund", "Refundable"]
CUSTOMER_TYPES = ["Transient", "Transient-Party", "Contract", "Group"]

PRESETS = {
    "Custom": None,
    "Leisure Weekend Couple (Online TA)": {
        "LeadTime": 45, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
        "ArrivalDateWeekNumber": 28, "ArrivalDateDayOfMonth": 14,
        "StaysInWeekendNights": 2, "StaysInWeekNights": 1,
        "Adults": 2, "Children": 0, "Babies": 0,
        "Meal": "BB", "Country": "GBR", "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO", "ReservedRoomType": "A",
        "DepositType": "No Deposit", "CustomerType": "Transient",
        "IsRepeatedGuest": 0, "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0, "DaysInWaitingList": 0,
        "HasAgent": 1, "HasCompany": 0, "TotalOfSpecialRequests": 1, "ADR": 135.0,
    },
    "High-Risk Non-Refundable Group": {
        "LeadTime": 210, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
        "ArrivalDateWeekNumber": 33, "ArrivalDateDayOfMonth": 18,
        "StaysInWeekendNights": 1, "StaysInWeekNights": 3,
        "Adults": 2, "Children": 0, "Babies": 0,
        "Meal": "BB", "Country": "PRT", "MarketSegment": "Groups",
        "DistributionChannel": "TA/TO", "ReservedRoomType": "A",
        "DepositType": "Non Refund", "CustomerType": "Transient-Party",
        "IsRepeatedGuest": 0, "PreviousCancellations": 1,
        "PreviousBookingsNotCanceled": 0, "DaysInWaitingList": 12,
        "HasAgent": 1, "HasCompany": 0, "TotalOfSpecialRequests": 0, "ADR": 95.0,
    },
    "Corporate Repeat Traveler": {
        "LeadTime": 5, "ArrivalDateYear": 2017, "ArrivalDateMonth": "March",
        "ArrivalDateWeekNumber": 11, "ArrivalDateDayOfMonth": 15,
        "StaysInWeekendNights": 0, "StaysInWeekNights": 2,
        "Adults": 1, "Children": 0, "Babies": 0,
        "Meal": "BB", "Country": "PRT", "MarketSegment": "Corporate",
        "DistributionChannel": "Corporate", "ReservedRoomType": "D",
        "DepositType": "No Deposit", "CustomerType": "Transient",
        "IsRepeatedGuest": 1, "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 4, "DaysInWaitingList": 0,
        "HasAgent": 0, "HasCompany": 1, "TotalOfSpecialRequests": 2, "ADR": 115.0,
    },
}


def _load_json(path: Path) -> dict | None:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def _load_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def _load_raw_sample(nrows: int = 100) -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, nrows=nrows, na_values=["NULL", "       NULL", ""])


def _show_image_if_exists(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure `{path}` not generated yet. Run the corresponding pipeline to generate it.")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
        .kpi-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.5rem;
        }
        .kpi-label { font-size: 0.8rem; color: #475569; font-weight: 600; text-transform: uppercase; }
        .kpi-val { font-size: 1.45rem; color: #0f172a; font-weight: 700; margin-top: 0.15rem; }
        .winner-banner {
            background: linear-gradient(90deg, #eff6ff 0%, #f0fdf4 100%);
            color: #0f172a;
            border: 1px solid #cbd5e1;
            border-left: 5px solid #2563eb;
            border-radius: 8px;
            padding: 0.9rem 1.2rem;
            margin: 0.75rem 0 1.2rem 0;
            line-height: 1.65;
        }
        .winner-banner strong {
            color: #0f172a;
        }
        .winner-banner code {
            color: #1e3a8a;
            background: #dbeafe;
            padding: 0.12rem 0.4rem;
            border-radius: 4px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(col, label: str, value: str) -> None:
    col.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-val">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Overview & EDA
# ---------------------------------------------------------------------------
def render_eda_page() -> None:
    st.header("Dataset Overview & Exploratory Data Analysis (H2.csv)")
    st.caption("City Hotel (H2) booking dataset — 79,330 raw records, 31 source variables.")

    col_btn, _ = st.columns([1, 3])
    if col_btn.button("Run / Refresh EDA", type="primary"):
        with st.spinner("Running EDA and generating exploratory figures..."):
            run_eda()
        st.success("EDA completed and saved to outputs/.")

    summary = _load_json(OUTPUTS_DIR / "eda_summary.json")
    if not summary:
        st.warning("EDA results not found yet. Click **Run / Refresh EDA** above to generate them.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    _kpi_card(c1, "Raw Records", f"{summary['raw_rows']:,}")
    _kpi_card(c2, "Duplicates Removed", f"{summary['exact_duplicates_removed']:,}")
    _kpi_card(c3, "Cleaned Records", f"{summary['cleaned_rows']:,}")
    _kpi_card(c4, "Cancel Rate (Cleaned)", f"{summary['cancel_rate_cleaned'] * 100:.2f}%")
    _kpi_card(c5, "Mean ADR (Cleaned)", f"€{summary['adr_mean_cleaned']:.2f}")

    st.subheader("Data Quality & Cleaning Audit")
    q1, q2 = st.columns(2)
    with q1:
        miss_df = pd.DataFrame(
            [{"Column": k, "Raw Missing Count": v} for k, v in summary["missing_values_raw"].items()]
        )
        st.markdown("**Raw Missing / NULL Values**")
        st.dataframe(miss_df, width="stretch", hide_index=True)
    with q2:
        clean_audit = pd.DataFrame([
            {"Check": "Exact duplicate rows removed", "Count": summary["exact_duplicates_removed"]},
            {"Check": "Invalid 0-guest bookings removed", "Count": summary["zero_guest_rows_removed"]},
            {"Check": "Negative ADR rows removed", "Count": summary["negative_adr_rows_removed"]},
            {"Check": "Extreme ADR >= 5,000 EUR (filtered in Regression & Clustering)", "Count": summary["extreme_adr_ge_5000_in_clean"]},
        ])
        st.markdown("**Cleaning & Outlier Filter Summary**")
        st.dataframe(clean_audit, width="stretch", hide_index=True)

    tab_figs, tab_num, tab_cat, tab_raw = st.tabs([
        "Exploratory Figures", "Numeric Summary & Skewness", "Categorical Cardinality", "Raw Data Preview"
    ])
    with tab_figs:
        f1, f2 = st.columns(2)
        with f1:
            _show_image_if_exists(OUTPUTS_DIR / "eda" / "adr_distribution.png", "ADR Distribution & Outlier Boxplot")
            _show_image_if_exists(OUTPUTS_DIR / "eda" / "market_segment_cancel.png", "Market Segment Volume & Cancellation Rate")
            _show_image_if_exists(OUTPUTS_DIR / "eda" / "leadtime_and_deposit.png", "Lead Time & Deposit Type vs Cancellation")
        with f2:
            _show_image_if_exists(OUTPUTS_DIR / "eda" / "cancellation_balance.png", "Target Balance: IsCanceled")
            _show_image_if_exists(OUTPUTS_DIR / "eda" / "monthly_demand_adr.png", "Monthly Arrival Demand & Mean ADR")
            _show_image_if_exists(OUTPUTS_DIR / "eda" / "correlation_heatmap.png", "Numeric Feature Correlation Matrix")

    with tab_num:
        num_df = _load_csv(OUTPUTS_DIR / "eda_numeric_summary.csv")
        if num_df is not None:
            st.dataframe(num_df, width="stretch")
    with tab_cat:
        cat_df = _load_csv(OUTPUTS_DIR / "eda_categorical_summary.csv")
        if cat_df is not None:
            st.dataframe(cat_df, width="stretch", hide_index=True)
    with tab_raw:
        st.dataframe(_load_raw_sample(100), width="stretch")


# ---------------------------------------------------------------------------
# Page 2: Task A — Regression
# ---------------------------------------------------------------------------
def render_regression_page() -> None:
    st.header("Task A — Average Daily Rate (ADR) Regression")
    st.markdown(
        "**Prediction Point:** At booking creation (before arrival/check-in). "
        "Excludes `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, "
        "`BookingChanges`, `RequiredCarParkingSpaces`, and `ADR >= 5000` outliers."
    )

    if st.button("Run / Retrain Regression Pipeline", type="primary"):
        status = st.empty()
        with st.spinner("Training & tuning Regression models (Linear/Ridge, Decision Tree, Random Forest, MLP)..."):
            run_regression_pipeline(progress_cb=lambda m: status.info(m))
        st.success("Regression pipeline completed and artifacts saved.")

    reg_df = _load_csv(OUTPUTS_DIR / "regression_results.csv")
    sel = _load_json(OUTPUTS_DIR / "regression_selected_model.json")
    best_params = _load_json(OUTPUTS_DIR / "regression_best_params.json")

    if reg_df is None:
        st.warning("No regression results found. Click **Run / Retrain Regression Pipeline** or run `python main.py --task regression`.")
        return

    if sel:
        st.markdown(
            f"""
            <div class="winner-banner">
                <strong>Selected Regression Model:</strong> <code>{sel['selected_model']}</code><br/>
                <strong>Selection Criterion:</strong> {sel['selection_criterion']}<br/>
                <strong>CV RMSE:</strong> €{sel['cv_rmse']:.4f} &nbsp;|&nbsp;
                <strong>CV R²:</strong> {sel['cv_r2']:.4f} &nbsp;|&nbsp;
                <strong>Final Test RMSE:</strong> €{sel['test_rmse']:.4f} &nbsp;|&nbsp;
                <strong>Final Test MAE:</strong> €{sel['test_mae']:.4f} &nbsp;|&nbsp;
                <strong>Final Test R²:</strong> {sel['test_r2']:.4f}
            </div>
            """,
            unsafe_allow_html=True,
        )

    f1, f2 = st.columns(2)
    fams = f1.multiselect("Filter Model Family", sorted(reg_df["family"].unique()), default=sorted(reg_df["family"].unique()))
    spaces = f2.multiselect("Filter Feature Space", sorted(reg_df["feature_space"].unique()), default=sorted(reg_df["feature_space"].unique()))
    filtered = reg_df[reg_df["family"].isin(fams) & reg_df["feature_space"].isin(spaces)]

    st.subheader("Baseline vs. Tuned Model Comparison (5-Fold CV & Final Test)")
    st.dataframe(filtered, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        _show_image_if_exists(OUTPUTS_DIR / "regression" / "regression_comparison.png", "Regression Test RMSE & R² Comparison")
    with c2:
        _show_image_if_exists(OUTPUTS_DIR / "regression" / "regression_actual_vs_pred.png", "Actual vs Predicted ADR & Residual Distribution")

    if best_params:
        with st.expander("Inspect Tuned Hyperparameters (Regression)"):
            st.json(best_params)


# ---------------------------------------------------------------------------
# Page 3: Task B — Classification
# ---------------------------------------------------------------------------
def render_classification_page() -> None:
    st.header("Task B — Booking Cancellation (IsCanceled) Classification")
    st.markdown(
        "**Prediction Point:** At booking creation (before arrival). "
        "`ADR` is retained as a booking-time predictor; post-booking/arrival fields "
        "(`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces`) are removed."
    )

    if st.button("Run / Retrain Classification Pipeline", type="primary"):
        status = st.empty()
        with st.spinner("Training & tuning Classification models (Decision Tree, Logistic Regression, Random Forest across Original, PCA, LDA)..."):
            run_classification_pipeline(progress_cb=lambda m: status.info(m))
        st.success("Classification pipeline completed and artifacts saved.")

    clf_df = _load_csv(OUTPUTS_DIR / "classification_results.csv")
    sel = _load_json(OUTPUTS_DIR / "classification_selected_model.json")
    best_params = _load_json(OUTPUTS_DIR / "classification_best_params.json")
    cm_map = _load_json(OUTPUTS_DIR / "classification_confusion_matrices.json")

    if clf_df is None:
        st.warning("No classification results found. Click **Run / Retrain Classification Pipeline** or run `python main.py --task classification`.")
        return

    if sel:
        st.markdown(
            f"""
            <div class="winner-banner">
                <strong>Selected Classification Model:</strong> <code>{sel['selected_model']}</code><br/>
                <strong>Selection Criterion:</strong> {sel['selection_criterion']}<br/>
                <strong>CV F1:</strong> {sel['cv_f1_mean']:.4f} &nbsp;|&nbsp;
                <strong>CV ROC-AUC:</strong> {sel['cv_roc_auc_mean']:.4f} &nbsp;|&nbsp;
                <strong>Test Accuracy:</strong> {sel['test_accuracy']:.4f} &nbsp;|&nbsp;
                <strong>Test Precision:</strong> {sel['test_precision']:.4f} &nbsp;|&nbsp;
                <strong>Test Recall:</strong> {sel['test_recall']:.4f} &nbsp;|&nbsp;
                <strong>Test F1:</strong> {sel['test_f1']:.4f} &nbsp;|&nbsp;
                <strong>Test ROC-AUC:</strong> {sel['test_roc_auc']:.4f}
            </div>
            """,
            unsafe_allow_html=True,
        )

    spaces = st.multiselect(
        "Filter Feature Space (Original / PCA / LDA)",
        sorted(clf_df["feature_space"].unique()),
        default=sorted(clf_df["feature_space"].unique()),
    )
    st.subheader("18-Model Comparison Table (Baseline vs. Tuned × Original / PCA / LDA)")
    st.dataframe(clf_df[clf_df["feature_space"].isin(spaces)], width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        _show_image_if_exists(OUTPUTS_DIR / "classification" / "classification_comparison.png", "Classification Test F1 & ROC-AUC")
    with c2:
        _show_image_if_exists(OUTPUTS_DIR / "classification" / "roc_curves.png", "ROC Curves (Tuned Models)")

    st.subheader("Confusion Matrix Inspector & PCA Variance")
    cm_col, pca_col = st.columns(2)
    with cm_col:
        if cm_map:
            chosen_m = st.selectbox("Select Model to Inspect Confusion Matrix", list(cm_map.keys()))
            cm = np.array(cm_map[chosen_m])
            fig, ax = plt.subplots(figsize=(4.8, 4))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred: 0 (Stay)", "Pred: 1 (Cancel)"])
            ax.set_yticklabels(["Actual: 0 (Stay)", "Actual: 1 (Cancel)"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=12, fontweight="bold")
            ax.set_title(f"Confusion Matrix: {chosen_m}")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Confusion matrices will appear after running `python main.py --task classification`.")

    with pca_col:
        _show_image_if_exists(OUTPUTS_DIR / "pca_explained_variance.png", "PCA Cumulative Explained Variance (95% Threshold)")

    if best_params:
        with st.expander("Inspect Tuned Hyperparameters (Classification)"):
            st.json(best_params)


# ---------------------------------------------------------------------------
# Page 4: Task C — Clustering
# ---------------------------------------------------------------------------
def render_clustering_page() -> None:
    st.header("Task C — Unsupervised Clustering")
    st.markdown(
        "Discovers natural booking & customer segments from **18 leakage-free booking-time attributes** "
        "(zero outcome labels supplied to algorithms or Optuna optimization)."
    )

    if st.button("Run / Retrain Clustering Pipeline", type="primary"):
        status = st.empty()
        with st.spinner("Running Baseline & Optuna-Optimized K-Means, GMM, Agglomerative, and DBSCAN..."):
            run_clustering_pipeline(progress_cb=lambda m: status.info(m))
        st.success("Clustering pipeline completed and artifacts/figures saved.")

    clu_df = _load_csv(OUTPUTS_DIR / "clustering_results.csv")
    prof_df = _load_csv(OUTPUTS_DIR / "clustering_profiles.csv")
    best_params = _load_json(OUTPUTS_DIR / "clustering_best_params.json")

    if clu_df is None:
        st.warning("No clustering results found. Click **Run / Retrain Clustering Pipeline** or run `python main.py --task clustering`.")
        return

    st.subheader("Clustering Comparison (Baseline vs. Optuna-Optimized)")
    st.dataframe(clu_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        _show_image_if_exists(OUTPUTS_DIR / "clustering" / "clustering_comparison.png", "Silhouette & Davies-Bouldin Comparison")
        _show_image_if_exists(OUTPUTS_DIR / "clustering" / "kmeans_elbow_silhouette.png", "K-Means Cluster Count Investigation (k=2..10)")
        _show_image_if_exists(OUTPUTS_DIR / "clustering" / "gmm_k_selection.png", "GMM Cluster Count Investigation (k=2..8)")
    with c2:
        _show_image_if_exists(OUTPUTS_DIR / "clustering" / "clustering_pca_2d.png", "2D PCA Projections of Discovered Clusters")
        _show_image_if_exists(OUTPUTS_DIR / "clustering" / "dendrogram_ward.png", "Ward Hierarchical Dendrogram (Stratified Sample)")

    km_scan_df = _load_csv(OUTPUTS_DIR / "kmeans_k_scan.csv")
    gmm_scan_df = _load_csv(OUTPUTS_DIR / "gmm_k_scan.csv")
    if km_scan_df is not None or gmm_scan_df is not None:
        st.subheader("Cluster Count (k) Experimental Trials — K-Means & GMM")
        k1, k2 = st.columns(2)
        if km_scan_df is not None:
            with k1:
                st.markdown("**K-Means (`k = 2..10`)**")
                st.dataframe(km_scan_df, width="stretch", hide_index=True)
        if gmm_scan_df is not None:
            with k2:
                st.markdown("**GMM (`k = 2..8`)**")
                st.dataframe(gmm_scan_df, width="stretch", hide_index=True)

    if prof_df is not None:
        st.subheader("Cluster Interpretation & Segment Profiles")
        alg_pick = st.selectbox("Select Algorithm Profile", sorted(prof_df["algorithm"].unique()))
        st.dataframe(prof_df[prof_df["algorithm"] == alg_pick], width="stretch", hide_index=True)

    if best_params:
        with st.expander("Inspect Optimized Clustering Parameters (Optuna)"):
            st.json(best_params)


# ---------------------------------------------------------------------------
# Page 5: Dimensionality Reduction (PCA & LDA)
# ---------------------------------------------------------------------------
def render_dim_reduction_page() -> None:
    st.header("Dimensionality Reduction — PCA & LDA Comparison (Section 9)")
    st.markdown(
        "Compares supervised model performance across **Original**, **PCA (95% variance)**, "
        "and **LDA (1 discriminant component for binary classification)** feature representations."
    )

    _show_image_if_exists(OUTPUTS_DIR / "pca_explained_variance.png", "PCA Cumulative Explained Variance (95% Threshold)")

    clf_df = _load_csv(OUTPUTS_DIR / "classification_results.csv")
    reg_df = _load_csv(OUTPUTS_DIR / "regression_results.csv")
    if clf_df is not None:
        st.subheader("Classification: Original vs. PCA vs. LDA")
        st.dataframe(
            clf_df[["model", "feature_space", "n_components", "explained_variance", "cv_f1_mean", "test_f1", "test_roc_auc"]],
            width="stretch",
            hide_index=True,
        )
    if reg_df is not None:
        pca_reg = reg_df[reg_df["family"] == "LinearRegression"]
        st.subheader("Regression: Original vs. PCA")
        st.dataframe(
            pca_reg[["model", "feature_space", "n_components", "explained_variance", "cv_rmse", "test_rmse", "test_r2"]],
            width="stretch",
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# Page 6: Live Inference
# ---------------------------------------------------------------------------
def _build_artifact_display_maps(
    reg_sel: dict | None,
    clf_sel: dict | None,
    clu_sel: dict | None,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Map artifact filenames to human-readable labels with ★ BEST badges and key metrics."""
    reg_labels: dict[str, str] = {}
    reg_df = _load_csv(OUTPUTS_DIR / "regression_results.csv")
    reg_key_map = {
        "LinearRegression_Baseline_Original": "reg_linear_baseline_original_artifact.joblib",
        "LinearRegression_Baseline_PCA": "reg_linear_baseline_pca_artifact.joblib",
        "DecisionTree_Baseline_Original": "reg_dt_baseline_original_artifact.joblib",
        "DecisionTree_Tuned_Original": "reg_dt_tuned_original_artifact.joblib",
        "MLPRegressor_Baseline_Original": "reg_mlp_baseline_original_artifact.joblib",
        "MLPRegressor_Tuned_Original": "reg_mlp_tuned_original_artifact.joblib",
        "RandomForest_Baseline_LegacyPrep": "reg_rf_baseline_legacy_artifact.joblib",
        "RandomForest_Tuned_LegacyPrep": "reg_rf_tuned_legacy_artifact.joblib",
    }
    best_reg = reg_sel.get("artifact_file") if reg_sel else None
    if reg_df is not None:
        for _, row in reg_df.iterrows():
            art = reg_key_map.get(str(row["model"]))
            if art:
                prefix = "★ BEST | " if art == best_reg else ""
                cv_str = f"CV RMSE €{row['cv_rmse']:.2f}" if pd.notna(row["cv_rmse"]) else "Legacy Prep"
                r2_str = f"R² {row['test_r2']:.3f}" if pd.notna(row["test_r2"]) else "CV-only"
                reg_labels[art] = f"{prefix}{row['model']} ({cv_str}, {r2_str})"

    clf_labels: dict[str, str] = {}
    clf_df = _load_csv(OUTPUTS_DIR / "classification_results.csv")
    clf_prefix_map = {"DecisionTree": "dt", "LogisticRegression": "lr", "RandomForest": "rf"}
    best_clf = clf_sel.get("artifact_file") if clf_sel else None
    if clf_df is not None:
        for _, row in clf_df.iterrows():
            parts = str(row["model"]).split("_")
            if len(parts) == 3 and parts[0] in clf_prefix_map:
                art = f"{clf_prefix_map[parts[0]]}_{parts[1].lower()}_{parts[2].lower()}_artifact.joblib"
                prefix = "★ BEST | " if art == best_clf else ""
                clf_labels[art] = f"{prefix}{row['model']} (CV F1 {row['cv_f1_mean']:.3f}, AUC {row['test_roc_auc']:.3f})"

    clu_labels: dict[str, str] = {}
    clu_df = _load_csv(OUTPUTS_DIR / "clustering_results.csv")
    clu_key_map = {
        ("KMeans", "Baseline"): "cluster_kmeans_baseline_artifact.joblib",
        ("KMeans", "Tuned (Optuna)"): "cluster_kmeans_tuned_artifact.joblib",
        ("GMM", "Baseline"): "cluster_gmm_baseline_artifact.joblib",
        ("GMM", "Tuned (Optuna)"): "cluster_gmm_tuned_artifact.joblib",
        ("Agglomerative", "Baseline"): "cluster_agglomerative_baseline_artifact.joblib",
        ("Agglomerative", "Tuned (Optuna)"): "cluster_agglomerative_tuned_artifact.joblib",
        ("DBSCAN", "Baseline"): "cluster_dbscan_baseline_artifact.joblib",
        ("DBSCAN", "Tuned (Optuna)"): "cluster_dbscan_tuned_artifact.joblib",
    }
    best_clu_full = clu_sel.get("artifact_file") if clu_sel else None
    best_clu_overall = clu_sel.get("best_overall_artifact_file") if clu_sel else None
    if clu_df is not None:
        for _, row in clu_df.iterrows():
            art = clu_key_map.get((str(row["algorithm"]), str(row["variant"])))
            if art:
                if art == best_clu_overall and art != best_clu_full:
                    prefix = "★ BEST (Highest Silhouette) | "
                elif art == best_clu_full:
                    prefix = "★ BEST (Full Dataset) | "
                else:
                    prefix = ""
                clu_labels[art] = f"{prefix}{row['algorithm']} {row['variant']} (Sil {row['silhouette']:.3f})"

    return reg_labels, clf_labels, clu_labels


def _prioritize_artifacts(files: list[str], preferred: list[str | None]) -> list[str]:
    ordered = [f for f in preferred if f and f in files]
    return ordered + [f for f in files if f not in ordered]


def render_inference_page() -> None:
    st.header("Live Booking Inference (Saved Artifacts)")
    st.caption("Loads pre-trained preprocessors and models directly from `artifacts/` without retraining.")

    avail = list_artifacts()
    if not avail["regression"] and not avail["classification"]:
        st.error(
            "No saved model artifacts found in `artifacts/`. Please run `python main.py --task all` "
            "or use the **Train & Artifacts** tab first."
        )
        return

    reg_sel = _load_json(OUTPUTS_DIR / "regression_selected_model.json")
    clf_sel = _load_json(OUTPUTS_DIR / "classification_selected_model.json")
    clu_sel = _load_json(OUTPUTS_DIR / "clustering_selected_model.json")
    reg_labels, clf_labels, clu_labels = _build_artifact_display_maps(reg_sel, clf_sel, clu_sel)

    # Highlight the selected best models per task
    st.subheader("Recommended Best Models for Inference")
    b1, b2, b3 = st.columns(3)
    if reg_sel:
        b1.success(
            f"**Task A (Regression — ★ BEST):** `{reg_sel['selected_model']}`\n\n"
            f"CV RMSE: €{reg_sel['cv_rmse']:.2f} | Test R²: {reg_sel['test_r2']:.4f}"
        )
    if clf_sel:
        b2.success(
            f"**Task B (Classification — ★ BEST):** `{clf_sel['selected_model']}`\n\n"
            f"CV F1: {clf_sel['cv_f1_mean']:.4f} | Test ROC-AUC: {clf_sel['test_roc_auc']:.4f}"
        )
    if clu_sel:
        b3.success(
            f"**Task C (Clustering — ★ BEST):** `{clu_sel['selected_model']}` (Full Data, Sil {clu_sel['silhouette']:.4f})\n\n"
            f"Highest Silhouette (10k): `{clu_sel['best_overall_model']}` (Sil {clu_sel['best_overall_silhouette']:.4f})"
        )

    # Visible Artifact Selectors (defaulting to ★ BEST per task)
    st.subheader("Select Models & Booking Preset")
    default_reg = get_selected_artifact_name("regression")
    default_clf = get_selected_artifact_name("classification")
    default_clu = get_selected_artifact_name("clustering")

    reg_options = _prioritize_artifacts(avail["regression"], [default_reg])
    clf_options = _prioritize_artifacts(avail["classification"], [default_clf])
    clu_options = _prioritize_artifacts(
        avail["clustering"],
        [default_clu, clu_sel.get("best_overall_artifact_file") if clu_sel else None],
    )

    a1, a2, a3 = st.columns(3)
    reg_choice = a1.selectbox(
        "Regression Model (Task A)",
        reg_options,
        index=0,
        format_func=lambda f: reg_labels.get(f, f),
    ) if reg_options else None

    clf_choice = a2.selectbox(
        "Classification Model (Task B)",
        clf_options,
        index=0,
        format_func=lambda f: clf_labels.get(f, f),
    ) if clf_options else None

    clu_choice = a3.selectbox(
        "Clustering Model (Task C)",
        clu_options,
        index=0,
        format_func=lambda f: clu_labels.get(f, f),
    ) if clu_options else None

    # Preset selector
    preset_name = st.selectbox("Load Sample Booking Preset (or customize below)", list(PRESETS.keys()))
    defaults = PRESETS[preset_name] or PRESETS["Leisure Weekend Couple (Online TA)"]

    with st.form("booking_inference_form"):
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown("**Stay & Arrival**")
            lead_time = st.number_input("Lead Time (days)", min_value=0, max_value=800, value=int(defaults["LeadTime"]))
            arr_year = st.selectbox("Arrival Year", [2015, 2016, 2017], index=[2015, 2016, 2017].index(defaults["ArrivalDateYear"]))
            arr_month = st.selectbox("Arrival Month", MONTH_NAMES, index=MONTH_NAMES.index(defaults["ArrivalDateMonth"]))
            arr_week = st.number_input("Arrival Week Number", min_value=1, max_value=53, value=int(defaults["ArrivalDateWeekNumber"]))
            arr_day = st.number_input("Arrival Day of Month", min_value=1, max_value=31, value=int(defaults["ArrivalDateDayOfMonth"]))
            wknd_nights = st.number_input("Weekend Nights", min_value=0, max_value=30, value=int(defaults["StaysInWeekendNights"]))
            week_nights = st.number_input("Weekday Nights", min_value=0, max_value=60, value=int(defaults["StaysInWeekNights"]))

        with c2:
            st.markdown("**Guests & Room**")
            adults = st.number_input("Adults", min_value=1, max_value=10, value=int(defaults["Adults"]))
            children = st.number_input("Children", min_value=0, max_value=10, value=int(defaults["Children"]))
            babies = st.number_input("Babies", min_value=0, max_value=5, value=int(defaults["Babies"]))
            room_type = st.selectbox("Reserved Room Type", ROOM_TYPES, index=ROOM_TYPES.index(defaults["ReservedRoomType"]))
            meal = st.selectbox("Meal Package", MEALS, index=MEALS.index(defaults["Meal"]))
            special_req = st.number_input("Special Requests", min_value=0, max_value=10, value=int(defaults["TotalOfSpecialRequests"]))

        with c3:
            st.markdown("**Channel & Deposit**")
            country = st.selectbox("Country", TOP_COUNTRIES, index=TOP_COUNTRIES.index(defaults["Country"]))
            segment = st.selectbox("Market Segment", MARKET_SEGMENTS, index=MARKET_SEGMENTS.index(defaults["MarketSegment"]))
            channel = st.selectbox("Distribution Channel", DIST_CHANNELS, index=DIST_CHANNELS.index(defaults["DistributionChannel"]))
            deposit = st.selectbox("Deposit Type", DEPOSIT_TYPES, index=DEPOSIT_TYPES.index(defaults["DepositType"]))
            cust_type = st.selectbox("Customer Type", CUSTOMER_TYPES, index=CUSTOMER_TYPES.index(defaults["CustomerType"]))

        with c4:
            st.markdown("**History & Rate**")
            repeated = st.selectbox("Repeated Guest", [0, 1], index=int(defaults["IsRepeatedGuest"]))
            prev_cancel = st.number_input("Previous Cancellations", min_value=0, max_value=50, value=int(defaults["PreviousCancellations"]))
            prev_not_cancel = st.number_input("Previous Non-Canceled", min_value=0, max_value=100, value=int(defaults["PreviousBookingsNotCanceled"]))
            wait_days = st.number_input("Days in Waiting List", min_value=0, max_value=500, value=int(defaults["DaysInWaitingList"]))
            has_agent = st.checkbox("Booked via Travel Agent", value=bool(defaults["HasAgent"]))
            has_company = st.checkbox("Booked via Company", value=bool(defaults["HasCompany"]))
            adr_input = st.number_input("ADR (EUR) — for Classification & Clustering", min_value=0.0, max_value=2000.0, value=float(defaults["ADR"]), step=5.0)
            use_pred_adr = st.checkbox("Use Predicted ADR for Classification/Clustering", value=False)

        submitted = st.form_submit_button("Predict ADR, Cancellation Risk & Customer Segment", type="primary")

    if submitted:
        booking = {
            "LeadTime": lead_time,
            "ArrivalDateYear": arr_year,
            "ArrivalDateMonth": arr_month,
            "ArrivalDateWeekNumber": arr_week,
            "ArrivalDateDayOfMonth": arr_day,
            "StaysInWeekendNights": wknd_nights,
            "StaysInWeekNights": week_nights,
            "Adults": adults,
            "Children": children,
            "Babies": babies,
            "Meal": meal,
            "Country": country,
            "MarketSegment": segment,
            "DistributionChannel": channel,
            "IsRepeatedGuest": repeated,
            "PreviousCancellations": prev_cancel,
            "PreviousBookingsNotCanceled": prev_not_cancel,
            "ReservedRoomType": room_type,
            "DepositType": deposit,
            "DaysInWaitingList": wait_days,
            "CustomerType": cust_type,
            "HasAgent": int(has_agent),
            "HasCompany": int(has_company),
            "TotalOfSpecialRequests": special_req,
            "ADR": adr_input,
        }

        r_col, c_col, s_col = st.columns(3)

        if reg_choice:
            reg_res = predict_regression(booking, artifact_name=reg_choice)
            if use_pred_adr:
                booking["ADR"] = reg_res["predicted_adr"]
            with r_col:
                st.subheader("Task A: Predicted ADR")
                st.metric("Average Daily Rate", f"€{reg_res['predicted_adr']:.2f}")
                st.caption(f"Artifact: `{reg_res['artifact_used']}`")

        if clf_choice:
            clf_res = predict_classification(booking, artifact_name=clf_choice)
            with c_col:
                st.subheader("Task B: Cancellation Risk")
                prob = clf_res["cancellation_probability"]
                st.metric(
                    "Prediction",
                    clf_res["prediction_label"],
                    delta=f"{prob * 100:.1f}% cancel probability" if prob is not None else None,
                    delta_color="inverse" if clf_res["predicted_is_canceled"] == 1 else "normal",
                )
                if prob is not None:
                    st.progress(min(max(prob, 0.0), 1.0))
                st.caption(f"Artifact: `{clf_res['artifact_used']}`")

        if clu_choice:
            clu_res = predict_cluster(booking, artifact_name=clu_choice)
            with s_col:
                st.subheader("Task C: Customer Segment")
                st.metric("Assigned Segment", clu_res["cluster_label"])
                st.caption(f"Artifact: `{clu_res['artifact_used']}`")
                prof_df = _load_csv(OUTPUTS_DIR / "clustering_profiles.csv")
                if prof_df is not None:
                    if "kmeans" in clu_choice:
                        alg_prefix = "KMeans"
                    elif "gmm" in clu_choice:
                        alg_prefix = "GMM"
                    elif "agglomerative" in clu_choice:
                        alg_prefix = "Agglomerative"
                    else:
                        alg_prefix = "DBSCAN"
                    match = prof_df[
                        prof_df["algorithm"].str.startswith(alg_prefix)
                        & (prof_df["cluster"] == clu_res["cluster_id"])
                    ]
                    if not match.empty:
                        row = match.iloc[0]
                        st.info(
                            f"**Segment Profile:** Share {row['share_pct']}% | "
                            f"Mean ADR €{row['ADR']} | Mean LeadTime {row['LeadTime']}d | "
                            f"Top Segment: {row['TopMarketSegment']}"
                        )


# ---------------------------------------------------------------------------
# Page 6: Leakage Audit & Methodology
# ---------------------------------------------------------------------------
def render_leakage_page() -> None:
    st.header("Leakage Audit & Experimental Integrity (Section 16)")
    st.markdown(
        "All three tasks enforce a strict **pre-arrival / booking-creation prediction point** "
        "and fit all data-dependent transformations (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, "
        "`PCA`, `LDA`, and hyperparameter search) strictly inside training folds."
    )

    audit_rows = [
        {
            "Source Variable": "ReservationStatus",
            "Task A (ADR)": "Dropped (Leakage)",
            "Task B (IsCanceled)": "Dropped (Leakage)",
            "Task C (Clustering)": "Dropped (Leakage)",
            "Justification": "Directly encodes final booking outcome (Check-Out / Canceled / No-Show) known only after stay/cancellation.",
        },
        {
            "Source Variable": "ReservationStatusDate",
            "Task A (ADR)": "Dropped (Leakage)",
            "Task B (IsCanceled)": "Dropped (Leakage)",
            "Task C (Clustering)": "Dropped (Leakage)",
            "Justification": "Timestamp of last status change; reveals whether status finalized before arrival (canceled) or post-checkout.",
        },
        {
            "Source Variable": "AssignedRoomType",
            "Task A (ADR)": "Dropped (Leakage)",
            "Task B (IsCanceled)": "Dropped (Leakage)",
            "Task C (Clustering)": "Dropped (Leakage)",
            "Justification": "Room ultimately assigned at check-in; upgrades/changes relative to ReservedRoomType leak arrival and rate adjustments.",
        },
        {
            "Source Variable": "BookingChanges",
            "Task A (ADR)": "Dropped (Leakage)",
            "Task B (IsCanceled)": "Dropped (Leakage)",
            "Task C (Clustering)": "Dropped (Leakage)",
            "Justification": "Accumulates across the entire lifecycle up to check-in or cancellation (not fixed at booking creation).",
        },
        {
            "Source Variable": "RequiredCarParkingSpaces",
            "Task A (ADR)": "Dropped (Leakage)",
            "Task B (IsCanceled)": "Dropped (Leakage)",
            "Task C (Clustering)": "Dropped (Leakage)",
            "Justification": "Parking spaces are allocated predominantly at arrival/check-in, acting as a strong indirect non-cancellation proxy.",
        },
        {
            "Source Variable": "IsCanceled",
            "Task A (ADR)": "Dropped (Leakage)",
            "Task B (IsCanceled)": "Target (y)",
            "Task C (Clustering)": "Dropped (Unsupervised)",
            "Justification": "Post-booking outcome; excluded from ADR prediction and strictly withheld from clustering & Optuna objectives.",
        },
        {
            "Source Variable": "ADR",
            "Task A (ADR)": "Target (y)",
            "Task B (IsCanceled)": "Kept (Predictor)",
            "Task C (Clustering)": "Kept (Feature)",
            "Justification": "Quoted rate is known at booking time and is valid for cancellation prediction and customer segmentation.",
        },
        {
            "Source Variable": "Agent / Company",
            "Task A (ADR)": "HasAgent / HasCompany",
            "Task B (IsCanceled)": "HasAgent / HasCompany",
            "Task C (Clustering)": "HasAgent / HasCompany",
            "Justification": "High-cardinality nullable IDs converted to binary presence flags to avoid sparse ID memorization.",
        },
    ]
    st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    st.subheader("Pipeline & Validation Separation")
    st.markdown(
        """
        1. **Shared Cleaning Only (`general_preprocessing`)**: Strips whitespace, removes exact duplicates (`25,902`), filters invalid bookings (`total_guests <= 0` or `ADR < 0`), caps `Country` to top 15 + `Other`, and derives `ArrivalMonthNum`, `TotalNights`, `TotalGuests`, `HasAgent`, and `HasCompany`.
        2. **Hold-Out Split Before Fitting**: `train_test_split(..., test_size=0.2, random_state=42)` (stratified on `IsCanceled` for Classification).
        3. **In-Fold Preprocessing & Dimensionality Reduction**: `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) is fitted strictly on `X_train`; `PCA` and `LDA` sit inside `sklearn.pipeline.Pipeline` during `cross_validate` and `GridSearchCV`/`RandomizedSearchCV`.
        4. **Model Selection Rule**: Final models are selected strictly using 5-fold CV validation metrics (`cv_rmse` for Regression, `cv_f1_mean` for Classification, unsupervised Silhouette/DBI for Clustering) — never by inspecting test-set performance.
        """
    )


# ---------------------------------------------------------------------------
# Page 7: Train & Manage Artifacts
# ---------------------------------------------------------------------------
def render_artifacts_page() -> None:
    st.header("Train Pipelines & Inspect Saved Artifacts")
    st.markdown(
        "Regenerate all models, fitted preprocessors, PCA/LDA transformers, evaluation tables, and figures locally. "
        "Remember: `artifacts/` and `*.joblib` are excluded from the submission ZIP per project rules, and generated locally for the live demonstration."
    )

    if st.button("Run Full End-to-End Pipeline (EDA + Regression + Classification + Clustering)", type="primary"):
        log_box = st.empty()
        with st.spinner("Running complete ML pipeline... This may take a few minutes."):
            log_box.info("Step 1/4: Running EDA...")
            run_eda()
            log_box.info("Step 2/4: Running Task A (Regression)...")
            run_regression_pipeline(progress_cb=lambda m: log_box.info(m))
            log_box.info("Step 3/4: Running Task B (Classification)...")
            run_classification_pipeline(progress_cb=lambda m: log_box.info(m))
            log_box.info("Step 4/4: Running Task C (Clustering)...")
            run_clustering_pipeline(progress_cb=lambda m: log_box.info(m))
        st.success("All pipelines completed successfully! All artifacts and outputs are up to date.")

    st.subheader("Saved Inference Artifacts (`artifacts/`)")
    if ARTIFACTS_DIR.exists():
        art_files = sorted(ARTIFACTS_DIR.glob("*.joblib"))
        if art_files:
            art_df = pd.DataFrame([
                {"Artifact File": f.name, "Size (KB)": round(f.stat().st_size / 1024, 1)}
                for f in art_files
            ])
            st.dataframe(art_df, width="stretch", hide_index=True)
        else:
            st.info("`artifacts/` is empty.")
    else:
        st.info("`artifacts/` directory does not exist yet.")


# ---------------------------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="CSE382 — City Hotel (H2) ML System",
        page_icon="🏨",
        layout="wide",
    )
    _inject_styles()

    st.sidebar.title("City Hotel (H2) ML")
    st.sidebar.caption("CSE382 End-to-End ML Project")
    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Overview & EDA",
            "2. Task A — Regression (ADR)",
            "3. Task B — Classification (IsCanceled)",
            "4. Task C — Clustering",
            "5. PCA & LDA Comparison",
            "6. Live Inference (Predict)",
            "7. Leakage Audit & Integrity",
            "8. Train & Manage Artifacts",
        ],
    )

    avail = list_artifacts()
    st.sidebar.divider()
    st.sidebar.markdown("**Saved Artifacts Status**")
    st.sidebar.write(f"Regression: `{len(avail['regression'])}` models")
    st.sidebar.write(f"Classification: `{len(avail['classification'])}` models")
    st.sidebar.write(f"Clustering: `{len(avail['clustering'])}` models")

    if page.startswith("1."):
        render_eda_page()
    elif page.startswith("2."):
        render_regression_page()
    elif page.startswith("3."):
        render_classification_page()
    elif page.startswith("4."):
        render_clustering_page()
    elif page.startswith("5."):
        render_dim_reduction_page()
    elif page.startswith("6."):
        render_inference_page()
    elif page.startswith("7."):
        render_leakage_page()
    elif page.startswith("8."):
        render_artifacts_page()


if __name__ == "__main__":
    main()
