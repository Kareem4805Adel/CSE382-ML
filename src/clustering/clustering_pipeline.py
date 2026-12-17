"""Unified Task C (Unsupervised Clustering) pipeline calling the team's clustering scripts directly.

Does NOT re-create or alter the clustering scripts' implementations: executes each
script in src/clustering/ as-is, extracts its fitted model/labels, preprocessor,
Optuna trials, and unsupervised metrics, then saves reusable .joblib artifacts,
cluster profiles, and figures.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score

from src.clustering.cluster_wrappers import AgglomerativePredictor, DBSCANPredictor
from src.preprocessing.Preprocessing import apply_pca, general_preprocessing
from src.utils.script_runner import run_model_script

CLU_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42


def _profile_clusters(df_raw: pd.DataFrame, labels: np.ndarray, alg_name: str) -> pd.DataFrame:
    df_tmp = df_raw.copy()
    df_tmp["Cluster"] = labels
    num_cols = [
        "LeadTime", "TotalNights", "TotalGuests", "ADR",
        "TotalOfSpecialRequests", "IsRepeatedGuest", "PreviousCancellations",
    ]
    rows = []
    for c in sorted(set(labels)):
        sub = df_tmp[df_tmp["Cluster"] == c]
        row = {
            "algorithm": alg_name,
            "cluster": int(c),
            "label": "Noise (-1)" if c == -1 else f"Cluster {c}",
            "count": int(len(sub)),
            "share_pct": round(float(len(sub) / len(df_tmp) * 100), 2),
        }
        for col in num_cols:
            row[col] = round(float(sub[col].mean()), 2)
        row["TopMarketSegment"] = str(sub["MarketSegment"].mode().iloc[0])
        row["TopCustomerType"] = str(sub["CustomerType"].mode().iloc[0])
        row["TopDepositType"] = str(sub["DepositType"].mode().iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _extract_k_trials_from_study(study, k_col: str) -> pd.DataFrame:
    tdf = study.trials_dataframe()
    col_name = f"params_{k_col}"
    if col_name not in tdf.columns or "value" not in tdf.columns:
        return pd.DataFrame()
    valid = tdf[tdf["value"].notna() & (tdf["value"] > -1.0)].copy()
    if valid.empty:
        valid = tdf[tdf["value"].notna()].copy()
    summary = (
        valid.groupby(col_name)["value"]
        .agg(trials="count", best_silhouette="max", mean_silhouette="mean")
        .reset_index()
        .rename(columns={col_name: "k"})
        .sort_values("k")
    )
    summary["best_silhouette"] = summary["best_silhouette"].round(4)
    summary["mean_silhouette"] = summary["mean_silhouette"].round(4)
    return summary


def run_clustering_pipeline(
    artifact_dir: str = "artifacts",
    output_dir: str = "outputs",
    progress_cb=None,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Execute all existing Task C clustering scripts and save artifacts/tables/plots."""
    art_path = Path(artifact_dir)
    out_path = Path(output_dir)
    fig_path = out_path / "clustering"
    art_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    for old_f in art_path.glob("cluster_*.joblib"):
        old_f.unlink()

    def _notify(msg: str):
        print(msg)
        if progress_cb is not None:
            progress_cb(msg)

    df_clean = general_preprocessing()
    top_countries = sorted([c for c in df_clean["Country"].unique() if c != "Other"])

    results = []
    best_params = {}
    profile_frames = []

    # 1. baseline_manual_kmeans.py
    _notify("[Clustering 1/8] Running src/clustering/baseline_manual_kmeans.py...")
    t0 = time.perf_counter()
    ns_km_b, _ = run_model_script(CLU_DIR / "baseline_manual_kmeans.py")
    t_km_b = time.perf_counter() - t0
    km_b_model = ns_km_b["model"]
    results.append({
        "algorithm": "KMeans",
        "variant": "Baseline",
        "sample_size": int(len(ns_km_b["X"])),
        "n_clusters": int(km_b_model.n_clusters),
        "noise_pct": 0.0,
        "silhouette": round(float(ns_km_b["sil"]), 4),
        "davies_bouldin": round(float(ns_km_b["dbi"]), 4),
        "bic": None,
        "aic": None,
        "params": json.dumps({"n_clusters": int(km_b_model.n_clusters), "n_init": int(km_b_model.n_init)}),
        "opt_time_sec": round(t_km_b, 3),
    })
    joblib.dump(
        {"preprocessor": ns_km_b["preprocessor"], "model": km_b_model, "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_kmeans_baseline_artifact.joblib",
    )

    # 2. optimized_kmeans.py
    _notify("[Clustering 2/8] Running src/clustering/optimized_kmeans.py...")
    t0 = time.perf_counter()
    ns_km_t, _ = run_model_script(CLU_DIR / "optimized_kmeans.py")
    t_km_t = time.perf_counter() - t0
    km_t_model = ns_km_t["best_model"]
    km_study = ns_km_t["study"]
    results.append({
        "algorithm": "KMeans",
        "variant": "Tuned (Optuna)",
        "sample_size": int(len(ns_km_t["X"])),
        "n_clusters": int(ns_km_t["best_k"]),
        "noise_pct": 0.0,
        "silhouette": round(float(km_study.best_value), 4),
        "davies_bouldin": round(float(ns_km_t["dbi"]), 4),
        "bic": None,
        "aic": None,
        "params": json.dumps(km_study.best_params),
        "opt_time_sec": round(t_km_t, 3),
    })
    best_params["KMeans"] = km_study.best_params
    profile_frames.append(_profile_clusters(ns_km_t["X_raw"], km_t_model.labels_, "KMeans (Tuned)"))
    joblib.dump(
        {"preprocessor": ns_km_t["preprocessor"], "model": km_t_model, "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_kmeans_tuned_artifact.joblib",
    )
    km_trials_df = _extract_k_trials_from_study(km_study, "n_clusters")
    if not km_trials_df.empty:
        km_trials_df.to_csv(out_path / "kmeans_k_scan.csv", index=False)

    # 3. GMM.py
    _notify("[Clustering 3/8] Running src/clustering/GMM.py...")
    t0 = time.perf_counter()
    ns_gmm_b, _ = run_model_script(CLU_DIR / "GMM.py")
    t_gmm_b = time.perf_counter() - t0
    gmm_b_model = ns_gmm_b["gmm"]
    X_gmm_b = ns_gmm_b["X_cluster_proc"]
    results.append({
        "algorithm": "GMM",
        "variant": "Baseline",
        "sample_size": int(len(X_gmm_b)),
        "n_clusters": int(ns_gmm_b["BASE_K"]),
        "noise_pct": 0.0,
        "silhouette": round(float(ns_gmm_b["sil"]), 4),
        "davies_bouldin": round(float(ns_gmm_b["db"]), 4),
        "bic": round(float(gmm_b_model.bic(X_gmm_b)), 1),
        "aic": round(float(gmm_b_model.aic(X_gmm_b)), 1),
        "params": json.dumps({"n_components": int(ns_gmm_b["BASE_K"]), "covariance_type": "full"}),
        "opt_time_sec": round(t_gmm_b, 3),
    })
    joblib.dump(
        {"preprocessor": ns_gmm_b["preprocessor"], "model": gmm_b_model, "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_gmm_baseline_artifact.joblib",
    )

    # 4. GMM_Optimzed.py
    _notify("[Clustering 4/8] Running src/clustering/GMM_Optimzed.py...")
    t0 = time.perf_counter()
    ns_gmm_t, _ = run_model_script(CLU_DIR / "GMM_Optimzed.py")
    t_gmm_t = time.perf_counter() - t0
    gmm_t_model = ns_gmm_t["gmm"]
    gmm_study = ns_gmm_t["study"]
    X_gmm_t = ns_gmm_t["X_cluster_proc"]
    results.append({
        "algorithm": "GMM",
        "variant": "Tuned (Optuna)",
        "sample_size": int(len(X_gmm_t)),
        "n_clusters": int(ns_gmm_t["best_k"]),
        "noise_pct": 0.0,
        "silhouette": round(float(ns_gmm_t["sil"]), 4),
        "davies_bouldin": round(float(ns_gmm_t["db"]), 4),
        "bic": round(float(gmm_t_model.bic(X_gmm_t)), 1),
        "aic": round(float(gmm_t_model.aic(X_gmm_t)), 1),
        "params": json.dumps(ns_gmm_t["best"]),
        "opt_time_sec": round(t_gmm_t, 3),
    })
    best_params["GMM"] = ns_gmm_t["best"]
    profile_frames.append(_profile_clusters(ns_gmm_t["df_raw"], ns_gmm_t["cluster_labels"], "GMM (Tuned)"))
    joblib.dump(
        {"preprocessor": ns_gmm_t["preprocessor"], "model": gmm_t_model, "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_gmm_tuned_artifact.joblib",
    )
    gmm_trials_df = _extract_k_trials_from_study(gmm_study, "n_components")
    if not gmm_trials_df.empty:
        gmm_trials_df.to_csv(out_path / "gmm_k_scan.csv", index=False)

    # 5. AggHier.py
    _notify("[Clustering 5/8] Running src/clustering/AggHier.py...")
    t0 = time.perf_counter()
    ns_agg_b, _ = run_model_script(CLU_DIR / "AggHier.py")
    t_agg_b = time.perf_counter() - t0
    agg_b_k = int(ns_agg_b["best_k"])
    agg_k_idx = list(ns_agg_b["k_values"]).index(agg_b_k)
    results.append({
        "algorithm": "Agglomerative",
        "variant": "Baseline",
        "sample_size": int(len(ns_agg_b["X_sample"])),
        "n_clusters": agg_b_k,
        "noise_pct": 0.0,
        "silhouette": round(float(ns_agg_b["sil_scores"][agg_k_idx]), 4),
        "davies_bouldin": round(float(ns_agg_b["db_scores"][agg_k_idx]), 4),
        "bic": None,
        "aic": None,
        "params": json.dumps({"n_clusters": agg_b_k, "linkage": "ward", "metric": "euclidean"}),
        "opt_time_sec": round(t_agg_b, 3),
    })
    agg_b_pred = AgglomerativePredictor(ns_agg_b["X_sample"], ns_agg_b["cluster_labels"], metric="euclidean")
    joblib.dump(
        {"preprocessor": ns_agg_b["preprocessor"], "model": agg_b_pred, "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_agglomerative_baseline_artifact.joblib",
    )

    # 6. AggHierTuned.py
    _notify("[Clustering 6/8] Running src/clustering/AggHierTuned.py...")
    t0 = time.perf_counter()
    ns_agg_t, _ = run_model_script(CLU_DIR / "AggHierTuned.py")
    t_agg_t = time.perf_counter() - t0
    agg_best = ns_agg_t["best"]
    agg_best_params = {
        "n_clusters": int(ns_agg_t["best_k"]),
        "linkage": str(ns_agg_t["best_linkage"]),
        "metric": str(ns_agg_t["best_metric"]),
    }
    results.append({
        "algorithm": "Agglomerative",
        "variant": "Tuned (Optuna)",
        "sample_size": int(len(ns_agg_t["X_data"])),
        "n_clusters": agg_best_params["n_clusters"],
        "noise_pct": 0.0,
        "silhouette": round(float(agg_best.value), 4),
        "davies_bouldin": round(float(agg_best.user_attrs["davies_bouldin"]), 4),
        "bic": None,
        "aic": None,
        "params": json.dumps(agg_best_params),
        "opt_time_sec": round(t_agg_t, 3),
    })
    best_params["Agglomerative"] = agg_best_params
    profile_frames.append(_profile_clusters(ns_agg_t["df_data_raw"], ns_agg_t["best_labels"], "Agglomerative (Tuned)"))
    agg_t_pred = AgglomerativePredictor(ns_agg_t["X_data"], ns_agg_t["best_labels"], metric=agg_best_params["metric"])
    joblib.dump(
        {"preprocessor": ns_agg_t["preprocessor"], "model": agg_t_pred, "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_agglomerative_tuned_artifact.joblib",
    )

    # 7. DBSCAN.py
    _notify("[Clustering 7/8] Running src/clustering/DBSCAN.py...")
    t0 = time.perf_counter()
    ns_db_b, _ = run_model_script(CLU_DIR / "DBSCAN.py")
    t_db_b = time.perf_counter() - t0
    db_b_labels = ns_db_b["best_labels"]
    db_b_non_noise = db_b_labels != -1
    db_b_n = len(set(db_b_labels[db_b_non_noise]))
    db_b_noise = float(100.0 * (~db_b_non_noise).mean())
    db_b_dbi = float(davies_bouldin_score(ns_db_b["X_data"][db_b_non_noise], db_b_labels[db_b_non_noise]))
    results.append({
        "algorithm": "DBSCAN",
        "variant": "Baseline",
        "sample_size": int(len(ns_db_b["X_data"])),
        "n_clusters": db_b_n,
        "noise_pct": round(db_b_noise, 2),
        "silhouette": round(float(ns_db_b["best_sil"]), 4),
        "davies_bouldin": round(db_b_dbi, 4),
        "bic": None,
        "aic": None,
        "params": json.dumps(ns_db_b["best_params"]),
        "opt_time_sec": round(t_db_b, 3),
    })
    db_b_fitted = DBSCAN(**ns_db_b["best_params"], n_jobs=-1).fit(ns_db_b["X_data"])
    joblib.dump(
        {"preprocessor": ns_db_b["preprocessor"], "model": DBSCANPredictor(db_b_fitted), "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_dbscan_baseline_artifact.joblib",
    )

    # 8. DBSCANtuned.py
    _notify("[Clustering 8/8] Running src/clustering/DBSCANtuned.py...")
    t0 = time.perf_counter()
    ns_db_t, _ = run_model_script(CLU_DIR / "DBSCANtuned.py")
    t_db_t = time.perf_counter() - t0
    db_t_best = ns_db_t["best"]
    results.append({
        "algorithm": "DBSCAN",
        "variant": "Tuned (Optuna)",
        "sample_size": int(len(ns_db_t["X_data"])),
        "n_clusters": int(db_t_best.user_attrs["n_clusters"]),
        "noise_pct": round(float(db_t_best.user_attrs["noise_pct"]), 2),
        "silhouette": round(float(db_t_best.value), 4),
        "davies_bouldin": round(float(db_t_best.user_attrs["davies_bouldin"]), 4),
        "bic": None,
        "aic": None,
        "params": json.dumps(db_t_best.params),
        "opt_time_sec": round(t_db_t, 3),
    })
    best_params["DBSCAN"] = db_t_best.params
    profile_frames.append(_profile_clusters(ns_db_t["df_data_raw"], ns_db_t["best_labels"], "DBSCAN (Tuned)"))
    joblib.dump(
        {"preprocessor": ns_db_t["preprocessor"], "model": DBSCANPredictor(ns_db_t["best_dbscan"]), "top_countries": top_countries, "task": "clustering"},
        art_path / "cluster_dbscan_tuned_artifact.joblib",
    )

    # Save CSV & JSON outputs
    results_df = pd.DataFrame(results)
    results_df.to_csv(out_path / "clustering_results.csv", index=False)

    profiles_df = pd.concat(profile_frames, ignore_index=True)
    profiles_df.to_csv(out_path / "clustering_profiles.csv", index=False)

    with open(out_path / "clustering_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)

    # Selected clustering model metadata
    full_df = results_df[results_df["sample_size"] >= 50000]
    best_full_row = full_df.loc[full_df["silhouette"].idxmax()]
    best_overall_row = results_df.loc[results_df["silhouette"].idxmax()]
    alg_to_key = {
        ("KMeans", "Baseline"): "cluster_kmeans_baseline_artifact.joblib",
        ("KMeans", "Tuned (Optuna)"): "cluster_kmeans_tuned_artifact.joblib",
        ("GMM", "Baseline"): "cluster_gmm_baseline_artifact.joblib",
        ("GMM", "Tuned (Optuna)"): "cluster_gmm_tuned_artifact.joblib",
        ("Agglomerative", "Baseline"): "cluster_agglomerative_baseline_artifact.joblib",
        ("Agglomerative", "Tuned (Optuna)"): "cluster_agglomerative_tuned_artifact.joblib",
        ("DBSCAN", "Baseline"): "cluster_dbscan_baseline_artifact.joblib",
        ("DBSCAN", "Tuned (Optuna)"): "cluster_dbscan_tuned_artifact.joblib",
    }
    selected_cluster_info = {
        "selected_model": f"{best_full_row['algorithm']} {best_full_row['variant']}",
        "artifact_file": alg_to_key[(str(best_full_row["algorithm"]), str(best_full_row["variant"]))],
        "selection_criterion": "Highest Silhouette Score among full-dataset clustering models",
        "silhouette": float(best_full_row["silhouette"]),
        "davies_bouldin": float(best_full_row["davies_bouldin"]),
        "best_overall_model": f"{best_overall_row['algorithm']} {best_overall_row['variant']}",
        "best_overall_artifact_file": alg_to_key[(str(best_overall_row["algorithm"]), str(best_overall_row["variant"]))],
        "best_overall_silhouette": float(best_overall_row["silhouette"]),
        "best_overall_davies_bouldin": float(best_overall_row["davies_bouldin"]),
    }
    with open(out_path / "clustering_selected_model.json", "w") as f:
        json.dump(selected_cluster_info, f, indent=2)

    # Visualizations built directly from the executed scripts' outputs
    _plot_optuna_k_trials(km_trials_df, "K-Means Optuna Trials by k (optimized_kmeans.py)", fig_path / "kmeans_elbow_silhouette.png")
    _plot_optuna_k_trials(gmm_trials_df, "GMM Optuna Trials by k (GMM_Optimzed.py)", fig_path / "gmm_k_selection.png")
    _plot_dendrogram_from_Z(ns_agg_b["Z"], fig_path / "dendrogram_ward.png")
    _plot_clustering_comparison(results_df, fig_path / "clustering_comparison.png")
    _plot_2d_pca_grid(
        X_km=ns_km_t["X"],
        km_labels=km_t_model.labels_,
        X_gmm=ns_gmm_t["X_cluster_proc"],
        gmm_labels=ns_gmm_t["cluster_labels"],
        X_agg=ns_agg_t["X_data"],
        agg_labels=ns_agg_t["best_labels"],
        X_db=ns_db_t["X_data"],
        db_labels=ns_db_t["best_labels"],
        path=fig_path / "clustering_pca_2d.png",
    )

    return results_df, best_params, profiles_df


def _plot_optuna_k_trials(trials_df: pd.DataFrame, title: str, path: Path) -> None:
    if trials_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(trials_df["k"], trials_df["best_silhouette"], marker="o", linewidth=2, color="#2b6cb0", label="Best Silhouette")
    ax.plot(trials_df["k"], trials_df["mean_silhouette"], marker="s", linestyle="--", color="#2f855a", label="Mean Silhouette")
    ax.set_title(title)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_dendrogram_from_Z(Z, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        leaf_font_size=8,
        show_contracted=True,
        ax=ax,
    )
    ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, AggHier.py)")
    ax.set_xlabel("Contracted Cluster Leaves")
    ax.set_ylabel("Ward Distance")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_clustering_comparison(df: pd.DataFrame, path: Path) -> None:
    algs = ["KMeans", "GMM", "Agglomerative", "DBSCAN"]
    base_sil = [df[(df["algorithm"] == a) & (df["variant"] == "Baseline")]["silhouette"].iloc[0] for a in algs]
    tune_sil = [df[(df["algorithm"] == a) & (df["variant"] == "Tuned (Optuna)")]["silhouette"].iloc[0] for a in algs]
    base_dbi = [df[(df["algorithm"] == a) & (df["variant"] == "Baseline")]["davies_bouldin"].iloc[0] or 0 for a in algs]
    tune_dbi = [df[(df["algorithm"] == a) & (df["variant"] == "Tuned (Optuna)")]["davies_bouldin"].iloc[0] or 0 for a in algs]

    x = np.arange(len(algs))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x - w / 2, base_sil, w, label="Baseline", color="#90cdf4")
    axes[0].bar(x + w / 2, tune_sil, w, label="Tuned (Optuna)", color="#2b6cb0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(algs)
    axes[0].set_title("Silhouette Score: Baseline vs. Optuna-Tuned (Higher Better)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - w / 2, base_dbi, w, label="Baseline", color="#feb2b2")
    axes[1].bar(x + w / 2, tune_dbi, w, label="Tuned (Optuna)", color="#c53030")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(algs)
    axes[1].set_title("Davies-Bouldin Index: Baseline vs. Optuna-Tuned (Lower Better)")
    axes[1].set_ylabel("Davies-Bouldin Index")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_2d_pca_grid(X_km, km_labels, X_gmm, gmm_labels, X_agg, agg_labels, X_db, db_labels, path: Path) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    km_vis = rng.choice(len(X_km), size=min(8000, len(X_km)), replace=False)
    gmm_vis = rng.choice(len(X_gmm), size=min(8000, len(X_gmm)), replace=False)

    X_km_pca, pca_km = apply_pca(X_km, n_components=2)
    X_gmm_pca, pca_gmm = apply_pca(X_gmm, n_components=2)
    X_agg_pca, pca_agg = apply_pca(X_agg, n_components=2)
    X_db_pca, pca_db = apply_pca(X_db, n_components=2)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    panels = [
        (axes[0, 0], X_km_pca[km_vis], km_labels[km_vis], f"Tuned K-Means (2D PCA, {pca_km.explained_variance_ratio_.sum() * 100:.1f}% var)"),
        (axes[0, 1], X_gmm_pca[gmm_vis], gmm_labels[gmm_vis], f"Tuned GMM (2D PCA, {pca_gmm.explained_variance_ratio_.sum() * 100:.1f}% var)"),
        (axes[1, 0], X_agg_pca, agg_labels, f"Tuned Agglomerative (2D PCA, {pca_agg.explained_variance_ratio_.sum() * 100:.1f}% var)"),
        (axes[1, 1], X_db_pca, db_labels, f"Tuned DBSCAN (2D PCA, {pca_db.explained_variance_ratio_.sum() * 100:.1f}% var)"),
    ]
    for ax, pts, lbls, title in panels:
        for c in sorted(set(lbls)):
            mask = lbls == c
            if c == -1:
                ax.scatter(pts[mask, 0], pts[mask, 1], s=6, alpha=0.25, color="lightgray", label=f"Noise ({mask.sum():,})")
            else:
                ax.scatter(pts[mask, 0], pts[mask, 1], s=8, alpha=0.55, label=f"C{c} ({mask.sum():,})")
        ax.set_title(title)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.legend(fontsize=7.5, loc="best")
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    res_df, _, prof_df = run_clustering_pipeline()
    print("\n=== Clustering Summary ===")
    print(res_df[["algorithm", "variant", "n_clusters", "noise_pct", "silhouette", "davies_bouldin"]].to_string(index=False))
