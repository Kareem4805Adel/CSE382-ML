"""GMM clustering - TUNED automatically with Optuna (objective = silhouette)."""
import sys
from pathlib import Path

import numpy as np
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_clustering, apply_pca

# 1. Load and preprocess (identical to gmm_baseline.py so the comparison is fair)
df_clean = general_preprocessing()
X_cluster_proc, preprocessor, X_cluster_raw = preprocess_clustering(df_clean)
df_raw = X_cluster_raw.copy().reset_index(drop=True)
print(f"Using all {len(X_cluster_proc):,} bookings, {X_cluster_proc.shape[1]} features after preprocessing.")

# 2. Automatic hyperparameter search with Optuna (no labels used)
N_TRIALS = 40
MIN_CLUSTER_SHARE = 0.05    # reject solutions where a cluster holds < 5% of the bookings


def silhouette_fast(labels):
    return silhouette_score(X_cluster_proc, labels, sample_size=10000, random_state=42)


def objective(trial):
    params = {
        "n_components": trial.suggest_int("n_components", 3, 10),
        "covariance_type": trial.suggest_categorical("covariance_type", ["full", "tied", "diag", "spherical"]),
        "reg_covar": trial.suggest_float("reg_covar", 1e-6, 1e-2, log=True),
        "n_init": trial.suggest_int("n_init", 1, 3),
    }
    labels = GaussianMixture(random_state=42, max_iter=200, **params).fit_predict(X_cluster_proc)
    if np.bincount(labels).min() / len(labels) < MIN_CLUSTER_SHARE:
        return -1.0                       # degenerate (tiny cluster) -> worst score
    return silhouette_fast(labels)        # Optuna maximizes this


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=N_TRIALS)
best = study.best_params
print("\nBest hyperparameters:", best)

# 3. Fit final model with the best settings
gmm = GaussianMixture(random_state=42, max_iter=200, **best)
cluster_labels = gmm.fit_predict(X_cluster_proc)
df_raw["Cluster"] = cluster_labels
best_k = best["n_components"]

sil = silhouette_fast(cluster_labels)
db = davies_bouldin_score(X_cluster_proc, cluster_labels)
print(f"\n=== Tuned GMM (k={best_k}, covariance_type='{best['covariance_type']}') ===")
print(f"Silhouette: {sil:.4f} (higher is better) | Davies-Bouldin: {db:.4f} (lower is better)")
print(f"BIC: {gmm.bic(X_cluster_proc):.1f} | AIC: {gmm.aic(X_cluster_proc):.1f} (lower is better)")

# 4. 2D PCA visualization of clusters
X_pca, pca = apply_pca(X_cluster_proc, n_components=2)
var_explained = pca.explained_variance_ratio_.sum() * 100

fig, ax = plt.subplots(figsize=(8, 6))
for c in range(best_k):
    mask = cluster_labels == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=5, alpha=0.4, label=f"Cluster {c} (n={mask.sum():,})")
ax.set_title(f"Tuned GMM Clusters in 2D PCA Space ({var_explained:.1f}% Variance Explained)")
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 5. Cluster interpretation table
numeric_summary_cols = ["LeadTime", "TotalNights", "TotalGuests", "ADR",
                        "TotalOfSpecialRequests", "IsRepeatedGuest", "PreviousCancellations"]
print("\n=== Cluster Profile (Numeric Means) ===")
print(df_raw.groupby("Cluster")[numeric_summary_cols].mean().round(2))

print("\n=== Cluster Profile (Top MarketSegment & CustomerType) ===")
for c in range(best_k):
    sub = df_raw[df_raw["Cluster"] == c]
    print(f"Cluster {c} (n={len(sub):,}): Top Segment={sub['MarketSegment'].mode()[0]}, "
          f"Top Customer={sub['CustomerType'].mode()[0]}, Top Deposit={sub['DepositType'].mode()[0]}")