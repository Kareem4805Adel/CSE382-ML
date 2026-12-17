"""GMM clustering - BASELINE (default covariance_type='full', best k selected via k=2..8 sweep)."""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_clustering, apply_pca

# 1. Load and preprocess (same functions as the other clustering models)
df_clean = general_preprocessing()
X_cluster_proc, preprocessor, X_cluster_raw = preprocess_clustering(df_clean)
df_raw = X_cluster_raw.copy().reset_index(drop=True)
print(f"Using all {len(X_cluster_proc):,} bookings, {X_cluster_proc.shape[1]} features after preprocessing.")

# 2. Investigate k = 2..8 with default covariance_type='full' (no arbitrary guess)
k_values = list(range(2, 9))
sil_scores = []
db_scores = []
bic_scores = []
aic_scores = []

print("\n=== Baseline GMM: Cluster Count Investigation (k=2..8, covariance_type='full') ===")
for k in k_values:
    gmm_tmp = GaussianMixture(n_components=k, covariance_type="full", random_state=42)
    lbl_tmp = gmm_tmp.fit_predict(X_cluster_proc)
    s = float(silhouette_score(X_cluster_proc, lbl_tmp, sample_size=10000, random_state=42))
    d = float(davies_bouldin_score(X_cluster_proc, lbl_tmp))
    b = float(gmm_tmp.bic(X_cluster_proc))
    a = float(gmm_tmp.aic(X_cluster_proc))
    sil_scores.append(s)
    db_scores.append(d)
    bic_scores.append(b)
    aic_scores.append(a)
    print(f"k = {k} | Silhouette: {s:.4f} | Davies-Bouldin: {d:.4f} | BIC: {b:.1f}")

best_idx = int(np.argmax(sil_scores))
BASE_K = k_values[best_idx]
gmm = GaussianMixture(n_components=BASE_K, covariance_type="full", random_state=42)
cluster_labels = gmm.fit_predict(X_cluster_proc)
df_raw["Cluster"] = cluster_labels

# 3. Unsupervised metrics for selected baseline k
sil = sil_scores[best_idx]
db = db_scores[best_idx]
print(f"\n=== Baseline GMM (selected k={BASE_K}, covariance_type='full') ===")
print(f"Silhouette: {sil:.4f} (higher is better) | Davies-Bouldin: {db:.4f} (lower is better)")
print(f"BIC: {bic_scores[best_idx]:.1f} | AIC: {aic_scores[best_idx]:.1f} (lower is better)")

# 4. 2D PCA visualization of clusters
X_pca, pca = apply_pca(X_cluster_proc, n_components=2)
var_explained = pca.explained_variance_ratio_.sum() * 100

fig, ax = plt.subplots(figsize=(8, 6))
for c in range(BASE_K):
    mask = cluster_labels == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=5, alpha=0.4, label=f"Cluster {c} (n={mask.sum():,})")
ax.set_title(f"Baseline GMM Clusters in 2D PCA Space ({var_explained:.1f}% Variance Explained)")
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
for c in range(BASE_K):
    sub = df_raw[df_raw["Cluster"] == c]
    print(f"Cluster {c} (n={len(sub):,}): Top Segment={sub['MarketSegment'].mode()[0]}, "
          f"Top Customer={sub['CustomerType'].mode()[0]}, Top Deposit={sub['DepositType'].mode()[0]}")
