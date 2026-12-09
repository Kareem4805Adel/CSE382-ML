from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_clustering, apply_pca

df_clean = general_preprocessing()
X_cluster_proc, preprocessor, X_cluster_raw = preprocess_clustering(df_clean)

# 3. Stratified sample (n=10,000) for fast neighbor search & parameter tuning
# (Set SAMPLE_SIZE = None to run on the full cleaned dataset)
SAMPLE_SIZE = 10000
if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(X_cluster_proc):
    idx_sample, _ = train_test_split(
        np.arange(len(X_cluster_raw)),
        train_size=SAMPLE_SIZE,
        stratify=X_cluster_raw["MarketSegment"],
        random_state=42,
    )
    X_data = X_cluster_proc[idx_sample]
    df_data_raw = X_cluster_raw.iloc[idx_sample].copy().reset_index(drop=True)
else:
    X_data = X_cluster_proc
    df_data_raw = X_cluster_raw.copy().reset_index(drop=True)

print(f"Running DBSCAN on {len(X_data):,} bookings with {X_data.shape[1]} features.")

# 4. k-Distance Graph to inspect sensible eps range
# k_nn = 10
# nbrs = NearestNeighbors(n_neighbors=k_nn, n_jobs=-1).fit(X_data)
# distances, _ = nbrs.kneighbors(X_data)
# k_distances = np.sort(distances[:, -1])

# fig, ax = plt.subplots(figsize=(8, 4))
# ax.plot(k_distances, color="steelblue", linewidth=1.5)
# ax.set_title(f"{k_nn}-Nearest Neighbor Distance Plot (Elbow Suggests eps)")
# ax.set_xlabel("Points Sorted by Distance")
# ax.set_ylabel(f"Distance to {k_nn}-th Nearest Neighbor")
# ax.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# 5. Search sensible (eps, min_samples) combinations
eps_values = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
min_samples_values = [5, 10, 20]

best_sil = -1.0
best_params = None
best_labels = None

print("\n=== DBSCAN Parameter Investigation ===")
for eps in eps_values:
    for min_s in min_samples_values:
        dbscan = DBSCAN(eps=eps, min_samples=min_s, n_jobs=-1)
        labels = dbscan.fit_predict(X_data)

        non_noise = labels != -1
        unique_clusters = set(labels[non_noise])
        n_clusters = len(unique_clusters)
        noise_pct = 100.0 * (~non_noise).mean()

        if n_clusters >= 2 and non_noise.sum() > n_clusters and noise_pct < 40.0:
            sil = silhouette_score(X_data[non_noise], labels[non_noise])
            db_idx = davies_bouldin_score(X_data[non_noise], labels[non_noise])
            print(
                f"eps={eps:.1f}, min_samples={min_s:2d} | "
                f"Clusters={n_clusters:2d}, Noise={noise_pct:5.1f}% | "
                f"Silhouette={sil:.4f}, DB={db_idx:.4f}"
            )
            if sil > best_sil:
                best_sil = sil
                best_params = {"eps": eps, "min_samples": min_s}
                best_labels = labels
        else:
            print(
                f"eps={eps:.1f}, min_samples={min_s:2d} | "
                f"Clusters={n_clusters:2d}, Noise={noise_pct:5.1f}% | (Skipped: <2 clusters or >40% noise)"
            )

if best_params is None:
    raise RuntimeError("No valid DBSCAN config found with >=2 clusters and <40% noise. Try larger eps_values.")

print(f"\nSelected Best Params: {best_params} (Non-noise Silhouette = {best_sil:.4f})")

# 6. 2D PCA Visualization of DBSCAN Clusters + Noise
X_pca, pca = apply_pca(X_data, n_components=2)
var_explained = pca.explained_variance_ratio_.sum() * 100

fig, ax = plt.subplots(figsize=(8, 6))
unique_labels = sorted(set(best_labels))
for c in unique_labels:
    mask = best_labels == c
    if c == -1:
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            s=10, alpha=0.3, color="lightgray", label=f"Noise -1 (n={mask.sum():,})"
        )
    else:
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            s=15, alpha=0.65, label=f"Cluster {c} (n={mask.sum():,})"
        )

ax.set_title(f"DBSCAN Clusters in 2D PCA Space ({var_explained:.1f}% Variance Explained)")
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 7. Cluster Interpretation Table
df_data_raw["Cluster"] = best_labels
numeric_cols = [
    "LeadTime", "TotalNights", "TotalGuests", "ADR",
    "TotalOfSpecialRequests", "IsRepeatedGuest", "PreviousCancellations"
]
print("\n=== DBSCAN Cluster Profile (Numeric Means; -1 = Noise) ===")
print(df_data_raw.groupby("Cluster")[numeric_cols].mean().round(2))

print("\n=== Top MarketSegment & CustomerType per Cluster ===")
for c in unique_labels:
    sub = df_data_raw[df_data_raw["Cluster"] == c]
    label_name = "Noise (-1)" if c == -1 else f"Cluster {c}"
    print(
        f"{label_name} (n={len(sub):,}): "
        f"Top Segment={sub['MarketSegment'].mode()[0]}, "
        f"Top Customer={sub['CustomerType'].mode()[0]}, "
        f"Top Deposit={sub['DepositType'].mode()[0]}"
    )