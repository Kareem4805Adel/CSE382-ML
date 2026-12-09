from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_clustering, apply_pca

df_clean = general_preprocessing()
X_cluster_proc, preprocessor, X_cluster_raw = preprocess_clustering(df_clean)

# 3. Representative Stratified Sampling (Agglomerative is O(n^2) memory)
# Sample 5,000 rows stratified by MarketSegment so all booking channels stay proportional
SAMPLE_SIZE = 10000
idx_all = np.arange(len(X_cluster_raw))
idx_sample, _ = train_test_split(
    idx_all,
    train_size=SAMPLE_SIZE,
    stratify=X_cluster_raw["MarketSegment"],
    random_state=42,
)

X_sample = X_cluster_proc[idx_sample]
df_sample_raw = X_cluster_raw.iloc[idx_sample].copy().reset_index(drop=True)
print(f"Using stratified sample of {len(X_sample):,} bookings (from {len(X_cluster_proc):,} cleaned rows).")

# 4. Dendrogram (Ward linkage) to inspect natural cluster merges
Z = linkage(X_sample, method="ward")

fig, ax = plt.subplots(figsize=(11, 5))
dendrogram(
    Z,
    truncate_mode="lastp",  # Show last 30 merged clusters for readability
    p=30,
    leaf_rotation=90,
    leaf_font_size=8,
    show_contracted=True,
    ax=ax,
)
ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Stratified Sample n=5,000)")
ax.set_xlabel("Cluster Size (Contracted Leaves)")
ax.set_ylabel("Ward Distance")
plt.tight_layout()
plt.show()

# 5. Investigate k = 2..8 using Silhouette Score & Davies-Bouldin Index
k_values = range(2, 9)
sil_scores = []
db_scores = []

print("\n=== Cluster Count Investigation (Agglomerative, Ward) ===")
for k in k_values:
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = agg.fit_predict(X_sample)
    sil = silhouette_score(X_sample, labels)
    db = davies_bouldin_score(X_sample, labels)
    sil_scores.append(sil)
    db_scores.append(db)
    print(f"k = {k} | Silhouette Score: {sil:.4f} (higher is better) | Davies-Bouldin: {db:.4f} (lower is better)")

# Plot Silhouette & Davies-Bouldin across k
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(list(k_values), sil_scores, marker="o", color="steelblue", linewidth=2)
axes[0].set_title("Silhouette Score vs. Number of Clusters (k)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Silhouette Score")
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(k_values), db_scores, marker="s", color="crimson", linewidth=2)
axes[1].set_title("Davies-Bouldin Index vs. Number of Clusters (k)")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Davies-Bouldin Index")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 6. Fit final Agglomerative model with best k (highest Silhouette Score)
best_k = list(k_values)[int(np.argmax(sil_scores))]
print(f"\nSelected best k = {best_k} (highest Silhouette Score)")

final_agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
cluster_labels = final_agg.fit_predict(X_sample)
df_sample_raw["Cluster"] = cluster_labels

# 7. 2D PCA Visualization of Clusters (using apply_pca from PreprocessingV1.1.py)
X_sample_pca, pca = apply_pca(X_sample, n_components=2)
var_explained = pca.explained_variance_ratio_.sum() * 100

fig, ax = plt.subplots(figsize=(8, 6))
for c in range(best_k):
    mask = cluster_labels == c
    ax.scatter(
        X_sample_pca[mask, 0],
        X_sample_pca[mask, 1],
        s=15,
        alpha=0.6,
        label=f"Cluster {c} (n={mask.sum():,})",
    )
ax.set_title(f"Agglomerative Clusters in 2D PCA Space ({var_explained:.1f}% Variance Explained)")
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 8. Cluster Interpretation Table (Booking Characteristics per Cluster)
numeric_summary_cols = [
    "LeadTime", "TotalNights", "TotalGuests", "ADR",
    "TotalOfSpecialRequests", "IsRepeatedGuest", "PreviousCancellations"
]
print("\n=== Cluster Profile (Numeric Means) ===")
print(df_sample_raw.groupby("Cluster")[numeric_summary_cols].mean().round(2))

print("\n=== Cluster Profile (Top MarketSegment & CustomerType) ===")
for c in range(best_k):
    sub = df_sample_raw[df_sample_raw["Cluster"] == c]
    top_seg = sub["MarketSegment"].mode()[0]
    top_cust = sub["CustomerType"].mode()[0]
    top_dep = sub["DepositType"].mode()[0]
    print(f"Cluster {c} (n={len(sub):,}): Top Segment={top_seg}, Top Customer={top_cust}, Top Deposit={top_dep}")