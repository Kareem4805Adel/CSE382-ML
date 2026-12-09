import importlib.util
from pathlib import Path
import numpy as np
import optuna
import matplotlib.pyplot as plt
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

# 3. Stratified sample (n=10,000)
idx_sample, _ = train_test_split(
    np.arange(len(X_cluster_raw)),
    train_size=10000,
    stratify=X_cluster_raw["MarketSegment"],
    random_state=42,
)
X_data = X_cluster_proc[idx_sample]
df_data_raw = X_cluster_raw.iloc[idx_sample].copy().reset_index(drop=True)

# Valid (linkage, metric) pairs (ward requires euclidean)
LINKAGE_METRIC_MAP = {
    "ward_euclidean": ("ward", "euclidean"),
    "complete_euclidean": ("complete", "euclidean"),
    "complete_manhattan": ("complete", "manhattan"),
    "complete_cosine": ("complete", "cosine"),
    "average_euclidean": ("average", "euclidean"),
    "average_manhattan": ("average", "manhattan"),
    "average_cosine": ("average", "cosine"),
}


# 4. Optuna Unsupervised Objective (no target labels used)
def objective(trial):
    n_clusters = trial.suggest_int("n_clusters", 2, 8)
    lm_key = trial.suggest_categorical("linkage_metric", list(LINKAGE_METRIC_MAP.keys()))
    linkage_type, metric_type = LINKAGE_METRIC_MAP[lm_key]

    agg = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_type,
        metric=metric_type,
    )
    labels = agg.fit_predict(X_data)

    sil = float(silhouette_score(X_data, labels, metric=metric_type))
    db_idx = float(davies_bouldin_score(X_data, labels))

    trial.set_user_attr("davies_bouldin", db_idx)
    return sil


# 5. Run Optuna Study
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
)
study.optimize(objective, n_trials=20, show_progress_bar=True)

best = study.best_trial
best_linkage, best_metric = LINKAGE_METRIC_MAP[best.params["linkage_metric"]]
best_k = best.params["n_clusters"]

print("\n=== Best Agglomerative Hyperparameters (Optuna) ===")
print({"n_clusters": best_k, "linkage": best_linkage, "metric": best_metric})
print(f"Silhouette: {best.value:.4f} | Davies-Bouldin: {best.user_attrs['davies_bouldin']:.4f}")

# 6. Fit final Agglomerative model with best parameters
best_agg = AgglomerativeClustering(
    n_clusters=best_k,
    linkage=best_linkage,
    metric=best_metric,
)
best_labels = best_agg.fit_predict(X_data)

# 7. 2D PCA Visualization (matplotlib only)
X_pca, pca = apply_pca(X_data, n_components=2)
var_explained = pca.explained_variance_ratio_.sum() * 100

fig, ax = plt.subplots(figsize=(8, 6))
for c in range(best_k):
    mask = best_labels == c
    ax.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        s=15, alpha=0.65, label=f"Cluster {c} (n={mask.sum():,})"
    )

ax.set_title(f"Optuna-Tuned Agglomerative Clusters in 2D PCA ({var_explained:.1f}% Variance)")
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 8. Cluster Interpretation
df_data_raw["Cluster"] = best_labels
numeric_cols = [
    "LeadTime", "TotalNights", "TotalGuests", "ADR",
    "TotalOfSpecialRequests", "IsRepeatedGuest", "PreviousCancellations"
]
print("\n=== Agglomerative Cluster Profile (Numeric Means) ===")
print(df_data_raw.groupby("Cluster")[numeric_cols].mean().round(2))

print("\n=== Top MarketSegment & CustomerType per Cluster ===")
for c in range(best_k):
    sub = df_data_raw[df_data_raw["Cluster"] == c]
    print(
        f"Cluster {c} (n={len(sub):,}): "
        f"Top Segment={sub['MarketSegment'].mode()[0]}, "
        f"Top Customer={sub['CustomerType'].mode()[0]}, "
        f"Top Deposit={sub['DepositType'].mode()[0]}"
    )