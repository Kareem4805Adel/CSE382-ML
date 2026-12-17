from pathlib import Path
import numpy as np
import optuna
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_clustering, apply_pca

df_clean = general_preprocessing()
X_cluster_proc, preprocessor, X_cluster_raw = preprocess_clustering(df_clean)

# 3. Stratified sample (n=10,000) for fast DBSCAN optimization
idx_sample, _ = train_test_split(
    np.arange(len(X_cluster_raw)),
    train_size=10000,
    stratify=X_cluster_raw["MarketSegment"],
    random_state=42,
)
X_data = X_cluster_proc[idx_sample]
df_data_raw = X_cluster_raw.iloc[idx_sample].copy().reset_index(drop=True)


# 4. Optuna Unsupervised Objective (no target labels used)
def objective(trial):
    metric = trial.suggest_categorical("metric", ["euclidean", "manhattan", "cosine"])
    min_samples = trial.suggest_int("min_samples", 5, 30)

    # Distance scale differs by metric
    if metric == "cosine":
        eps = trial.suggest_float("eps", 0.05, 0.6)
    elif metric == "manhattan":
        eps = trial.suggest_float("eps", 3.0, 15.0)
    else:  # euclidean
        eps = trial.suggest_float("eps", 1.0, 5.0)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=-1)
    labels = dbscan.fit_predict(X_data)

    non_noise = labels != -1
    n_clusters = len(set(labels[non_noise]))
    noise_pct = float(100.0 * (~non_noise).mean())

    # Reject degenerate solutions (<2 clusters or excessive noise)
    if n_clusters < 2 or non_noise.sum() <= n_clusters or noise_pct >= 35.0:
        trial.set_user_attr("n_clusters", n_clusters)
        trial.set_user_attr("noise_pct", noise_pct)
        trial.set_user_attr("davies_bouldin", float("inf"))
        return -1.0

    sil = float(silhouette_score(X_data[non_noise], labels[non_noise], metric=metric))
    db_idx = float(davies_bouldin_score(X_data[non_noise], labels[non_noise]))

    trial.set_user_attr("n_clusters", n_clusters)
    trial.set_user_attr("noise_pct", noise_pct)
    trial.set_user_attr("davies_bouldin", db_idx)
    return sil


# 5. Run Optuna Study
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
)
study.optimize(objective, n_trials=25, show_progress_bar=True)

best = study.best_trial
print("\n=== Best DBSCAN Hyperparameters (Optuna) ===")
print(best.params)
print(
    f"Clusters: {best.user_attrs['n_clusters']} | "
    f"Noise: {best.user_attrs['noise_pct']:.1f}% | "
    f"Silhouette: {best.value:.4f} | "
    f"Davies-Bouldin: {best.user_attrs['davies_bouldin']:.4f}"
)

# 6. Fit final DBSCAN with best parameters
best_dbscan = DBSCAN(**best.params, n_jobs=-1)
best_labels = best_dbscan.fit_predict(X_data)

# 7. 2D PCA Visualization (matplotlib only)
X_pca, pca = apply_pca(X_data, n_components=2)
var_explained = pca.explained_variance_ratio_.sum() * 100

fig, ax = plt.subplots(figsize=(8, 6))
for c in sorted(set(best_labels)):
    mask = best_labels == c
    if c == -1:
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=10, alpha=0.3, color="lightgray",
                   label=f"Noise -1 (n={mask.sum():,})")
    else:
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=15, alpha=0.65,
                   label=f"Cluster {c} (n={mask.sum():,})")

ax.set_title(f"Optuna-Tuned DBSCAN in 2D PCA ({var_explained:.1f}% Variance Explained)")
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
print("\n=== DBSCAN Cluster Profile (Numeric Means; -1 = Noise) ===")
print(df_data_raw.groupby("Cluster")[numeric_cols].mean().round(2))
print("\n=== Top MarketSegment & CustomerType per Cluster ===")
print("\n=== Top MarketSegment & CustomerType per Cluster ===")
for c in sorted(set(best_labels)):
    sub = df_data_raw[df_data_raw["Cluster"] == c]
    label_name = "Noise (-1)" if c == -1 else f"Cluster {c}"
    print(
        f"{label_name} (n={len(sub):,}): "
        f"Top Segment={sub['MarketSegment'].mode()[0]}, "
        f"Top Customer={sub['CustomerType'].mode()[0]}, "
        f"Top Deposit={sub['DepositType'].mode()[0]}"
    )