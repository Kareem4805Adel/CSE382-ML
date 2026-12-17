import sys
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_clustering

df_clean = general_preprocessing()
df_clean = df_clean[df_clean["ADR"] < 5000]
X, preprocessor, X_raw = preprocess_clustering(df_clean)

# Investigate k = 2..10 using Silhouette Score & Davies-Bouldin Index (no arbitrary guess)
k_values = list(range(2, 11))
sil_scores = []
db_scores = []
inertias = []

print("=== Baseline KMeans: Cluster Count Investigation (k=2..10) ===")
for k in k_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    s = float(silhouette_score(X, labels, sample_size=10000, random_state=42))
    d = float(davies_bouldin_score(X, labels))
    sil_scores.append(s)
    db_scores.append(d)
    inertias.append(float(km.inertia_))
    print(f"k = {k:2d} | Silhouette = {s:.4f} | Davies-Bouldin = {d:.4f} | Inertia = {km.inertia_:.1f}")

best_idx = max(range(len(k_values)), key=lambda i: sil_scores[i])
best_k = k_values[best_idx]

model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
model.fit(X)

sil = sil_scores[best_idx]
dbi = db_scores[best_idx]

print("\nBaseline KMeans (Best k by Silhouette)")
print("best_k =", best_k)
print("silhouette =", sil)
print("davies-bouldin =", dbi)
