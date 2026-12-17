from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from src.preprocessing.Preprocessing import general_preprocessing, preprocess_clustering

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

df_clean = general_preprocessing()
df_clean = df_clean[df_clean["ADR"] < 5000]
X, preprocessor, X_raw = preprocess_clustering(df_clean)

model = KMeans(n_clusters=4, n_init=10, random_state=42)
model.fit(X)

sil = silhouette_score(X, model.labels_, sample_size=10000, random_state=42)
dbi = davies_bouldin_score(X, model.labels_)

print("Manual KMeans")
print("k =", 4)
print("silhouette =", sil)
print("davies-bouldin =", dbi)