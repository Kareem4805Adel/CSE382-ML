"""Out-of-sample prediction wrappers for transductive clustering algorithms.

Scikit-learn's AgglomerativeClustering and DBSCAN do not implement `.predict()`.
These lightweight wrappers store the fitted cluster structure so new bookings
can be assigned to segments using saved artifacts without retraining:
- AgglomerativePredictor: assigns new samples via k-nearest neighbors over the
  fitted sample using the exact distance metric used during clustering.
- DBSCANPredictor: assigns new samples to the cluster of their nearest core
  sample if within `eps` (under the fitted metric), or Noise (-1) otherwise.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


class AgglomerativePredictor:
    """Predict cluster labels for new points using a fitted Agglomerative clustering sample."""

    def __init__(self, X_sample: np.ndarray, labels: np.ndarray, metric: str = "euclidean", n_neighbors: int = 5):
        self.metric = metric
        self.n_neighbors = n_neighbors
        self.labels_ = np.asarray(labels, dtype=int)
        self._nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
        self._nn.fit(np.asarray(X_sample))

    def predict(self, X: np.ndarray) -> np.ndarray:
        distances, indices = self._nn.kneighbors(np.asarray(X))
        preds = []
        for dist_row, idx_row in zip(distances, indices):
            neighbor_labels = self.labels_[idx_row]
            # Inverse-distance weighted vote among k nearest fitted points
            weights = 1.0 / (dist_row + 1e-9)
            unique_lbls = np.unique(neighbor_labels)
            scores = {lbl: weights[neighbor_labels == lbl].sum() for lbl in unique_lbls}
            preds.append(max(scores, key=scores.get))
        return np.asarray(preds, dtype=int)


class DBSCANPredictor:
    """Predict cluster labels (or Noise -1) for new points via DBSCAN core-sample epsilon matching."""

    def __init__(self, dbscan_model):
        self.eps = float(dbscan_model.eps)
        self.metric = str(dbscan_model.metric)
        core_idx = np.asarray(dbscan_model.core_sample_indices_, dtype=int)
        self.core_samples_ = np.asarray(dbscan_model.components_)
        self.core_labels_ = np.asarray(dbscan_model.labels_[core_idx], dtype=int)
        self._nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
        if len(self.core_samples_) > 0:
            self._nn.fit(self.core_samples_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if len(self.core_samples_) == 0:
            return np.full(len(X), -1, dtype=int)
        distances, indices = self._nn.kneighbors(np.asarray(X))
        preds = []
        for dist, idx in zip(distances[:, 0], indices[:, 0]):
            if dist <= self.eps:
                preds.append(int(self.core_labels_[idx]))
            else:
                preds.append(-1)
        return np.asarray(preds, dtype=int)
