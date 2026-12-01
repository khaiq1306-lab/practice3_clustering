"""DBSCAN tự cài bằng NumPy (dùng euclidean_distances từ module kmeans)."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from src.algorithms.kmeans import euclidean_distances


class DBSCANScratch:
    """DBSCAN: cụm theo mật độ, điểm nhiễu có nhãn -1."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        if eps <= 0:
            raise ValueError("eps phải > 0.")
        if min_samples < 1:
            raise ValueError("min_samples phải >= 1.")
        self.eps = float(eps)
        self.min_samples = int(min_samples)

        self.labels_: np.ndarray | None = None
        self.core_sample_indices_: np.ndarray | None = None
        self.core_points_: np.ndarray | None = None
        self.core_labels_: np.ndarray | None = None
        self.n_clusters_: int = 0
        self.n_noise_: int = 0
        self._fitted = False

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X phải là mảng 2D (N x D), nhận được ndim={X.ndim}.")
        return X

    def fit(self, X: np.ndarray) -> "DBSCANScratch":
        X = self._check_X(X)
        n = X.shape[0]

        # Ma trận khoảng cách N x N (N nhỏ, khoảng vài trăm điểm)
        D = euclidean_distances(X, X)
        neighbors = [np.flatnonzero(D[i] <= self.eps) for i in range(n)]  # gồm chính nó
        is_core = np.array([len(neighbors[i]) >= self.min_samples for i in range(n)])

        labels = np.full(n, -1, dtype=np.int64)
        visited = np.zeros(n, dtype=bool)
        cluster_id = 0

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            if not is_core[i]:
                continue  # tạm thời là nhiễu, có thể được gán thành border sau
            # i là core: tạo cụm mới và mở rộng bằng BFS hàng đợi
            labels[i] = cluster_id
            queue = deque(int(j) for j in neighbors[i])
            while queue:
                j = queue.popleft()
                if labels[j] == -1:
                    labels[j] = cluster_id  # nhiễu cũ hoặc chưa thăm -> border của cụm này
                if visited[j]:
                    continue
                visited[j] = True
                if is_core[j]:
                    for k in neighbors[j]:
                        if labels[k] == -1:
                            labels[k] = cluster_id
                            queue.append(int(k))
            cluster_id += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.core_points_ = X[is_core]
        self.core_labels_ = labels[is_core]
        self.n_clusters_ = cluster_id
        self.n_noise_ = int(np.sum(labels == -1))
        self._fitted = True
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """Gán nhãn điểm mới: cụm của core point gần nhất nếu khoảng cách <= eps, ngược lại -1."""
        if not self._fitted:
            raise RuntimeError("Model chưa được fit. Gọi fit(X) trước.")
        X_new = self._check_X(X_new)
        if self.core_points_.shape[0] == 0:
            return np.full(X_new.shape[0], -1, dtype=np.int64)
        D = euclidean_distances(X_new, self.core_points_)
        nearest = np.argmin(D, axis=1)
        min_dist = D[np.arange(X_new.shape[0]), nearest]
        out = np.where(min_dist <= self.eps, self.core_labels_[nearest], -1)
        return out.astype(np.int64)

    def get_state(self) -> dict[str, Any]:
        return {
            "eps": self.eps,
            "min_samples": self.min_samples,
            "labels_": self.labels_,
            "core_sample_indices_": self.core_sample_indices_,
            "core_points_": self.core_points_,
            "core_labels_": self.core_labels_,
            "n_clusters_": self.n_clusters_,
            "n_noise_": self.n_noise_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "DBSCANScratch":
        obj = cls(eps=state.get("eps", 0.5), min_samples=state.get("min_samples", 5))
        obj.labels_ = state.get("labels_")
        obj.core_sample_indices_ = state.get("core_sample_indices_")
        obj.core_points_ = state.get("core_points_")
        obj.core_labels_ = state.get("core_labels_")
        obj.n_clusters_ = state.get("n_clusters_", 0)
        obj.n_noise_ = state.get("n_noise_", 0)
        obj._fitted = obj.core_points_ is not None
        return obj
