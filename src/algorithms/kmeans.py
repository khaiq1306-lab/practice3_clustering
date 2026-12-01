"""K-means tự cài bằng NumPy: KMeansScratch và hàm euclidean_distances (vectorized)."""

from __future__ import annotations

from typing import Any

import numpy as np


def euclidean_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Ma trận khoảng cách Euclid N x K giữa từng hàng của X và từng hàng của C.

    Dùng khai triển ||x||² - 2x·c + ||c||² (broadcasting), clip giá trị âm do sai
    số số học về 0 trước khi lấy sqrt. Không vòng for qua từng điểm.
    """
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    if X.ndim != 2 or C.ndim != 2:
        raise ValueError("X và C phải là mảng 2D.")
    sq_X = np.sum(X * X, axis=1)[:, None]        # N x 1
    sq_C = np.sum(C * C, axis=1)[None, :]        # 1 x K
    d2 = sq_X - 2.0 * (X @ C.T) + sq_C           # N x K
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


class KMeansScratch:
    """K-means tự viết: init random/kmeans++, gán theo Euclid, update bằng trung bình."""

    def __init__(
        self,
        n_clusters: int = 8,
        max_iters: int = 300,
        tol: float = 1e-4,
        init: str = "random",
        n_init: int = 1,
        random_state: int | None = None,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters phải >= 1.")
        if init not in ("random", "kmeans++"):
            raise ValueError(f"init phải là 'random' hoặc 'kmeans++', nhận được '{init}'.")
        if n_init < 1:
            raise ValueError("n_init phải >= 1.")
        self.n_clusters = int(n_clusters)
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self.init = init
        self.n_init = int(n_init)
        self.random_state = random_state

        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.n_iter_: int = 0
        self.inertia_history_: np.ndarray | None = None
        self._fitted = False

    # ------------------------- khởi tạo -------------------------

    def _init_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        if self.n_clusters > n:
            raise ValueError(f"n_clusters={self.n_clusters} > số điểm dữ liệu N={n}.")
        if self.init == "random":
            idx = rng.choice(n, size=self.n_clusters, replace=False)
            return X[idx].copy()
        # kmeans++: chọn điểm đầu ngẫu nhiên, các điểm sau với xác suất tỉ lệ D²
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=np.float64)
        first = int(rng.integers(n))
        centroids[0] = X[first]
        d2 = np.sum((X - centroids[0]) ** 2, axis=1)
        for k in range(1, self.n_clusters):
            total = d2.sum()
            if total <= 0.0:
                idx = int(rng.integers(n))
            else:
                probs = d2 / total
                idx = int(rng.choice(n, p=probs))
            centroids[k] = X[idx]
            d2 = np.minimum(d2, np.sum((X - centroids[k]) ** 2, axis=1))
        return centroids

    # ------------------------- vòng lặp chính -------------------------

    def _run_once(self, X: np.ndarray, rng: np.random.Generator) -> tuple:
        centroids = self._init_centroids(X, rng)
        labels = np.zeros(X.shape[0], dtype=np.int64)
        history: list[float] = []

        for it in range(1, self.max_iters + 1):
            dists = euclidean_distances(X, centroids)
            labels = np.argmin(dists, axis=1)
            d2_min = np.sum((X - centroids[labels]) ** 2)
            history.append(float(d2_min))

            new_centroids = centroids.copy()
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centroids[k] = X[mask].mean(axis=0)
                else:
                    # cụm rỗng: gán lại bằng một điểm dữ liệu ngẫu nhiên
                    new_centroids[k] = X[int(rng.integers(X.shape[0]))]

            shift = float(np.max(np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1))))
            centroids = new_centroids
            if shift < self.tol:
                break

        dists = euclidean_distances(X, centroids)
        labels = np.argmin(dists, axis=1)
        inertia = float(np.sum((X - centroids[labels]) ** 2))
        return centroids, labels, inertia, it, np.asarray(history, dtype=np.float64)

    def fit(self, X: np.ndarray) -> "KMeansScratch":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X phải là mảng 2D (N x D), nhận được ndim={X.ndim}.")

        base_seed = self.random_state if self.random_state is not None else 0
        best = None
        for i in range(self.n_init):
            rng = np.random.default_rng(base_seed + i)
            result = self._run_once(X, rng)
            if best is None or result[2] < best[2]:
                best = result

        self.centroids_, self.labels_, self.inertia_, self.n_iter_, self.inertia_history_ = best
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model chưa được fit. Gọi fit(X) trước.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X phải là mảng 2D (N x D), nhận được ndim={X.ndim}.")
        dists = euclidean_distances(X, self.centroids_)
        return np.argmin(dists, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

    # ------------------------- lưu / nạp -------------------------

    def get_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "n_clusters": self.n_clusters,
            "max_iters": self.max_iters,
            "tol": self.tol,
            "init": self.init,
            "n_init": self.n_init,
            "centroids_": self.centroids_,
            "labels_": self.labels_,
            "inertia_": self.inertia_,
            "n_iter_": self.n_iter_,
            "inertia_history_": self.inertia_history_,
        }
        if self.random_state is not None:
            state["random_state"] = self.random_state
        return state

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "KMeansScratch":
        obj = cls(
            n_clusters=state.get("n_clusters", 8),
            max_iters=state.get("max_iters", 300),
            tol=state.get("tol", 1e-4),
            init=state.get("init", "random"),
            n_init=state.get("n_init", 1),
            random_state=state.get("random_state"),
        )
        obj.centroids_ = state.get("centroids_")
        obj.labels_ = state.get("labels_")
        obj.inertia_ = state.get("inertia_")
        obj.n_iter_ = state.get("n_iter_", 0)
        obj.inertia_history_ = state.get("inertia_history_")
        obj._fitted = obj.centroids_ is not None
        return obj
