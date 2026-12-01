"""Agglomerative clustering tự cài bằng NumPy, kèm tự tính toạ độ vẽ dendrogram."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.algorithms.kmeans import euclidean_distances

LINKAGES = ("single", "complete", "average", "ward")


def cut_tree(linkage_matrix: np.ndarray, n_clusters: int) -> np.ndarray:
    """Cắt cây: thực hiện N - n_clusters lần gộp đầu (bỏ n_clusters-1 lần gộp cuối).

    Trả nhãn 0..K-1 đánh theo thứ tự xuất hiện của điểm (duyệt 0, 1, 2, ...).
    """
    Z = np.asarray(linkage_matrix, dtype=np.float64)
    n = Z.shape[0] + 1
    if not 1 <= n_clusters <= n:
        raise ValueError(f"n_clusters phải trong [1, {n}], nhận được {n_clusters}.")

    parent = list(range(2 * n - 1))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_merges = n - n_clusters
    for i in range(n_merges):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        parent[n + i] = a  # cụm mới kế thừa root của cụm con a
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    root_to_label: dict[int, int] = {}
    labels = np.zeros(n, dtype=np.int64)
    next_label = 0
    for i in range(n):
        r = find(i)
        if r not in root_to_label:
            root_to_label[r] = next_label
            next_label += 1
        labels[i] = root_to_label[r]
    return labels


def dendrogram_coords(linkage_matrix: np.ndarray) -> dict[str, Any]:
    """Tính toạ độ vẽ dendrogram từ linkage matrix.

    Trả dict với "leaves" (thứ tự lá, hoán vị của 0..N-1), "icoord" và "dcoord"
    (mỗi phần tử là list 4 điểm cho một lần gộp, theo quy ước x_vẽ = 10*x + 5).
    """
    Z = np.asarray(linkage_matrix, dtype=np.float64)
    n = Z.shape[0] + 1

    def leaves_of(node: int) -> list[int]:
        if node < n:
            return [node]
        i = node - n
        return leaves_of(int(Z[i, 0])) + leaves_of(int(Z[i, 1]))

    all_leaves = leaves_of(2 * n - 2)  # cụm cuối cùng
    leaf_pos = {leaf: idx for idx, leaf in enumerate(all_leaves)}

    def x_of(node: int) -> float:
        if node < n:
            return float(leaf_pos[node])
        i = node - n
        return (x_of(int(Z[i, 0])) + x_of(int(Z[i, 1]))) / 2.0

    icoord: list[list[float]] = []
    dcoord: list[list[float]] = []
    for i in range(n - 1):
        a, b, dist = int(Z[i, 0]), int(Z[i, 1]), float(Z[i, 2])
        xa, xb = x_of(a), x_of(b)
        da = float(Z[a - n, 2]) if a >= n else 0.0
        db = float(Z[b - n, 2]) if b >= n else 0.0
        icoord.append([10 * xa + 5, 10 * xa + 5, 10 * xb + 5, 10 * xb + 5])
        dcoord.append([da, dist, dist, db])

    return {"leaves": np.asarray(all_leaves, dtype=np.int64), "icoord": icoord, "dcoord": dcoord}


class AgglomerativeScratch:
    """Agglomerative bottom-up với 4 linkage, kèm linkage matrix và tâm cụm."""

    def __init__(self, n_clusters: int = 2, linkage: str = "ward") -> None:
        if linkage not in LINKAGES:
            raise ValueError(f"linkage phải là một trong {LINKAGES}, nhận được '{linkage}'.")
        if n_clusters < 1:
            raise ValueError("n_clusters phải >= 1.")
        self.n_clusters = int(n_clusters)
        self.linkage = linkage

        self.linkage_matrix_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.cluster_centers_: np.ndarray | None = None
        self.n_leaves_: int = 0
        self._fitted = False

    def fit(self, X: np.ndarray) -> "AgglomerativeScratch":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X phải là mảng 2D (N x D), nhận được ndim={X.ndim}.")
        n = X.shape[0]
        if n < 2:
            raise ValueError("Cần ít nhất 2 điểm để phân cụm phân cấp.")

        D = euclidean_distances(X, X)
        # Ward làm việc trên bình phương khoảng cách
        M = D * D if self.linkage == "ward" else D.copy()
        M = np.zeros((2 * n - 1, 2 * n - 1), dtype=np.float64)
        M[:n, :n] = D * D if self.linkage == "ward" else D

        active: list[int] = list(range(n))
        size = {i: 1 for i in range(n)}
        Z = np.zeros((n - 1, 4), dtype=np.float64)

        for step in range(n - 1):
            ids = np.asarray(active)
            sub = M[np.ix_(ids, ids)]
            upper = np.triu(np.ones_like(sub, dtype=bool), k=1)
            sub_masked = np.where(upper, sub, np.inf)
            flat = int(np.argmin(sub_masked))
            a_idx, b_idx = np.unravel_index(flat, sub_masked.shape)
            id_a, id_b = int(ids[a_idx]), int(ids[b_idx])
            if id_a > id_b:
                id_a, id_b = id_b, id_a

            d_ab = float(M[id_a, id_b])
            dist = float(np.sqrt(d_ab)) if self.linkage == "ward" else d_ab
            size_new = size[id_a] + size[id_b]
            id_new = n + step
            Z[step] = [id_a, id_b, dist, size_new]

            others = [i for i in active if i != id_a and i != id_b]
            if others:
                o = np.asarray(others)
                dak = M[id_a, o]
                dbk = M[id_b, o]
                sak = np.asarray([size[i] for i in others], dtype=np.float64)
                sa, sb = float(size[id_a]), float(size[id_b])
                if self.linkage == "single":
                    new = np.minimum(dak, dbk)
                elif self.linkage == "complete":
                    new = np.maximum(dak, dbk)
                elif self.linkage == "average":
                    new = (sa * dak + sb * dbk) / (sa + sb)
                else:  # ward trên bình phương khoảng cách (Lance-Williams)
                    new = ((sa + sak) * dak + (sb + sak) * dbk - sak * d_ab) / (sa + sb + sak)
                    new = np.maximum(new, 0.0)
                M[id_new, o] = new
                M[o, id_new] = new

            active.remove(id_a)
            active.remove(id_b)
            active.append(id_new)
            size[id_new] = size_new

        self.linkage_matrix_ = Z
        self.n_leaves_ = n
        self.labels_ = cut_tree(Z, self.n_clusters)
        k = int(self.labels_.max()) + 1
        self.cluster_centers_ = np.vstack(
            [X[self.labels_ == c].mean(axis=0) for c in range(k)]
        )
        self._fitted = True
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """Gán điểm mới vào cụm có tâm gần nhất."""
        if not self._fitted:
            raise RuntimeError("Model chưa được fit. Gọi fit(X) trước.")
        X_new = np.asarray(X_new, dtype=np.float64)
        if X_new.ndim != 2:
            raise ValueError(f"X_new phải là mảng 2D, nhận được ndim={X_new.ndim}.")
        D = euclidean_distances(X_new, self.cluster_centers_)
        return np.argmin(D, axis=1)

    def get_state(self) -> dict[str, Any]:
        return {
            "n_clusters": self.n_clusters,
            "linkage": self.linkage,
            "linkage_matrix_": self.linkage_matrix_,
            "labels_": self.labels_,
            "cluster_centers_": self.cluster_centers_,
            "n_leaves_": self.n_leaves_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "AgglomerativeScratch":
        obj = cls(n_clusters=state.get("n_clusters", 2), linkage=state.get("linkage", "ward"))
        obj.linkage_matrix_ = state.get("linkage_matrix_")
        obj.labels_ = state.get("labels_")
        obj.cluster_centers_ = state.get("cluster_centers_")
        obj.n_leaves_ = state.get("n_leaves_", 0)
        obj._fitted = obj.linkage_matrix_ is not None and obj.cluster_centers_ is not None
        return obj
