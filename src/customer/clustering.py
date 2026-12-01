"""Chạy 3 thuật toán phân cụm (tự viết) qua lưới tham số trên dữ liệu khách hàng đã scale."""

from __future__ import annotations

import numpy as np

from src.algorithms.dbscan import DBSCANScratch
from src.algorithms.hierarchical import AgglomerativeScratch, cut_tree
from src.algorithms.kmeans import KMeansScratch


def run_kmeans(
    X: np.ndarray,
    k_range: range = range(2, 11),
    init: str = "kmeans++",
    n_init: int = 10,
    random_state: int = 42,
) -> list[dict]:
    """K-means cho từng K trong k_range. Mỗi dict có thêm khóa "inertia"."""
    out = []
    for k in k_range:
        model = KMeansScratch(n_clusters=k, init=init, n_init=n_init, random_state=random_state)
        labels = model.fit_predict(X)
        out.append({
            "algo": "kmeans",
            "params": {"n_clusters": k, "init": init, "n_init": n_init, "random_state": random_state},
            "labels": labels,
            "n_clusters": k,
            "model": model,
            "inertia": model.inertia_,
        })
    return out


def run_dbscan(
    X: np.ndarray,
    eps_list: list[float] | None = None,
    min_samples_list: list[int] | None = None,
) -> list[dict]:
    """DBSCAN qua lưới eps x min_samples. Mặc định eps 0.2..0.8 bước 0.1, min_samples [3,5,8]."""
    if eps_list is None:
        eps_list = [round(0.2 + 0.1 * i, 10) for i in range(7)]
    if min_samples_list is None:
        min_samples_list = [3, 5, 8]
    out = []
    for eps in eps_list:
        for ms in min_samples_list:
            model = DBSCANScratch(eps=eps, min_samples=ms)
            labels = model.fit_predict(X)
            out.append({
                "algo": "dbscan",
                "params": {"eps": eps, "min_samples": ms},
                "labels": labels,
                "n_clusters": model.n_clusters_,
                "model": model,
            })
    return out


def run_agglomerative(
    X: np.ndarray,
    k_range: range = range(2, 11),
    linkages: tuple[str, ...] = ("ward", "average", "complete", "single"),
) -> list[dict]:
    """Agglomerative cho từng (linkage, K). Fit một lần mỗi linkage rồi cut_tree theo K
    (linkage matrix không phụ thuộc K) để tiết kiệm thời gian."""
    out = []
    for linkage in linkages:
        base = AgglomerativeScratch(n_clusters=2, linkage=linkage).fit(X)
        Z = base.linkage_matrix_
        for k in k_range:
            labels = cut_tree(Z, k)
            centers = np.vstack([X[labels == c].mean(axis=0) for c in range(k)])
            model = AgglomerativeScratch.from_state({
                **base.get_state(),
                "n_clusters": k,
                "labels_": labels,
                "cluster_centers_": centers,
            })
            out.append({
                "algo": "agglomerative",
                "params": {"n_clusters": k, "linkage": linkage},
                "labels": labels,
                "n_clusters": k,
                "model": model,
            })
    return out


def run_all(X: np.ndarray) -> list[dict]:
    """Gộp kết quả 3 thuật toán với tham số mặc định. Mỗi dict có khóa:
    algo, params, labels, n_clusters (không tính nhiễu), model (K-means còn có inertia)."""
    return run_kmeans(X) + run_dbscan(X) + run_agglomerative(X)
