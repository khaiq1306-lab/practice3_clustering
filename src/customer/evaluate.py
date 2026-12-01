"""Đánh giá các cấu hình phân cụm bằng silhouette, Davies-Bouldin, elbow; chọn mô hình tốt nhất."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.algorithms.metrics import davies_bouldin_score, silhouette_score


def compute_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    """Tính silhouette, davies_bouldin, n_clusters (không tính nhiễu), n_noise.

    Nếu số cụm < 2 thì silhouette và davies_bouldin là NaN (bắt ValueError từ metrics).
    """
    labels = np.asarray(labels)
    n_clusters = int(len(np.unique(labels[labels != -1])))
    n_noise = int(np.sum(labels == -1))
    if n_clusters < 2:
        sil = np.nan
        db = np.nan
    else:
        try:
            sil = silhouette_score(X, labels)
        except ValueError:
            sil = np.nan
        try:
            db = davies_bouldin_score(X, labels)
        except ValueError:
            db = np.nan
    return {
        "silhouette": sil,
        "davies_bouldin": db,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
    }


def build_results_table(X: np.ndarray, results: list[dict]) -> pd.DataFrame:
    """Mỗi dòng = 1 cấu hình: algo, params (chuỗi), n_clusters, n_noise, silhouette,
    davies_bouldin, result_index (vị trí trong results), inertia (nếu là K-means).
    Sắp xếp theo silhouette giảm dần."""
    rows = []
    for i, r in enumerate(results):
        m = compute_metrics(X, r["labels"])
        row = {
            "result_index": i,
            "algo": r["algo"],
            "params": str(r["params"]),
            "n_clusters": m["n_clusters"],
            "n_noise": m["n_noise"],
            "silhouette": m["silhouette"],
            "davies_bouldin": m["davies_bouldin"],
        }
        if "inertia" in r:
            row["inertia"] = r["inertia"]
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.sort_values("silhouette", ascending=False, na_position="last").reset_index(drop=True)


def elbow_data(results: list[dict]) -> pd.DataFrame:
    """Bảng k, inertia từ các kết quả K-means (vẽ elbow)."""
    rows = [
        {"k": r["params"]["n_clusters"], "inertia": r["inertia"]}
        for r in results
        if r["algo"] == "kmeans"
    ]
    return pd.DataFrame(rows).sort_values("k").reset_index(drop=True)


def _filter_valid(table: pd.DataFrame, min_clusters: int, max_clusters: int) -> pd.DataFrame:
    return table[
        (table["n_clusters"] >= min_clusters)
        & (table["n_clusters"] <= max_clusters)
        & table["silhouette"].notna()
    ]


def select_best(table: pd.DataFrame, min_clusters: int = 3, max_clusters: int = 8) -> pd.Series:
    """Dòng có silhouette cao nhất trong khoảng số cụm cho phép."""
    f = _filter_valid(table, min_clusters, max_clusters)
    if f.empty:
        raise ValueError(
            f"Không có cấu hình nào có số cụm trong [{min_clusters}, {max_clusters}] và silhouette hợp lệ."
        )
    return f.sort_values("silhouette", ascending=False).iloc[0]


def select_best_per_algo(
    table: pd.DataFrame, min_clusters: int = 3, max_clusters: int = 8
) -> dict[str, pd.Series]:
    """Dòng tốt nhất của từng thuật toán (bỏ qua thuật toán không có cấu hình hợp lệ)."""
    out: dict[str, pd.Series] = {}
    for algo in table["algo"].unique():
        f = _filter_valid(table[table["algo"] == algo], min_clusters, max_clusters)
        if not f.empty:
            out[algo] = f.sort_values("silhouette", ascending=False).iloc[0]
    return out
