"""Các hàm vẽ biểu đồ cho phần phân khúc khách hàng (elbow, silhouette, cụm 2D/3D, dendrogram)."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.algorithms.hierarchical import dendrogram_coords


def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_elbow(elbow_df: pd.DataFrame, path: str) -> None:
    """Đường elbow: inertia theo K."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(elbow_df["k"], elbow_df["inertia"], marker="o", color="steelblue")
    ax.set_xlabel("K (số cụm)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_title("Elbow - chọn K cho K-means")
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_silhouette_vs_k(results_table: pd.DataFrame, path: str) -> None:
    """Đường silhouette theo số cụm, mỗi thuật toán một đường."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for algo, g in results_table.groupby("algo"):
        g = g.dropna(subset=["silhouette"]).sort_values("n_clusters")
        if len(g):
            ax.plot(g["n_clusters"], g["silhouette"], marker="o", label=algo)
    ax.set_xlabel("Số cụm")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Silhouette theo số cụm, từng thuật toán")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_clusters_2d(
    df: pd.DataFrame, labels: np.ndarray, x: str, y: str, path: str, title: str = ""
) -> None:
    """Scatter 2 chiều theo nhãn cụm; điểm nhiễu (-1) màu xám; vẽ tâm cụm bằng dấu X."""
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(set(labels.tolist())):
        m = labels == c
        if c == -1:
            ax.scatter(df.loc[m, x], df.loc[m, y], c="gray", s=18, alpha=0.6, label="noise (-1)")
        else:
            ax.scatter(df.loc[m, x], df.loc[m, y], c=[plt.cm.tab10(c % 10)], s=18,
                       alpha=0.8, label=f"cluster {c}")
            ax.scatter(df.loc[m, x].mean(), df.loc[m, y].mean(), marker="X", s=220,
                       c="black", edgecolors="white", zorder=5)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{x} vs {y}")
    ax.legend(loc="best", fontsize=8)
    _save(fig, path)


def plot_clusters_3d(df: pd.DataFrame, labels: np.ndarray, path: str, title: str = "") -> None:
    """Scatter 3D age, annual_income, spending_score theo nhãn cụm."""
    labels = np.asarray(labels)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for c in sorted(set(labels.tolist())):
        m = labels == c
        if c == -1:
            ax.scatter(df.loc[m, "age"], df.loc[m, "annual_income"], df.loc[m, "spending_score"],
                       c="gray", s=15, alpha=0.5, label="noise (-1)")
        else:
            ax.scatter(df.loc[m, "age"], df.loc[m, "annual_income"], df.loc[m, "spending_score"],
                       c=[plt.cm.tab10(c % 10)], s=15, alpha=0.8, label=f"cluster {c}")
    ax.set_xlabel("age")
    ax.set_ylabel("annual_income (k$)")
    ax.set_zlabel("spending_score")
    ax.set_title(title or "Các cụm khách hàng (3D)")
    ax.legend(loc="best", fontsize=8)
    _save(fig, path)


def plot_dendrogram(linkage_matrix: np.ndarray, path: str, n_clusters: int | None = None) -> None:
    """Vẽ dendrogram bằng toạ độ tự tính từ dendrogram_coords.

    Nếu n_clusters được cho, vẽ đường ngang cắt cây ở độ cao nằm giữa distance của
    lần gộp thứ (N-K) và (N-K+1). Ẩn nhãn lá.
    """
    coords = dendrogram_coords(linkage_matrix)
    fig, ax = plt.subplots(figsize=(14, 6))
    for xs, ys in zip(coords["icoord"], coords["dcoord"]):
        ax.plot(xs, ys, color="steelblue", linewidth=1.0)

    if n_clusters is not None:
        Z = np.asarray(linkage_matrix, dtype=np.float64)
        n = Z.shape[0] + 1
        idx = n - n_clusters  # số lần gộp đã thực hiện khi còn K cụm
        if idx <= 0:
            cut = float(Z[0, 2]) / 2.0
        elif idx >= n - 1:
            cut = float(Z[-1, 2]) * 1.05
        else:
            cut = float((Z[idx - 1, 2] + Z[idx, 2]) / 2.0)
        ax.axhline(cut, color="red", linestyle="--", linewidth=1.5,
                   label=f"cắt tại K={n_clusters} (độ cao {cut:.3f})")
        ax.legend()

    ax.set_title("Dendrogram (agglomerative)")
    ax.set_xlabel("điểm dữ liệu (ẩn nhãn lá)")
    ax.set_ylabel("distance")
    ax.set_xticks([])
    _save(fig, path)
