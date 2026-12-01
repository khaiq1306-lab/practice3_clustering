"""Vẽ ảnh gốc và ảnh phân đoạn cạnh nhau, lưới nhiều K, và dải màu palette centroid."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_side_by_side(original: np.ndarray, segmented: np.ndarray, title: str, path: str) -> None:
    """1 hàng 2 ô: ảnh gốc và ảnh phân đoạn, tiêu đề 'Original' và 'Segmented (K=...)'. Tắt trục."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[1].imshow(segmented)
    axes[1].set_title(title)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, path)


def show_k_grid(original: np.ndarray, results: dict[int, dict], path: str) -> None:
    """Ô đầu là ảnh gốc, các ô sau là ảnh phân đoạn theo từng K; tiêu đề mỗi ô ghi K."""
    n = len(results) + 1
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    axes[0].imshow(original)
    axes[0].set_title("Original")
    for ax, (k, res) in zip(axes[1:], sorted(results.items())):
        ax.imshow(res["segmented"])
        ax.set_title(f"K={k}")
    for ax in axes:
        ax.axis("off")
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    _save(fig, path)


def show_palette(centroids_rgb: np.ndarray, path: str) -> None:
    """Dải màu gồm K centroid (mỗi cụm một vạch màu)."""
    centroids_rgb = np.asarray(centroids_rgb, dtype=np.uint8)
    k = centroids_rgb.shape[0]
    strip = centroids_rgb.reshape(1, k, 3)
    strip = np.repeat(strip, 40, axis=0)  # nhân chiều cao cho dễ nhìn
    fig, ax = plt.subplots(figsize=(max(6, k), 2))
    ax.imshow(strip)
    ax.set_xticks(np.arange(k) + 0.5)
    ax.set_xticklabels([f"c{i}" for i in range(k)])
    ax.set_yticks([])
    ax.set_title("Palette K centroid (RGB)")
    _save(fig, path)
