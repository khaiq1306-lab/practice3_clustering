"""Phân đoạn ảnh bằng KMeansScratch: K-means trên pixel rồi thay pixel bằng centroid."""

from __future__ import annotations

import numpy as np

from src.algorithms.kmeans import KMeansScratch
from src.image_seg.color_spaces import convert_back_to_rgb, convert_color_space
from src.image_seg.image_io import flatten_pixels, unflatten_pixels


def segment_image(
    img_rgb: np.ndarray,
    k: int,
    color_space: str = "RGB",
    random_state: int = 42,
    max_iters: int = 100,
) -> dict:
    """Phân đoạn ảnh img_rgb (uint8 RGB) thành k cụm màu.

    Trình tự: convert_color_space -> flatten_pixels -> KMeansScratch(k, init='kmeans++').fit
    -> thay pixel bằng centroid cụm -> unflatten_pixels -> convert_back_to_rgb.

    Trả dict với khóa: segmented (uint8 RGB cùng kích thước), labels (H x W),
    centroids (k x 3 theo color space đã dùng), centroids_rgb (k x 3 uint8),
    inertia, n_iter, model, pixels (N x 3 float64), shape.
    """
    space = str(color_space).upper()
    img_conv = convert_color_space(img_rgb, space)          # (H, W, 3) float64
    pixels, shape = flatten_pixels(img_conv)                # (N, 3)

    model = KMeansScratch(n_clusters=k, init="kmeans++", n_init=3,
                          max_iters=max_iters, random_state=random_state)
    labels = model.fit_predict(pixels)

    segmented_pixels = model.centroids_[labels]             # (N, 3) trong color space đã dùng
    segmented_conv = unflatten_pixels(segmented_pixels, shape)
    segmented_rgb = convert_back_to_rgb(segmented_conv, space)

    centroids_rgb = convert_back_to_rgb(model.centroids_[None, ...].reshape(1, k, 3), space)[0]

    return {
        "segmented": segmented_rgb,
        "labels": labels.reshape(shape[0], shape[1]),
        "centroids": model.centroids_,
        "centroids_rgb": centroids_rgb,
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "model": model,
        "pixels": pixels,
        "shape": shape,
    }


def segment_multiple_k(
    img_rgb: np.ndarray, k_list: list[int], color_space: str = "RGB"
) -> dict[int, dict]:
    """Chạy segment_image cho nhiều giá trị K, trả dict {k: kết_quả}."""
    return {k: segment_image(img_rgb, k, color_space=color_space) for k in k_list}
