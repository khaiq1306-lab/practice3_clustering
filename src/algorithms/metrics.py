"""Metric phân cụm tự cài hoàn toàn bằng NumPy: silhouette, Davies-Bouldin, inertia."""

from __future__ import annotations

import numpy as np

from src.algorithms.kmeans import euclidean_distances


def _prepare(X: np.ndarray, labels: np.ndarray, ignore_noise: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn hóa đầu vào: trả (X_valid, labels_valid, index_map) với index_map cho vị trí
    trong mảng gốc (dùng để trả NaN cho điểm nhiễu)."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    if X.ndim != 2:
        raise ValueError(f"X phải là mảng 2D, nhận được ndim={X.ndim}.")
    if labels.shape[0] != X.shape[0]:
        raise ValueError("labels và X phải có cùng số hàng.")
    if ignore_noise:
        mask = labels != -1
    else:
        mask = np.ones(X.shape[0], dtype=bool)
    idx = np.flatnonzero(mask)
    X_valid = X[idx]
    labels_valid = labels[idx].astype(np.int64)
    unique = np.unique(labels_valid)
    if unique.shape[0] < 2:
        raise ValueError(
            f"Cần ít nhất 2 cụm để tính metric (không tính nhiễu), hiện có {unique.shape[0]}."
        )
    return X_valid, labels_valid, idx


def silhouette_samples(X: np.ndarray, labels: np.ndarray, ignore_noise: bool = True) -> np.ndarray:
    """s(i) cho từng điểm. Điểm nhiễu (-1) trả NaN nếu ignore_noise=True.

    Cụm 1 điểm có s = 0. Ném ValueError nếu còn dưới 2 cụm (sau khi bỏ nhiễu).
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = X.shape[0]
    X_valid, labels_valid, idx = _prepare(X, labels, ignore_noise)

    uniq = np.unique(labels_valid)
    k = len(uniq)
    # Ánh xạ nhãn gốc -> chỉ số cụm 0..K-1
    label_idx = np.searchsorted(uniq, labels_valid)

    D = euclidean_distances(X_valid, X_valid)  # N x N
    onehot = np.zeros((len(X_valid), k))
    onehot[np.arange(len(X_valid)), label_idx] = 1.0
    cluster_sum = D @ onehot            # cluster_sum[i, c] = tổng d(i, j) với j thuộc cụm c
    size = onehot.sum(axis=0)           # số điểm mỗi cụm

    same = cluster_sum[np.arange(len(X_valid)), label_idx]
    a = np.where(size[label_idx] > 1, same / np.maximum(size[label_idx] - 1, 1), 0.0)

    mean_other = cluster_sum / size[None, :]              # mean_other[i, c] = mean d(i, j in c)
    mean_other[np.arange(len(X_valid)), label_idx] = np.inf  # loại chính cụm của i
    b = mean_other.min(axis=1)

    denom = np.maximum(a, b)
    s = np.where(denom > 0, (b - a) / np.where(denom > 0, denom, 1.0), 0.0)
    s = np.where(size[label_idx] == 1, 0.0, s)  # cụm 1 điểm: quy ước s = 0

    out = np.full(n, np.nan, dtype=np.float64)
    out[idx] = s
    return out


def silhouette_score(
    X: np.ndarray,
    labels: np.ndarray,
    ignore_noise: bool = True,
    sample_size: int | None = None,
    random_state: int | None = None,
) -> float:
    """Trung bình silhouette_samples. Nếu sample_size đặt thì lấy mẫu con ngẫu nhiên
    không lặp (có random_state để tái lập) rồi tính trung bình trên mẫu."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    if sample_size is not None:
        if ignore_noise:
            valid = np.flatnonzero(labels != -1)
        else:
            valid = np.arange(len(labels))
        if sample_size >= len(valid):
            sample_idx = valid
        else:
            rng = np.random.default_rng(random_state)
            sample_idx = rng.choice(valid, size=sample_size, replace=False)
        X_s = X[sample_idx]
        labels_s = labels[sample_idx]
    else:
        X_s, labels_s = X, labels
    s = silhouette_samples(X_s, labels_s, ignore_noise=ignore_noise)
    s = s[~np.isnan(s)]
    if s.size == 0:
        raise ValueError("Không còn điểm hợp lệ để tính silhouette.")
    return float(np.mean(s))


def davies_bouldin_score(X: np.ndarray, labels: np.ndarray, ignore_noise: bool = True) -> float:
    """Davies-Bouldin: trung bình over các cụm của max tỉ số (S_i+S_j)/M_ij. Thấp là tốt."""
    X_valid, labels_valid, _ = _prepare(X, labels, ignore_noise)
    uniq = np.unique(labels_valid)
    k = len(uniq)

    centroids = np.vstack([X_valid[labels_valid == c].mean(axis=0) for c in uniq])
    # S_i: khoảng cách trung bình tới tâm cụm
    D = euclidean_distances(X_valid, centroids)  # N x K
    label_idx = np.searchsorted(uniq, labels_valid)
    S = np.zeros(k)
    for c in range(k):
        mask = label_idx == c
        S[c] = D[mask, c].mean() if np.any(mask) else 0.0

    M = euclidean_distances(centroids, centroids)  # K x K
    with np.errstate(divide="ignore", invalid="ignore"):
        R = (S[:, None] + S[None, :]) / M
    np.fill_diagonal(R, -np.inf)  # bỏ chính nó khi lấy max
    return float(np.mean(R.max(axis=1)))


def inertia_score(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray | None = None) -> float:
    """Tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm của nó.

    Nếu centroids=None thì tự tính tâm từng cụm (mean các điểm thuộc cụm).
    Điểm nhiễu (-1) không được tính.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    mask = labels != -1
    X_valid = X[mask]
    labels_valid = labels[mask].astype(np.int64)
    if X_valid.shape[0] == 0:
        return 0.0
    if centroids is None:
        uniq = np.unique(labels_valid)
        cents = np.vstack([X_valid[labels_valid == c].mean(axis=0) for c in uniq])
        label_idx = np.searchsorted(uniq, labels_valid)
    else:
        cents = np.asarray(centroids, dtype=np.float64)
        label_idx = labels_valid  # giả định nhãn đã là 0..K-1 đúng thứ tự centroids
    diff = X_valid - cents[label_idx]
    return float(np.sum(diff * diff))
