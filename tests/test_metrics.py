"""Test cho src/algorithms/metrics.py (silhouette, Davies-Bouldin, inertia)."""

import numpy as np
import pytest

from src.algorithms.metrics import (
    silhouette_samples,
    silhouette_score,
    davies_bouldin_score,
    inertia_score,
)


def test_silhouette_hand_example_1d():
    # X = [0,1,10,11], nhãn [0,0,1,1]
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])
    s = silhouette_samples(X, labels)
    # s(0): a=1, b=(10+11)/2=10.5 -> 9.5/10.5; s(1): a=1, b=9.5 -> 8.5/9.5
    expected = np.array([9.5 / 10.5, 8.5 / 9.5, 8.5 / 9.5, 9.5 / 10.5])
    assert np.allclose(s, expected)
    assert silhouette_score(X, labels) == pytest.approx(expected.mean())


def test_well_separated_clusters_near_perfect():
    rng = np.random.default_rng(0)
    a = rng.normal([0.0, 0.0], 0.1, size=(30, 2))
    b = rng.normal([10.0, 10.0], 0.1, size=(30, 2))
    X = np.vstack([a, b])
    labels = np.array([0] * 30 + [1] * 30)
    assert silhouette_score(X, labels) > 0.95
    assert davies_bouldin_score(X, labels) < 0.1


def test_random_labels_near_zero_or_negative():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 2))
    labels = rng.integers(0, 3, size=100)
    # nhãn ngẫu nhiên trên dữ liệu không có cụm: silhouette gần 0 hoặc âm
    assert silhouette_score(X, labels) < 0.2


def test_singleton_cluster_has_s_zero():
    X = np.array([[0.0], [1.0], [100.0]])
    labels = np.array([0, 0, 1])  # cụm 1 chỉ có 1 điểm
    s = silhouette_samples(X, labels)
    assert s[2] == 0.0


def test_noise_points_get_nan_and_do_not_affect_score():
    rng = np.random.default_rng(2)
    a = rng.normal([0.0], 0.1, size=(20, 1))
    b = rng.normal([10.0], 0.1, size=(20, 1))
    X = np.vstack([a, b, [[500.0]]])
    labels = np.array([0] * 20 + [1] * 20 + [-1])
    s = silhouette_samples(X, labels)
    assert np.isnan(s[-1])
    score_with_noise = silhouette_score(X, labels)
    score_without = silhouette_score(X[:-1], labels[:-1])
    assert score_with_noise == pytest.approx(score_without)


def test_single_cluster_raises_value_error():
    X = np.array([[0.0], [1.0], [2.0]])
    labels = np.zeros(3, dtype=int)
    with pytest.raises(ValueError):
        silhouette_samples(X, labels)
    with pytest.raises(ValueError):
        silhouette_score(X, labels)
    with pytest.raises(ValueError):
        davies_bouldin_score(X, labels)


def test_all_noise_raises_value_error():
    X = np.array([[0.0], [1.0]])
    labels = np.array([-1, -1])
    with pytest.raises(ValueError):
        silhouette_score(X, labels)


def test_sample_size_close_to_full_and_reproducible():
    rng = np.random.default_rng(3)
    a = rng.normal([0.0, 0.0], 0.5, size=(60, 2))
    b = rng.normal([8.0, 8.0], 0.5, size=(60, 2))
    X = np.vstack([a, b])
    labels = np.array([0] * 60 + [1] * 60)
    full = silhouette_score(X, labels)
    s1 = silhouette_score(X, labels, sample_size=60, random_state=42)
    s2 = silhouette_score(X, labels, sample_size=60, random_state=42)
    assert s1 == s2                      # cùng random_state -> lặp lại được
    assert abs(s1 - full) < 0.05         # gần giá trị toàn bộ


def test_inertia_matches_hand_computation():
    X = np.array([[0.0, 0.0], [2.0, 0.0]])
    labels = np.array([0, 0])
    # tâm = (1, 0); inertia = 1^2 + 1^2 = 2
    assert inertia_score(X, labels) == pytest.approx(2.0)
    # với centroids cho trước
    assert inertia_score(X, labels, centroids=np.array([[1.0, 0.0]])) == pytest.approx(2.0)
    # điểm nhiễu không tính
    X3 = np.array([[0.0], [2.0], [100.0]])
    labels3 = np.array([0, 0, -1])
    assert inertia_score(X3, labels3) == pytest.approx(2.0)
