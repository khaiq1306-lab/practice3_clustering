"""Test cho src/algorithms/kmeans.py (KMeansScratch, euclidean_distances)."""

import numpy as np
import pytest

from src.algorithms.kmeans import KMeansScratch, euclidean_distances


def make_three_blobs(seed=0, n_per=50):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [10.0, 10.0], [-10.0, 10.0]])
    X, y = [], []
    for i, c in enumerate(centers):
        X.append(c + rng.normal(0.0, 0.5, size=(n_per, 2)))
        y.append(np.full(n_per, i))
    return np.vstack(X), np.concatenate(y)


def label_purity(labels_pred, labels_true):
    """Tỉ lệ điểm được gán đúng cụm sau khi hoán vị nhãn tối ưu (majority vote)."""
    correct = 0
    for t in np.unique(labels_true):
        mask = labels_true == t
        vals, counts = np.unique(labels_pred[mask], return_counts=True)
        correct += counts.max()
    return correct / len(labels_true)


# ------------------------- euclidean_distances -------------------------


def test_euclidean_distances_hand_example():
    X = np.array([[0.0, 0.0], [3.0, 4.0]])
    C = np.array([[0.0, 0.0], [1.0, 1.0]])
    D = euclidean_distances(X, C)
    expected = np.array([[0.0, np.sqrt(2.0)], [5.0, np.sqrt(13.0)]])
    assert D.shape == (2, 2)
    assert np.allclose(D, expected)


def test_euclidean_distances_matches_loop():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 4))
    C = rng.normal(size=(5, 4))
    D = euclidean_distances(X, C)
    for i in range(20):
        for k in range(5):
            assert D[i, k] == pytest.approx(np.linalg.norm(X[i] - C[k]))


# ------------------------- KMeansScratch -------------------------


def test_finds_three_well_separated_clusters():
    X, y = make_three_blobs()
    km = KMeansScratch(n_clusters=3, init="kmeans++", n_init=5, random_state=42)
    labels = km.fit_predict(X)
    assert label_purity(labels, y) >= 0.95
    assert km.centroids_.shape == (3, 2)
    assert km.labels_.shape == (len(X),)


def test_inertia_history_non_increasing():
    X, _ = make_three_blobs()
    km = KMeansScratch(n_clusters=3, n_init=1, random_state=0).fit(X)
    diff = np.diff(km.inertia_history_)
    assert np.all(diff <= 1e-9)
    assert km.inertia_ == pytest.approx(km.inertia_history_[-1], rel=1e-6, abs=1e-6)


def test_same_random_state_same_result():
    X, _ = make_three_blobs()
    l1 = KMeansScratch(n_clusters=3, random_state=7).fit_predict(X)
    l2 = KMeansScratch(n_clusters=3, random_state=7).fit_predict(X)
    assert np.array_equal(l1, l2)


def test_n_clusters_1_runs_and_no_empty_cluster():
    X, _ = make_three_blobs()
    km = KMeansScratch(n_clusters=1, random_state=0).fit(X)
    assert np.all(km.labels_ == 0)
    assert km.centroids_.shape == (1, 2)


def test_kmeans_pp_not_worse_than_random():
    X, _ = make_three_blobs()
    km_random = KMeansScratch(n_clusters=3, init="random", n_init=5, random_state=1).fit(X)
    km_pp = KMeansScratch(n_clusters=3, init="kmeans++", n_init=5, random_state=1).fit(X)
    assert km_pp.inertia_ <= km_random.inertia_ * 1.1


def test_state_roundtrip_predict_identical():
    X, _ = make_three_blobs()
    km = KMeansScratch(n_clusters=3, random_state=3).fit(X)
    restored = KMeansScratch.from_state(km.get_state())
    assert np.array_equal(restored.predict(X), km.predict(X))
    assert np.allclose(restored.centroids_, km.centroids_)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        KMeansScratch(n_clusters=2).predict(np.array([[0.0, 0.0]]))


def test_invalid_init_raises():
    with pytest.raises(ValueError):
        KMeansScratch(n_clusters=2, init="magic")
