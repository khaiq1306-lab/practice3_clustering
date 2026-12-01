"""Test cho src/algorithms/hierarchical.py (AgglomerativeScratch, cut_tree, dendrogram_coords)."""

import numpy as np
import pytest

from src.algorithms.hierarchical import AgglomerativeScratch, cut_tree, dendrogram_coords


def make_three_blobs(seed=0, n_per=40):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [10.0, 10.0], [-10.0, 10.0]])
    X, y = [], []
    for i, c in enumerate(centers):
        X.append(c + rng.normal(0.0, 0.5, size=(n_per, 2)))
        y.append(np.full(n_per, i))
    return np.vstack(X), np.concatenate(y)


def label_purity(labels_pred, labels_true):
    correct = 0
    for t in np.unique(labels_true):
        mask = labels_true == t
        _, counts = np.unique(labels_pred[mask], return_counts=True)
        correct += counts.max()
    return correct / len(labels_true)


@pytest.mark.parametrize("linkage", ["single", "complete", "average", "ward"])
def test_all_linkages_find_three_clusters(linkage):
    X, y = make_three_blobs()
    model = AgglomerativeScratch(n_clusters=3, linkage=linkage).fit(X)
    assert label_purity(model.labels_, y) >= 0.95
    assert model.cluster_centers_.shape == (3, 2)


def test_hand_example_single_linkage_5_points_1d():
    X = np.array([[0.0], [1.0], [5.0], [6.0], [20.0]])
    model = AgglomerativeScratch(n_clusters=2, linkage="single").fit(X)
    Z = model.linkage_matrix_
    expected = np.array([
        [0, 1, 1, 2],
        [2, 3, 1, 2],
        [5, 6, 4, 4],
        [4, 7, 14, 5],
    ], dtype=float)
    assert Z.shape == (4, 4)
    assert np.allclose(Z, expected)


@pytest.mark.parametrize("linkage", ["single", "complete", "average", "ward"])
def test_linkage_matrix_properties(linkage):
    X, _ = make_three_blobs()
    n = len(X)
    model = AgglomerativeScratch(n_clusters=3, linkage=linkage).fit(X)
    Z = model.linkage_matrix_
    assert Z.shape == (n - 1, 4)
    assert np.all(np.diff(Z[:, 2]) >= -1e-12)  # distance không giảm
    assert Z[-1, 3] == n                        # size dòng cuối = N
    assert model.n_leaves_ == n


def test_cut_tree_extremes_and_consistency():
    X, _ = make_three_blobs()
    n = len(X)
    model = AgglomerativeScratch(n_clusters=3, linkage="ward").fit(X)
    Z = model.linkage_matrix_

    labels_n = cut_tree(Z, n)
    assert len(np.unique(labels_n)) == n  # k=N: mỗi điểm 1 cụm
    labels_1 = cut_tree(Z, 1)
    assert np.all(labels_1 == 0)           # k=1: tất cả 1 cụm
    labels_3 = cut_tree(Z, 3)
    assert np.array_equal(labels_3, model.labels_)  # khớp labels_ khi k = n_clusters


def test_dendrogram_coords_structure():
    X, _ = make_three_blobs()
    n = len(X)
    model = AgglomerativeScratch(n_clusters=3).fit(X)
    coords = dendrogram_coords(model.linkage_matrix_)
    assert len(coords["icoord"]) == n - 1
    assert len(coords["dcoord"]) == n - 1
    assert sorted(coords["leaves"].tolist()) == list(range(n))
    for ic, dc in zip(coords["icoord"], coords["dcoord"]):
        assert len(ic) == 4 and len(dc) == 4
        assert ic[0] == ic[1] and ic[2] == ic[3]
        assert dc[1] == dc[2]


def test_state_roundtrip_predict_identical():
    X, _ = make_three_blobs()
    model = AgglomerativeScratch(n_clusters=3, linkage="average").fit(X)
    restored = AgglomerativeScratch.from_state(model.get_state())
    assert np.array_equal(restored.predict(X), model.predict(X))
    assert np.allclose(restored.cluster_centers_, model.cluster_centers_)


def test_invalid_linkage_raises():
    with pytest.raises(ValueError):
        AgglomerativeScratch(n_clusters=2, linkage="magic")


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        AgglomerativeScratch(n_clusters=2).predict(np.array([[0.0, 0.0]]))
