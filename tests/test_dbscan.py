"""Test cho src/algorithms/dbscan.py (DBSCANScratch)."""

import numpy as np
import pytest

from src.algorithms.dbscan import DBSCANScratch


def make_two_dense_clusters_with_noise(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(loc=[0.0, 0.0], scale=0.15, size=(40, 2))
    b = rng.normal(loc=[8.0, 8.0], scale=0.15, size=(40, 2))
    noise = np.array([[4.0, -3.0], [-5.0, 5.0], [12.0, 0.0]])
    X = np.vstack([a, b, noise])
    return X


def test_two_clusters_and_noise_detected():
    X = make_two_dense_clusters_with_noise()
    db = DBSCANScratch(eps=0.6, min_samples=5).fit(X)
    assert db.n_clusters_ == 2
    assert db.n_noise_ == 3
    assert set(np.unique(db.labels_)) == {-1, 0, 1}
    # 3 điểm nhiễu rải xa phải có nhãn -1
    assert np.all(db.labels_[-3:] == -1)


def test_hand_example_1d():
    # Ví dụ tay trong docs: X = [0, 0.1, 0.2, 0.45, 5, 5.1, 5.2, 10], eps=0.3, min_samples=3
    X = np.array([[0.0], [0.1], [0.2], [0.45], [5.0], [5.1], [5.2], [10.0]])
    db = DBSCANScratch(eps=0.3, min_samples=3).fit(X)
    expected = np.array([0, 0, 0, 0, 1, 1, 1, -1])
    assert np.array_equal(db.labels_, expected)
    assert db.n_clusters_ == 2
    assert db.n_noise_ == 1
    # 0.45 là border point của cụm 0 (không phải core)
    assert 3 not in db.core_sample_indices_


def test_huge_eps_single_cluster():
    X = make_two_dense_clusters_with_noise()
    db = DBSCANScratch(eps=1000.0, min_samples=3).fit(X)
    assert db.n_clusters_ == 1
    assert db.n_noise_ == 0


def test_tiny_eps_all_noise():
    X = make_two_dense_clusters_with_noise()
    db = DBSCANScratch(eps=1e-9, min_samples=2).fit(X)
    assert db.n_clusters_ == 0
    assert np.all(db.labels_ == -1)
    assert db.n_noise_ == len(X)


def test_border_point_does_not_split_or_bridge_clusters():
    # Hai cụm dày A=[0,0.1,0.2], B=[0.9,1.0,1.1]; điểm biên 0.5 chỉ thuộc cụm đầu chạm (A)
    X = np.array([[0.0], [0.1], [0.2], [0.5], [0.9], [1.0], [1.1]])
    db = DBSCANScratch(eps=0.35, min_samples=3).fit(X)
    assert db.n_clusters_ == 2
    assert db.labels_[3] == db.labels_[0]  # 0.5 là border của cụm A
    assert db.labels_[4] != db.labels_[0]  # cụm B tách biệt


def test_predict_new_points():
    X = make_two_dense_clusters_with_noise()
    db = DBSCANScratch(eps=0.6, min_samples=5).fit(X)
    new = np.array([[0.05, -0.05], [8.05, 7.95], [100.0, 100.0]])
    pred = db.predict(new)
    assert pred[0] == db.labels_[0]       # gần cụm A
    assert pred[1] == db.labels_[40]      # gần cụm B
    assert pred[2] == -1                   # xa mọi cụm -> nhiễu


def test_state_roundtrip_predict_identical():
    X = make_two_dense_clusters_with_noise()
    db = DBSCANScratch(eps=0.6, min_samples=5).fit(X)
    restored = DBSCANScratch.from_state(db.get_state())
    new = np.array([[0.0, 0.0], [8.0, 8.0], [50.0, 50.0]])
    assert np.array_equal(restored.predict(new), db.predict(new))
    assert np.array_equal(restored.labels_, db.labels_)


def test_results_stable_across_runs():
    X = make_two_dense_clusters_with_noise()
    l1 = DBSCANScratch(eps=0.6, min_samples=5).fit_predict(X)
    l2 = DBSCANScratch(eps=0.6, min_samples=5).fit_predict(X)
    assert np.array_equal(l1, l2)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        DBSCANScratch().predict(np.array([[0.0]]))
