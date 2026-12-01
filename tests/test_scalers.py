"""Test cho src/algorithms/scalers.py (StandardScalerScratch, MinMaxScalerScratch)."""

import numpy as np
import pytest

from src.algorithms.scalers import StandardScalerScratch, MinMaxScalerScratch


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    return rng.normal(loc=[10.0, 100.0, 50.0], scale=[2.0, 20.0, 5.0], size=(200, 3))


# ------------------------- StandardScalerScratch -------------------------


def test_standard_fit_transform_mean_std(X):
    Z = StandardScalerScratch().fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(Z.std(axis=0, ddof=0), 1.0, atol=1e-12)


def test_standard_matches_manual_computation():
    X = np.array([[2.0], [4.0], [6.0], [8.0], [10.0]])
    scaler = StandardScalerScratch().fit(X)
    mean_manual = np.mean(X, axis=0)
    std_manual = np.std(X, axis=0, ddof=0)
    assert np.allclose(scaler.mean_, mean_manual)
    assert np.allclose(scaler.std_, std_manual)
    assert np.allclose(scaler.transform(X), (X - mean_manual) / std_manual)


def test_standard_inverse_transform_recovers_original(X):
    scaler = StandardScalerScratch()
    Z = scaler.fit_transform(X)
    assert np.allclose(scaler.inverse_transform(Z), X)


def test_standard_constant_column_no_nan():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    Z = StandardScalerScratch().fit_transform(X)
    assert np.isfinite(Z).all()
    assert np.allclose(Z[:, 1], 0.0)  # cột hằng -> (x - mean)/1 = 0


# ------------------------- MinMaxScalerScratch -------------------------


def test_minmax_default_range(X):
    Z = MinMaxScalerScratch().fit_transform(X)
    assert np.allclose(Z.min(axis=0), 0.0)
    assert np.allclose(Z.max(axis=0), 1.0)


def test_minmax_custom_feature_range(X):
    Z = MinMaxScalerScratch(feature_range=(-1.0, 1.0)).fit_transform(X)
    assert np.allclose(Z.min(axis=0), -1.0)
    assert np.allclose(Z.max(axis=0), 1.0)


def test_minmax_inverse_transform_recovers_original(X):
    scaler = MinMaxScalerScratch(feature_range=(-1.0, 1.0))
    Z = scaler.fit_transform(X)
    assert np.allclose(scaler.inverse_transform(Z), X)


def test_minmax_constant_column_no_nan():
    X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0]])
    Z = MinMaxScalerScratch().fit_transform(X)
    assert np.isfinite(Z).all()
    assert np.allclose(Z[:, 1], 0.0)


# ------------------------- Chung -------------------------


@pytest.mark.parametrize("cls,kwargs", [
    (StandardScalerScratch, {}),
    (MinMaxScalerScratch, {}),
    (MinMaxScalerScratch, {"feature_range": (-1.0, 1.0)}),
])
def test_state_roundtrip_same_transform(X, cls, kwargs):
    scaler = cls(**kwargs).fit(X)
    restored = cls.from_state(scaler.get_state())
    assert np.allclose(restored.transform(X), scaler.transform(X))


@pytest.mark.parametrize("cls", [StandardScalerScratch, MinMaxScalerScratch])
def test_transform_before_fit_raises(cls):
    with pytest.raises(RuntimeError):
        cls().transform(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("cls", [StandardScalerScratch, MinMaxScalerScratch])
def test_1d_input_raises_value_error(cls):
    with pytest.raises(ValueError):
        cls().fit(np.array([1.0, 2.0, 3.0]))
