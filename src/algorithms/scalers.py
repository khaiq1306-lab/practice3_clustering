"""StandardScaler và MinMaxScaler tự cài hoàn toàn bằng NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np


class _BaseScaler:
    """Giao diện chung: fit / transform / fit_transform / inverse_transform / get_state / from_state."""

    _fitted: bool = False

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X phải là mảng 2D (N x D), nhận được ndim={X.ndim}.")
        return X

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Scaler chưa được fit. Gọi fit(X) hoặc fit_transform(X) trước.")

    def fit(self, X: np.ndarray) -> "_BaseScaler":
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def get_state(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "_BaseScaler":
        raise NotImplementedError


class StandardScalerScratch(_BaseScaler):
    """Chuẩn hóa z-score: z = (x - mean) / std, với std ddof=0; std=0 thì dùng 1."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self._fitted = False

    def fit(self, X: np.ndarray) -> "StandardScalerScratch":
        X = self._check_X(X)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0, ddof=0)
        self.std_ = np.where(std == 0.0, 1.0, std)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = self._check_X(X)
        return (X - self.mean_) / self.std_

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        self._check_fitted()
        Z = self._check_X(Z)
        return Z * self.std_ + self.mean_

    def get_state(self) -> dict[str, Any]:
        return {"mean_": self.mean_, "std_": self.std_}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "StandardScalerScratch":
        obj = cls()
        obj.mean_ = state.get("mean_")
        obj.std_ = state.get("std_")
        obj._fitted = obj.mean_ is not None and obj.std_ is not None
        return obj


class MinMaxScalerScratch(_BaseScaler):
    """Đưa mỗi feature về feature_range (mặc định (0, 1)); range=0 thì dùng 1."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = (float(feature_range[0]), float(feature_range[1]))
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None
        self.range_: np.ndarray | None = None
        self._fitted = False

    def fit(self, X: np.ndarray) -> "MinMaxScalerScratch":
        X = self._check_X(X)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        rng = self.max_ - self.min_
        self.range_ = np.where(rng == 0.0, 1.0, rng)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = self._check_X(X)
        lo, hi = self.feature_range
        return (X - self.min_) / self.range_ * (hi - lo) + lo

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        self._check_fitted()
        Z = self._check_X(Z)
        lo, hi = self.feature_range
        span = hi - lo
        if span == 0:
            raise ValueError("feature_range không hợp lệ: max_t - min_t = 0.")
        return (Z - lo) / span * self.range_ + self.min_

    def get_state(self) -> dict[str, Any]:
        lo, hi = self.feature_range
        return {
            "range_min": lo,
            "range_max": hi,
            "min_": self.min_,
            "max_": self.max_,
            "range_": self.range_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "MinMaxScalerScratch":
        obj = cls(feature_range=(state.get("range_min", 0.0), state.get("range_max", 1.0)))
        obj.min_ = state.get("min_")
        obj.max_ = state.get("max_")
        obj.range_ = state.get("range_")
        obj._fitted = obj.min_ is not None and obj.max_ is not None and obj.range_ is not None
        return obj
