"""Test cho src/common/data_io.py và src/common/model_io.py."""

import numpy as np
import pandas as pd
import pytest

from src.common.data_io import save_processed, load_processed, load_processed_csv
from src.common.model_io import save_model, load_model, load_state, list_models


class DummyModel:
    """Lớp giả mô phỏng một model có get_state/from_state."""

    def __init__(self, centroids=None, inertia=None, name=None, note=None):
        self.centroids = centroids
        self.inertia = inertia
        self.name = name
        self.note = note

    def get_state(self):
        return {
            "centroids": self.centroids,
            "inertia": self.inertia,
            "name": self.name,
            "note": self.note,  # giá trị None, phải bị bỏ qua khi lưu
        }

    @classmethod
    def from_state(cls, state):
        return cls(
            centroids=state.get("centroids"),
            inertia=state.get("inertia"),
            name=state.get("name"),
            note=state.get("note"),
        )


class OtherModel(DummyModel):
    """Lớp khác tên để kiểm tra nạp sai lớp."""


# ----------------------------- data_io -----------------------------


def test_save_and_load_processed_roundtrip(tmp_path):
    arrays = {
        "X": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "feature_names": np.array(["age", "income"]),
    }
    paths = save_processed("sample", arrays, out_dir=str(tmp_path))
    assert paths["npz"].endswith("sample.npz")
    assert paths["csv"].endswith("sample.csv")

    loaded = load_processed("sample", out_dir=str(tmp_path))
    assert np.allclose(loaded["X"], arrays["X"])
    assert list(loaded["feature_names"]) == ["age", "income"]


def test_save_processed_csv_from_df(tmp_path):
    arrays = {"X": np.zeros((3, 2))}
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    save_processed("with_df", arrays, df=df, out_dir=str(tmp_path))

    loaded_df = load_processed_csv("with_df", out_dir=str(tmp_path))
    assert list(loaded_df.columns) == ["a", "b"]
    assert len(loaded_df) == 3
    assert loaded_df["a"].tolist() == [1, 2, 3]


def test_save_processed_csv_from_X_when_df_none(tmp_path):
    arrays = {"X": np.arange(6).reshape(3, 2).astype(float)}
    save_processed("from_x", arrays, out_dir=str(tmp_path))

    loaded_df = load_processed_csv("from_x", out_dir=str(tmp_path))
    assert list(loaded_df.columns) == ["col_0", "col_1"]
    assert loaded_df.shape == (3, 2)


def test_save_processed_raises_without_X_and_df(tmp_path):
    with pytest.raises(ValueError):
        save_processed("no_x", {"y": np.array([1, 2])}, out_dir=str(tmp_path))


def test_load_processed_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_processed("khong_ton_tai", out_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        load_processed_csv("khong_ton_tai", out_dir=str(tmp_path))


# ----------------------------- model_io -----------------------------


def test_save_and_load_model_roundtrip(tmp_path):
    model = DummyModel(
        centroids=np.array([[1.0, 2.0], [3.0, 4.0]]),
        inertia=12.5,
        name="dummy",
        note=None,
    )
    path = save_model(model, str(tmp_path / "model.npz"))

    loaded = load_model(DummyModel, path)
    assert np.allclose(loaded.centroids, model.centroids)
    assert loaded.inertia == pytest.approx(model.inertia)
    assert loaded.name == "dummy"
    # Khóa None bị bỏ qua khi lưu nên từ state.get() quay về None
    assert loaded.note is None


def test_save_model_appends_npz_extension(tmp_path):
    model = DummyModel(centroids=np.zeros((1, 2)), inertia=0.0, name="m")
    path = save_model(model, str(tmp_path / "no_ext"))
    assert path.endswith(".npz")
    assert load_state(path)["__class__"] == "DummyModel"


def test_load_model_wrong_class_raises(tmp_path):
    model = DummyModel(centroids=np.zeros((1, 2)), inertia=0.0, name="m")
    path = save_model(model, str(tmp_path / "model.npz"))
    with pytest.raises(ValueError):
        load_model(OtherModel, path)


def test_list_models_finds_npz_recursively(tmp_path):
    save_model(DummyModel(centroids=np.zeros((1, 1)), inertia=0.0, name="a"),
               str(tmp_path / "customer" / "a.npz"))
    save_model(DummyModel(centroids=np.zeros((1, 1)), inertia=0.0, name="b"),
               str(tmp_path / "image_seg" / "b.npz"))
    (tmp_path / "ignore.txt").write_text("x")

    found = list_models(str(tmp_path))
    assert len(found) == 2
    assert all(p.endswith(".npz") for p in found)
    assert found == sorted(found)
