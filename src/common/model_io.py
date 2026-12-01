"""Lưu/nạp model đã train vào save_models/ dưới dạng .npz (không dùng pickle)."""

from __future__ import annotations

import os
from typing import Any, TypeVar

import numpy as np

from src.common.logger import get_logger

log = get_logger()

SAVE_MODELS_DIR = "save_models"

T = TypeVar("T")


def save_model(model: Any, path: str) -> str:
    """Lưu model qua model.get_state() thành file .npz bằng np.savez_compressed.

    Thêm khóa "__class__" bằng tên lớp để kiểm tra khi nạp. Tự tạo thư mục cha
    và tự thêm đuôi .npz nếu thiếu. Trả về đường dẫn đã lưu.
    """
    state = dict(model.get_state())
    state["__class__"] = type(model).__name__

    if not path.endswith(".npz"):
        path = path + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    np.savez_compressed(path, **{k: np.asarray(v) for k, v in state.items() if v is not None})
    log.info(f"Lưu model đã train {type(model).__name__} (khóa: {sorted(state)}) -> {path}")
    return path


def load_state(path: str) -> dict[str, Any]:
    """Đọc file .npz (allow_pickle=False) thành dict.

    Mảng 0 chiều được chuyển về kiểu Python (int/float/str/bool) bằng .item();
    mảng nhiều chiều giữ nguyên np.ndarray.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file model: {path}")
    state: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            value = data[key]
            if isinstance(value, np.ndarray) and value.ndim == 0:
                state[key] = value.item()
            else:
                state[key] = value
    return state


def load_model(cls: type[T], path: str) -> T:
    """Nạp model bằng cls.from_state(load_state(path)).

    Ném ValueError nếu "__class__" trong file không khớp cls.__name__.
    """
    state = load_state(path)
    saved_class = state.get("__class__")
    if saved_class != cls.__name__:
        raise ValueError(
            f"File {path} lưu lớp '{saved_class}', không thể nạp bằng {cls.__name__}."
        )
    return cls.from_state(state)


def list_models(directory: str = SAVE_MODELS_DIR) -> list[str]:
    """Liệt kê các file .npz trong directory (đệ quy), trả danh sách đã sắp xếp."""
    found: list[str] = []
    for root, _dirs, files in os.walk(directory):
        for fname in files:
            if fname.endswith(".npz"):
                found.append(os.path.join(root, fname))
    return sorted(found)
