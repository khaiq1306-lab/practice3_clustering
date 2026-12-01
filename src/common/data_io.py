"""Lưu/đọc dữ liệu đã xử lý vào data/processing/ ở 2 dạng .csv và .npz."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.common.logger import get_logger

log = get_logger()

PROCESSING_DIR = "data/processing"


def save_processed(
    name: str,
    arrays: dict[str, np.ndarray],
    df: pd.DataFrame | None = None,
    out_dir: str = PROCESSING_DIR,
) -> dict[str, str]:
    """Lưu bộ dữ liệu đã xử lý thành {name}.npz và {name}.csv trong out_dir.

    Parameters
    ----------
    name : tên cơ sở của file (không kèm đuôi).
    arrays : dict khóa str -> np.ndarray; chuỗi lưu dạng mảng unicode.
    df : DataFrame để ghi CSV. Nếu None thì lấy mảng 2D khóa "X" làm CSV
        với các cột col_0, col_1, ...; ném ValueError nếu không có "X".
    out_dir : thư mục đích, tự tạo nếu chưa có.

    Returns
    -------
    dict với khóa "npz" và "csv" trỏ tới đường dẫn đã lưu.
    """
    os.makedirs(out_dir, exist_ok=True)

    if df is None:
        if "X" not in arrays:
            raise ValueError(
                "df=None nhưng arrays không có khóa 'X' để ghi CSV."
            )
        x = np.asarray(arrays["X"])
        if x.ndim != 2:
            raise ValueError("Khóa 'X' phải là mảng 2D để ghi CSV.")
        df = pd.DataFrame(x, columns=[f"col_{i}" for i in range(x.shape[1])])

    npz_path = os.path.join(out_dir, f"{name}.npz")
    csv_path = os.path.join(out_dir, f"{name}.csv")

    np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in arrays.items()})
    df.to_csv(csv_path, index=False, encoding="utf-8")
    log.info(f"Lưu dữ liệu đã xử lý '{name}': shape={df.shape}, cột={list(df.columns)} -> {npz_path}, {csv_path}")

    return {"npz": npz_path, "csv": csv_path}


def load_processed(name: str, out_dir: str = PROCESSING_DIR) -> dict[str, np.ndarray]:
    """Đọc {name}.npz với allow_pickle=False, trả dict đầy đủ khóa."""
    path = os.path.join(out_dir, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu đã xử lý: {path}. "
            f"Hãy chạy pipeline xử lý trước (ví dụ scripts/run_customer.py)."
        )
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_processed_csv(name: str, out_dir: str = PROCESSING_DIR) -> pd.DataFrame:
    """Đọc {name}.csv thành DataFrame."""
    path = os.path.join(out_dir, f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file CSV đã xử lý: {path}. "
            f"Hãy chạy pipeline xử lý trước (ví dụ scripts/run_customer.py)."
        )
    return pd.read_csv(path, encoding="utf-8")
