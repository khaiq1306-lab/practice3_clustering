"""Đọc file CSV Mall Customers và chuẩn hóa tên cột."""

from __future__ import annotations

import os

import pandas as pd

FEATURE_COLS = ["age", "annual_income", "spending_score"]

_REQUIRED = ["customer_id", "gender", "age", "annual_income", "spending_score"]

# Tên cột gốc (đã lowercase) -> tên chuẩn
_COLUMN_MAP = {
    "customerid": "customer_id",
    "customer_id": "customer_id",
    "genre": "gender",
    "gender": "gender",
    "age": "age",
    "annual income (k$)": "annual_income",
    "annual_income": "annual_income",
    "spending score (1-100)": "spending_score",
    "spending_score": "spending_score",
}


def load_customers(path: str) -> pd.DataFrame:
    """Đọc CSV Mall Customers, đổi tên cột về customer_id, gender, age,
    annual_income, spending_score.

    Ném FileNotFoundError nếu thiếu file, ValueError nếu thiếu cột bắt buộc.
    Không xử lý missing/outlier ở đây.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu: {path}. "
            f"Hãy đặt Mall_Customers.csv vào data/raw/ (tải từ Kaggle)."
        )
    df = pd.read_csv(path)
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_MAP:
            rename[col] = _COLUMN_MAP[key]
    df = df.rename(columns=rename)

    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"File {path} thiếu các cột bắt buộc {missing}. "
            f"Các cột hiện có: {list(df.columns)}"
        )
    return df
