"""Tiền xử lý dữ liệu khách hàng: làm sạch, mã hóa gender, scale feature bằng scaler tự viết."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.algorithms.scalers import MinMaxScalerScratch, StandardScalerScratch
from src.customer.data_loader import FEATURE_COLS


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ dòng trùng và dòng thiếu giá trị ở FEATURE_COLS. KHÔNG bỏ outlier. Reset index."""
    return df.dropna(subset=FEATURE_COLS).drop_duplicates().reset_index(drop=True)


def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Trả bản sao DataFrame có thêm cột gender_code (Male=0, Female=1). Không sửa bản gốc."""
    out = df.copy()
    out["gender_code"] = out["gender"].map({"Male": 0, "Female": 1})
    return out


def scale_features(
    df: pd.DataFrame,
    cols: list[str] = FEATURE_COLS,
    method: str = "standard",
) -> tuple[np.ndarray, object]:
    """Scale các cột cols bằng scaler tự viết. Trả (X_scaled, scaler đã fit)."""
    if method == "standard":
        scaler = StandardScalerScratch()
    elif method == "minmax":
        scaler = MinMaxScalerScratch()
    else:
        raise ValueError(f"method phải là 'standard' hoặc 'minmax', nhận được '{method}'.")
    X_raw = df[cols].to_numpy(dtype=np.float64)
    X_scaled = scaler.fit_transform(X_raw)
    return X_scaled, scaler


def build_processed(df: pd.DataFrame, method: str = "standard", include_gender: bool = False) -> dict:
    """Dựng bộ dữ liệu đã xử lý: làm sạch + mã hóa gender + scale.

    Trả dict gồm: df (có thêm gender_code và các cột {feature}_scaled), X (đã scale),
    X_raw (chưa scale), feature_names, customer_id, scaler (đã fit), method.
    include_gender=True thì thêm gender_code vào X.
    """
    df = encode_gender(clean_data(df))
    cols = list(FEATURE_COLS) + (["gender_code"] if include_gender else [])
    X_raw = df[cols].to_numpy(dtype=np.float64)
    X, scaler = scale_features(df, cols=cols, method=method)

    out_df = df.copy()
    for j, c in enumerate(cols):
        out_df[f"{c}_scaled"] = X[:, j]

    return {
        "df": out_df,
        "X": X,
        "X_raw": X_raw,
        "feature_names": np.asarray(cols),
        "customer_id": df["customer_id"].to_numpy(),
        "scaler": scaler,
        "method": method,
    }
