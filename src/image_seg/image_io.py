"""Đọc/resize ảnh bằng Pillow, flatten pixel thành mảng 2D, khôi phục và xuất DataFrame."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image

CHANNEL_NAMES = {"RGB": ["R", "G", "B"], "HSV": ["H", "S", "V"], "LAB": ["L", "a", "b"]}


def load_image(path: str, max_size: int = 200) -> np.ndarray:
    """Đọc ảnh bằng PIL, convert RGB, resize giữ tỉ lệ sao cho cạnh dài nhất = max_size
    (Image.LANCZOS). Trả uint8 (H, W, 3). Chỉ dùng PIL để đọc và resize."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file ảnh: {path}. Hãy đặt ảnh vào data/images/ (ví dụ sample.jpg)."
        )
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = max_size / max(w, h)
        if scale < 1.0:
            new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
            im = im.resize(new_size, Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def flatten_pixels(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """(H, W, 3) -> (pixels N x 3 float64, shape gốc (H, W, 3))."""
    img = np.asarray(img)
    shape = img.shape
    pixels = img.reshape(-1, img.shape[2]).astype(np.float64)
    return pixels, tuple(shape)


def unflatten_pixels(pixels: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """(N, 3) -> (H, W, 3)."""
    pixels = np.asarray(pixels, dtype=np.float64)
    return pixels.reshape(shape)


def pixels_to_dataframe(pixels: np.ndarray, shape: tuple[int, int, int], space: str = "RGB") -> pd.DataFrame:
    """Mảng pixel (N, 3) thành DataFrame: cột row, col + 3 kênh theo CHANNEL_NAMES[space]."""
    s = str(space).upper()
    if s not in CHANNEL_NAMES:
        raise ValueError(f"space phải là một trong {list(CHANNEL_NAMES)}, nhận được '{space}'.")
    pixels = np.asarray(pixels, dtype=np.float64)
    h, w = shape[0], shape[1]
    rows = np.repeat(np.arange(h), w)
    cols = np.tile(np.arange(w), h)
    data = {"row": rows, "col": cols}
    for j, name in enumerate(CHANNEL_NAMES[s]):
        data[name] = pixels[:, j]
    return pd.DataFrame(data)
