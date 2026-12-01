"""Chuyển đổi color space RGB <-> HSV <-> LAB tự cài bằng NumPy (vectorized cả ảnh).

Quy ước khi đưa vào K-means: RGB 0-255; HSV cả 3 kênh đều 0-255 (H = góc/360*255);
LAB: L 0-100, a/b khoảng ±128.
"""

from __future__ import annotations

import numpy as np

# Điểm trắng tham chiếu D65
_XN, _YN, _ZN = 0.95047, 1.0, 1.08883

# Ma trận sRGB (linear) -> XYZ (D65) và nghịch đảo
_M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_M_XYZ2RGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])

_EPS = 6.0 / 29.0


def _as_float_rgb(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Ảnh phải có shape (H, W, 3), nhận được {img.shape}.")
    return img


def rgb_to_hsv(img_rgb: np.ndarray) -> np.ndarray:
    """RGB (uint8 hoặc float 0-255) -> HSV float64, cả 3 kênh đều thang 0-255."""
    img = _as_float_rgb(img_rgb) / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    cmax = img.max(axis=2)
    cmin = img.min(axis=2)
    delta = cmax - cmin

    v = cmax
    s = np.where(cmax > 0, delta / np.where(cmax > 0, cmax, 1.0), 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(
            delta == 0, 0.0,
            np.where(cmax == r, 60.0 * (((g - b) / np.where(delta > 0, delta, 1.0)) % 6.0),
            np.where(cmax == g, 60.0 * ((b - r) / np.where(delta > 0, delta, 1.0) + 2.0),
                              60.0 * ((r - g) / np.where(delta > 0, delta, 1.0) + 4.0)))
        )
    h = np.where(delta == 0, 0.0, h)

    hsv = np.stack([h / 360.0 * 255.0, s * 255.0, v * 255.0], axis=-1)
    return hsv


def hsv_to_rgb(img_hsv: np.ndarray) -> np.ndarray:
    """HSV (float, cả 3 kênh 0-255) -> RGB float64 0-255."""
    img = _as_float_rgb(img_hsv)
    h = (img[..., 0] / 255.0 * 360.0) % 360.0
    s = np.clip(img[..., 1] / 255.0, 0.0, 1.0)
    v = np.clip(img[..., 2] / 255.0, 0.0, 1.0)

    c = v * s
    x = c * (1.0 - np.abs((h / 60.0) % 2.0 - 1.0))
    m = v - c

    zeros = np.zeros_like(h)
    r = np.select([h < 60, h < 120, h < 180, h < 240, h < 300], [c, x, zeros, zeros, x], default=c)
    g = np.select([h < 60, h < 120, h < 180, h < 240, h < 300], [x, c, c, x, zeros], default=zeros)
    b = np.select([h < 60, h < 120, h < 180, h < 240, h < 300], [zeros, zeros, x, c, c], default=x)

    rgb = np.stack([(r + m) * 255.0, (g + m) * 255.0, (b + m) * 255.0], axis=-1)
    return rgb


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)


def _f_lab(t: np.ndarray) -> np.ndarray:
    return np.where(t > _EPS ** 3, np.cbrt(t), t / (3.0 * _EPS ** 2) + 4.0 / 29.0)


def _f_lab_inv(t: np.ndarray) -> np.ndarray:
    return np.where(t > _EPS, t ** 3, 3.0 * _EPS ** 2 * (t - 4.0 / 29.0))


def rgb_to_lab(img_rgb: np.ndarray) -> np.ndarray:
    """RGB (uint8 hoặc float 0-255) -> LAB float64: L 0-100, a/b khoảng ±128."""
    img = _as_float_rgb(img_rgb) / 255.0
    linear = _srgb_to_linear(img)
    xyz = linear @ _M_RGB2XYZ.T
    fx = _f_lab(xyz[..., 0] / _XN)
    fy = _f_lab(xyz[..., 1] / _YN)
    fz = _f_lab(xyz[..., 2] / _ZN)
    lab = np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)
    return lab


def lab_to_rgb(img_lab: np.ndarray) -> np.ndarray:
    """LAB float64 (L 0-100, a/b ±128) -> RGB float64 0-255."""
    img = _as_float_rgb(img_lab)
    l, a, b = img[..., 0], img[..., 1], img[..., 2]
    fy = (l + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    xyz = np.stack([_f_lab_inv(fx) * _XN, _f_lab_inv(fy) * _YN, _f_lab_inv(fz) * _ZN], axis=-1)
    linear = xyz @ _M_XYZ2RGB.T
    rgb = _linear_to_srgb(np.clip(linear, 0.0, None)) * 255.0
    return rgb


def convert_color_space(img_rgb: np.ndarray, space: str = "RGB") -> np.ndarray:
    """Chuyển ảnh RGB sang color space khác, trả float64.

    space nhận "RGB", "HSV", "LAB" (không phân biệt hoa thường); giá trị lạ thì ValueError.
    """
    s = str(space).upper()
    if s == "RGB":
        return _as_float_rgb(img_rgb).copy()
    if s == "HSV":
        return rgb_to_hsv(img_rgb)
    if s == "LAB":
        return rgb_to_lab(img_rgb)
    raise ValueError(f"space phải là 'RGB', 'HSV' hoặc 'LAB', nhận được '{space}'.")


def convert_back_to_rgb(img: np.ndarray, space: str) -> np.ndarray:
    """Chuyển ảnh ở color space 'space' ngược về RGB uint8 trong [0, 255]."""
    s = str(space).upper()
    if s == "RGB":
        rgb = _as_float_rgb(img)
    elif s == "HSV":
        rgb = hsv_to_rgb(img)
    elif s == "LAB":
        rgb = lab_to_rgb(img)
    else:
        raise ValueError(f"space phải là 'RGB', 'HSV' hoặc 'LAB', nhận được '{space}'.")
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
