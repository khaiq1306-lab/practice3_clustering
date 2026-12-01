"""Test cho src/image_seg/color_spaces.py (RGB<->HSV, RGB<->LAB, convert round-trip)."""

import numpy as np
import pytest

from src.image_seg.color_spaces import (
    convert_back_to_rgb,
    convert_color_space,
    hsv_to_rgb,
    lab_to_rgb,
    rgb_to_hsv,
    rgb_to_lab,
)


def random_image(seed=0, h=12, w=10):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_rgb_hsv_roundtrip_max_error_1():
    img = random_image()
    back = hsv_to_rgb(rgb_to_hsv(img))
    assert np.abs(back - img.astype(np.float64)).max() <= 1.0


def test_rgb_lab_roundtrip_max_error_1():
    img = random_image()
    back = lab_to_rgb(rgb_to_lab(img))
    assert np.abs(back - img.astype(np.float64)).max() <= 1.0


def test_pure_colors_hsv():
    colors = {
        (255, 0, 0): (0.0, 255.0, 255.0),        # đỏ: H=0
        (0, 255, 0): (85.0, 255.0, 255.0),       # xanh lá: H=120/360*255=85
        (0, 0, 255): (170.0, 255.0, 255.0),      # xanh dương: H=240/360*255=170
        (255, 255, 255): (0.0, 0.0, 255.0),      # trắng: S=0
        (0, 0, 0): (0.0, 0.0, 0.0),              # đen: V=0
        (128, 128, 128): (0.0, 0.0, 128.0),      # xám: S=0
    }
    for rgb, hsv_expected in colors.items():
        img = np.array([[[*rgb]]], dtype=np.uint8)
        hsv = rgb_to_hsv(img)[0, 0]
        assert np.allclose(hsv, hsv_expected, atol=1e-6), f"{rgb}: {hsv}"


def test_pure_colors_lab():
    white = rgb_to_lab(np.array([[[255, 255, 255]]], dtype=np.uint8))[0, 0]
    black = rgb_to_lab(np.array([[[0, 0, 0]]], dtype=np.uint8))[0, 0]
    red = rgb_to_lab(np.array([[[255, 0, 0]]], dtype=np.uint8))[0, 0]
    assert np.allclose(white, [100.0, 0.0, 0.0], atol=0.5)
    assert np.allclose(black, [0.0, 0.0, 0.0], atol=0.5)
    # đỏ sRGB trong LAB (D65) xấp xỉ (53.24, 80.09, 67.20)
    assert np.allclose(red, [53.24, 80.09, 67.20], atol=1.0)


def test_no_nan_on_flat_images():
    for value in (0, 128, 255):
        img = np.full((4, 4, 3), value, dtype=np.uint8)
        for fn in (rgb_to_hsv, rgb_to_lab):
            out = fn(img)
            assert np.isfinite(out).all()


def test_convert_color_space_rgb_returns_float_copy():
    img = random_image()
    out = convert_color_space(img, "rgb")
    assert out.dtype == np.float64
    assert np.array_equal(out, img.astype(np.float64))


def test_convert_color_space_invalid_raises():
    with pytest.raises(ValueError):
        convert_color_space(np.zeros((2, 2, 3), dtype=np.uint8), "CMYK")
    with pytest.raises(ValueError):
        convert_back_to_rgb(np.zeros((2, 2, 3)), "CMYK")


def test_convert_back_to_rgb_uint8_range():
    img = random_image()
    for space in ("RGB", "HSV", "LAB"):
        converted = convert_color_space(img, space)
        back = convert_back_to_rgb(converted, space)
        assert back.dtype == np.uint8
        assert back.min() >= 0 and back.max() <= 255
        assert back.shape == img.shape
