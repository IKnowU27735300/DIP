"""
Unit tests for Image Preprocessing and Color Conversions.
Course: DSC4019 - Digital Image Processing
"""

import numpy as np
import pytest
from src.preprocessing import (
    convert_color_space,
    resize_image,
    normalize_dynamic_range,
    decompose_channels,
    clean_image_pipeline,
)


@pytest.fixture
def synthetic_color_image():
    """Returns a synthetic 60x80x3 RGB test image."""
    arr = np.zeros((60, 80, 3), dtype=np.uint8)
    arr[:, :, 0] = 120
    arr[:, :, 1] = 180
    arr[:, :, 2] = 220
    return arr


def test_color_space_conversions(synthetic_color_image):
    """Verifies color conversions between RGB, Grayscale, HSV, LAB, and YCrCb."""
    # To Grayscale
    gray = convert_color_space(synthetic_color_image, "GRAY")
    assert gray.ndim == 2
    assert gray.shape == (60, 80)

    # To HSV
    hsv = convert_color_space(synthetic_color_image, "HSV")
    assert hsv.shape == (60, 80, 3)

    # To LAB
    lab = convert_color_space(synthetic_color_image, "LAB")
    assert lab.shape == (60, 80, 3)

    # To YCrCb
    ycrcb = convert_color_space(synthetic_color_image, "YCRCB")
    assert ycrcb.shape == (60, 80, 3)


def test_invalid_color_space(synthetic_color_image):
    """Verifies that an unsupported color space raises a ValueError."""
    with pytest.raises(ValueError):
        convert_color_space(synthetic_color_image, "INVALID_SPACE")


def test_resize_aspect_ratio_preservation(synthetic_color_image):
    """Verifies aspect-ratio-preserving proportional resizing."""
    # Original is 80w x 60h (aspect ratio 4:3 = 1.333)
    resized = resize_image(synthetic_color_image, (40, 40), preserve_aspect_ratio=True)
    h, w = resized.shape[:2]
    # To fit inside (40, 40) while keeping 4:3 ratio: w should be 40, h should be 30
    assert w == 40
    assert h == 30


def test_resize_exact_dimensions(synthetic_color_image):
    """Verifies forced exact dimension resizing when preserve_aspect_ratio=False."""
    resized = resize_image(synthetic_color_image, (50, 50), preserve_aspect_ratio=False)
    assert resized.shape[:2] == (50, 50)


def test_normalize_dynamic_range():
    """Verifies min-max dynamic range scaling."""
    arr = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    norm = normalize_dynamic_range(arr, method="minmax", target_range=(0.0, 255.0))
    assert norm.min() == 0
    assert norm.max() == 255


def test_decompose_channels(synthetic_color_image):
    """Verifies that channel decomposition extracts each constituent channel."""
    decomp_rgb = decompose_channels(synthetic_color_image, "RGB")
    assert len(decomp_rgb) == 3
    assert "R (Red Channel)" in decomp_rgb

    decomp_hsv = decompose_channels(synthetic_color_image, "HSV")
    assert len(decomp_hsv) == 3
    assert any("Hue" in k for k in decomp_hsv)

    decomp_gray = decompose_channels(synthetic_color_image, "GRAY")
    assert len(decomp_gray) == 1


def test_clean_image_pipeline():
    """Verifies Data Cleaning pipeline crops dark borders, repairs spikes, and normalizes range."""
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    img[10:70, 10:70, :] = 120
    # Add isolated salt/pepper spikes
    img[25, 25, :] = 255
    img[40, 40, :] = 0

    cleaned, report = clean_image_pipeline(
        img,
        standardize_grayscale=True,
        trim_dark_borders=True,
        clip_outliers=True,
        denoise_method="median",
        remove_speckles=True,
        normalize_range=True,
    )
    assert cleaned.ndim == 2
    assert cleaned.shape == (60, 60)
    assert report["borders_cropped_px"] == 40
    assert report["speckles_repaired"] >= 1
    assert report["stage_count"] >= 4

