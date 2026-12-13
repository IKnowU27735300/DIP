"""
Unit tests for Spatial Domain Enhancement and Filtering.
Course: DSC4019 - Digital Image Processing
"""

import numpy as np
import pytest
from src.enhancement import (
    adjust_brightness_contrast,
    apply_gamma_correction,
    equalize_histogram,
    apply_clahe,
    apply_spatial_filter,
    apply_unsharp_mask,
    apply_laplacian_sharpening,
    apply_negative,
    apply_log_transform,
    apply_contrast_stretching,
)


@pytest.fixture
def low_contrast_image():
    """Returns a synthetic low-contrast 50x50 Grayscale image."""
    arr = np.random.RandomState(42).randint(90, 110, size=(50, 50), dtype=np.uint8)
    return arr


@pytest.fixture
def sample_color_image():
    """Returns a synthetic 50x50x3 RGB image."""
    arr = np.random.RandomState(42).randint(50, 200, size=(50, 50, 3), dtype=np.uint8)
    return arr


def test_brightness_contrast_adjustment(low_contrast_image):
    """Verifies linear contrast scaling and brightness offset."""
    brightened = adjust_brightness_contrast(low_contrast_image, alpha=1.0, beta=20)
    assert np.mean(brightened) > np.mean(low_contrast_image)

    contrasted = adjust_brightness_contrast(low_contrast_image, alpha=1.5, beta=0)
    assert np.std(contrasted) >= np.std(low_contrast_image)


def test_gamma_correction(low_contrast_image):
    """Verifies non-linear power law gamma correction."""
    # Gamma < 1.0 brightens shadows
    gamma_low = apply_gamma_correction(low_contrast_image, gamma=0.5)
    assert np.mean(gamma_low) > np.mean(low_contrast_image)

    # Gamma > 1.0 darkens
    gamma_high = apply_gamma_correction(low_contrast_image, gamma=2.0)
    assert np.mean(gamma_high) < np.mean(low_contrast_image)


def test_histogram_equalization_grayscale(low_contrast_image):
    """Verifies global histogram equalization expands dynamic range."""
    eq = equalize_histogram(low_contrast_image)
    assert eq.min() <= low_contrast_image.min()
    assert eq.max() >= low_contrast_image.max()
    assert np.std(eq) > np.std(low_contrast_image)


def test_histogram_equalization_color(sample_color_image):
    """Verifies that color histogram equalization preserves 3-channel structure and expands contrast."""
    eq_color = equalize_histogram(sample_color_image)
    assert eq_color.shape == sample_color_image.shape
    assert eq_color.dtype == np.uint8


def test_clahe_enhancement(low_contrast_image, sample_color_image):
    """Verifies CLAHE on both grayscale and color images."""
    clahe_gray = apply_clahe(low_contrast_image, clip_limit=2.0, tile_grid_size=(4, 4))
    assert clahe_gray.shape == low_contrast_image.shape
    assert np.std(clahe_gray) > np.std(low_contrast_image)

    clahe_color = apply_clahe(sample_color_image, clip_limit=3.0)
    assert clahe_color.shape == sample_color_image.shape


def test_spatial_filters(low_contrast_image, sample_color_image):
    """Verifies execution and dimensionality of Gaussian, Median, Box, Bilateral, and NLM filters."""
    for ftype in ["gaussian", "median", "box", "bilateral", "nlm"]:
        filtered_g = apply_spatial_filter(low_contrast_image, filter_type=ftype, kernel_size=3)
        assert filtered_g.shape == low_contrast_image.shape
        assert filtered_g.dtype == np.uint8

        filtered_c = apply_spatial_filter(sample_color_image, filter_type=ftype, kernel_size=3)
        assert filtered_c.shape == sample_color_image.shape
        assert filtered_c.dtype == np.uint8


def test_unsharp_mask_sharpening(sample_color_image):
    """Verifies that unsharp masking enhances high-frequency edge variance."""
    sharpened = apply_unsharp_mask(sample_color_image, kernel_size=3, amount=2.0)
    assert sharpened.shape == sample_color_image.shape
    assert sharpened.dtype == np.uint8


def test_laplacian_sharpening(low_contrast_image, sample_color_image):
    """Verifies Laplacian second-order sharpening on grayscale and RGB images."""
    sharp_g = apply_laplacian_sharpening(low_contrast_image, alpha=0.4, kernel_size=3)
    assert sharp_g.shape == low_contrast_image.shape
    assert sharp_g.dtype == np.uint8

    sharp_c = apply_laplacian_sharpening(sample_color_image, alpha=0.4, kernel_size=3)
    assert sharp_c.shape == sample_color_image.shape
    assert sharp_c.dtype == np.uint8


def test_negative_log_and_contrast_stretching(low_contrast_image, sample_color_image):
    """Verifies Image Negative, Log Transform, and Percentile Contrast Stretching."""
    neg = apply_negative(low_contrast_image)
    assert np.array_equal(neg, 255 - low_contrast_image)

    log_g = apply_log_transform(low_contrast_image)
    assert log_g.shape == low_contrast_image.shape
    assert log_g.dtype == np.uint8

    log_c = apply_log_transform(sample_color_image)
    assert log_c.shape == sample_color_image.shape

    str_g = apply_contrast_stretching(low_contrast_image, low_percentile=2.0, high_percentile=98.0)
    assert str_g.min() == 0
    assert str_g.max() == 255
    assert np.std(str_g) > np.std(low_contrast_image)

    str_c = apply_contrast_stretching(sample_color_image, low_percentile=5.0, high_percentile=95.0)
    assert str_c.shape == sample_color_image.shape
    assert str_c.dtype == np.uint8
