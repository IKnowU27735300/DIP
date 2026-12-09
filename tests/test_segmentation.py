"""
Unit tests for Image Segmentation, Edge Detection, and Mathematical Morphology.
Course: DSC4019 - Digital Image Processing
"""

import numpy as np
import cv2
import pytest
from src.segmentation import (
    apply_thresholding,
    detect_edges,
    create_structuring_element,
    apply_morphology,
    apply_watershed_segmentation,
)


@pytest.fixture
def bimodal_xray_fixture():
    """Creates a synthetic 120x120 bimodal bone-like image with two bright regions on dark background."""
    img = np.full((120, 120), 25, dtype=np.uint8)
    cv2.circle(img, (40, 60), 22, 210, -1)
    cv2.circle(img, (74, 60), 22, 225, -1)
    return img


@pytest.fixture
def binary_mask_with_speck():
    """Creates a binary mask with a main square foreground and an isolated 2x2 noise speck."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    mask[5, 5] = 255  # Isolated single-pixel foreground speck
    mask[30, 30] = 0  # Tiny interior 1-pixel hole
    return mask


def test_thresholding_methods(bimodal_xray_fixture):
    """Verifies manual, Otsu, and adaptive thresholding produce clean binary masks."""
    for method in ["manual", "otsu", "adaptive_gaussian", "adaptive_mean"]:
        binary, info = apply_thresholding(bimodal_xray_fixture, method=method, threshold=120)
        assert binary.shape == bimodal_xray_fixture.shape
        assert binary.dtype == np.uint8
        assert set(np.unique(binary)).issubset({0, 255})
        assert 0.0 <= info["foreground_pct"] <= 100.0

    _, otsu_info = apply_thresholding(bimodal_xray_fixture, method="otsu")
    # Optimal threshold should cleanly lie between 25 and 210
    assert 40.0 <= float(otsu_info["threshold_value"]) <= 190.0


def test_invalid_thresholding_method(bimodal_xray_fixture):
    with pytest.raises(ValueError):
        apply_thresholding(bimodal_xray_fixture, method="invalid_algo")


def test_edge_detectors(bimodal_xray_fixture):
    """Verifies Canny, Sobel, Scharr, and LoG edge maps."""
    for method in ["canny", "sobel", "scharr", "log"]:
        edges, info = detect_edges(bimodal_xray_fixture, method=method)
        assert edges.shape == bimodal_xray_fixture.shape
        assert edges.dtype == np.uint8
        assert info["edge_density_pct"] > 0.0


def test_structuring_elements_and_morphology(binary_mask_with_speck):
    """Verifies erosion, dilation, opening removes specks, and closing seals small holes."""
    for shape in ["ellipse", "rect", "cross"]:
        se = create_structuring_element(shape=shape, kernel_size=3)
        assert se.shape == (3, 3)

    # Opening removes isolated 1-pixel speck at (5, 5)
    opened, _ = apply_morphology(binary_mask_with_speck, op="opening", shape="rect", kernel_size=3)
    assert opened[5, 5] == 0

    # Closing fills interior 1-pixel hole at (30, 30)
    closed, _ = apply_morphology(binary_mask_with_speck, op="closing", shape="rect", kernel_size=3)
    assert closed[30, 30] == 255

    # Gradient, tophat, blackhat
    for op in ["erosion", "dilation", "gradient", "tophat", "blackhat"]:
        out, info = apply_morphology(binary_mask_with_speck, op=op, kernel_size=3)
        assert out.shape == binary_mask_with_speck.shape
        assert out.dtype == np.uint8
        assert info["operation"] == op


def test_watershed_separates_touching_components(bimodal_xray_fixture):
    """Verifies marker-controlled Watershed detects the two touching circular regions."""
    overlay, labels, info = apply_watershed_segmentation(bimodal_xray_fixture, min_dist_ratio=0.75, opening_ksize=3)
    assert overlay.shape == (120, 120, 3)
    assert overlay.dtype == np.uint8
    assert labels.shape == (120, 120)
    assert info["detected_regions"] >= 2
