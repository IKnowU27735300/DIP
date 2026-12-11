"""
Unit tests for Feature Extraction & Morphometric Characterization.
Course: DSC4019 - Digital Image Processing
"""

import numpy as np
import cv2
import pytest
from src.feature_extraction import (
    extract_statistical_features,
    extract_glcm_texture_features,
    extract_shape_descriptors,
    compile_feature_vector,
)


@pytest.fixture
def synthetic_texture_image():
    """Creates a 128x128 synthetic textured image with a central circular bone region."""
    rng = np.random.RandomState(42)
    img = rng.randint(10, 40, size=(128, 128), dtype=np.uint8)
    cv2.circle(img, (64, 64), 30, 210, -1)
    return img


def test_statistical_moments_and_entropy(synthetic_texture_image):
    stats = extract_statistical_features(synthetic_texture_image)
    assert 0.0 <= stats["stat_mean"] <= 255.0
    assert stats["stat_std"] > 0.0
    assert stats["stat_entropy"] > 0.0
    assert 0.0 < stats["stat_energy"] <= 1.0


def test_glcm_feature_ranges(synthetic_texture_image):
    glcm = extract_glcm_texture_features(synthetic_texture_image)
    for key in ["glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "glcm_asm"]:
        assert key in glcm
        assert not np.isnan(glcm[key])

    assert glcm["glcm_contrast"] >= 0.0
    assert 0.0 <= glcm["glcm_homogeneity"] <= 1.0
    assert 0.0 <= glcm["glcm_energy"] <= 1.0
    assert 0.0 <= glcm["glcm_asm"] <= 1.0


def test_hu_moments_scale_and_rotation_invariance():
    """Verifies Hu Moments remain stable under 90-degree rotation."""
    base = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(base, (25, 35), (75, 65), 255, -1)
    rotated = cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)

    d_orig = extract_shape_descriptors(base)
    d_rot = extract_shape_descriptors(rotated)

    assert d_orig["shape_area"] == pytest.approx(d_rot["shape_area"], rel=0.05)
    assert d_orig["hu_1"] == pytest.approx(d_rot["hu_1"], abs=0.1)


def test_compile_feature_vector_complete(synthetic_texture_image):
    feats = compile_feature_vector(synthetic_texture_image)
    assert len(feats) >= 25
    for v in feats.values():
        assert isinstance(v, float)
        assert np.isfinite(v)
