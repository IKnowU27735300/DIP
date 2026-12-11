"""
Unit tests for Intelligent Analytics & Zero-Leakage Classification.
Course: DSC4019 - Digital Image Processing
"""

import numpy as np
import cv2
import pytest
from src.intelligent_analytics import (
    standardize_for_analytics,
    generate_degradation_benchmark,
    train_quality_classifier,
    compute_quality_index,
    predict_with_model_bundle,
)


@pytest.fixture
def parent_radiograph_pool():
    """Generates 8 distinct synthetic radiographs for leak-free split testing."""
    rng = np.random.RandomState(42)
    imgs = []
    for i in range(8):
        img = rng.randint(15, 45, size=(160, 160), dtype=np.uint8)
        cv2.rectangle(img, (55 + i * 2, 20), (105 + i * 2, 140), 195 + i * 3, -1)
        imgs.append(img)
    return imgs


def test_standardize_for_analytics_shape():
    rect = np.ones((300, 150, 3), dtype=np.uint8) * 100
    std = standardize_for_analytics(rect, size=(224, 224))
    assert std.shape == (224, 224)
    assert std.dtype == np.uint8


def test_no_leakage_split_sizes(parent_radiograph_pool):
    """8 parents -> 70/30 split -> 5 train parents (*4 classes=20) + 3 test parents (*4 classes=12)."""
    X_train, X_test, y_train, y_test, f_names = generate_degradation_benchmark(parent_radiograph_pool, seed=42)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == 8 * 4
    assert len(f_names) >= 25


def test_quality_classifier_training_and_inference(parent_radiograph_pool):
    bundle = train_quality_classifier(parent_radiograph_pool, seed=42)
    assert bundle["rf_metrics"]["accuracy"] >= 0.70
    assert bundle["baseline_metrics"]["accuracy"] >= 0.50

    pred = predict_with_model_bundle(bundle, parent_radiograph_pool[0])
    assert pred["predicted_label"] in bundle["classes"]
    assert sum(pred["probabilities_pct"].values()) == pytest.approx(100.0, abs=0.5)


def test_compute_quality_index(parent_radiograph_pool):
    q = compute_quality_index(parent_radiograph_pool[0])
    assert 0.0 <= q["quality_score_100"] <= 100.0
    assert "features" in q
