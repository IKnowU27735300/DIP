"""
Unit tests for Quantitative Evaluation Metrics & Pipeline Profiling.
Course: DSC4019 - Digital Image Processing
"""

import numpy as np
import pytest
from src.evaluation import (
    compute_full_reference_metrics,
    compute_no_reference_metrics,
    benchmark_pipeline_efficiency,
)


def test_psnr_and_ssim_identical_images():
    img = np.random.RandomState(42).randint(0, 255, size=(64, 64), dtype=np.uint8)
    metrics = compute_full_reference_metrics(img, img)
    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["ssim"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["psnr_db"] >= 900.0


def test_psnr_and_ssim_degraded_range():
    rng = np.random.RandomState(42)
    ref = rng.randint(50, 200, size=(64, 64), dtype=np.uint8)
    noisy = np.clip(ref.astype(np.float32) + rng.normal(0, 15, ref.shape), 0, 255).astype(np.uint8)
    metrics = compute_full_reference_metrics(ref, noisy)
    assert 15.0 < metrics["psnr_db"] < 35.0
    assert 0.0 < metrics["ssim"] < 1.0


def test_no_reference_metrics():
    img = np.random.RandomState(42).randint(20, 220, size=(64, 64), dtype=np.uint8)
    nr = compute_no_reference_metrics(img)
    assert nr["tenengrad_focus"] > 0.0
    assert nr["spatial_frequency"] > 0.0
    assert nr["entropy_bits"] > 0.0
    assert nr["rms_contrast"] > 0.0


def test_benchmark_pipeline_efficiency():
    img = np.random.RandomState(42).randint(20, 220, size=(64, 64, 3), dtype=np.uint8)
    stages = benchmark_pipeline_efficiency(img)
    assert len(stages) >= 10
    for s in stages:
        assert s["Latency (ms)"] >= 0.0
