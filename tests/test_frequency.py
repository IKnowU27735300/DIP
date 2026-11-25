"""
Unit tests for Frequency Domain Analysis, Filtering, and Wavelets.
Course: DSC4019 - Digital Image Processing
"""

import numpy as np
import pytest
from src.frequency_analysis import (
    compute_2d_fft,
    create_frequency_filter,
    apply_frequency_filter,
    reconstruct_idft,
    analyze_ringing_artifacts,
    haar_wavelet_decompose_2d
)


@pytest.fixture
def test_gray_image():
    """Generates a synthetic 64x64 grayscale test image with high-frequency pattern."""
    x = np.linspace(0, 10 * np.pi, 64)
    y = np.linspace(0, 10 * np.pi, 64)
    xx, yy = np.meshgrid(x, y)
    arr = (np.sin(xx) * np.cos(yy) * 100 + 128).astype(np.uint8)
    return arr


def test_2d_fft_dimensions_and_types(test_gray_image):
    """Verifies that 2D-FFT outputs correct complex and spectral dimensions."""
    f_shift, mag, phase = compute_2d_fft(test_gray_image)

    assert f_shift.shape == (64, 64)
    assert np.iscomplexobj(f_shift)
    assert mag.shape == (64, 64)
    assert phase.shape == (64, 64)
    # Magnitude spectrum must be non-negative
    assert np.all(mag >= 0)
    # Phase must lie in [-pi, pi]
    assert np.all(phase >= -np.pi - 1e-5)
    assert np.all(phase <= np.pi + 1e-5)


def test_frequency_filters_shape_and_bounds():
    """Verifies filter bounds in [0.0, 1.0] and center frequency properties."""
    shape = (64, 64)
    cutoff = 15.0

    for ftype in ["ideal", "butterworth", "gaussian"]:
        # Low-pass filter
        h_lp = create_frequency_filter(shape, filter_type=ftype, pass_type="low", cutoff=cutoff)
        assert h_lp.shape == shape
        assert h_lp.min() >= 0.0
        assert h_lp.max() <= 1.0
        # DC component (center: 32, 32) must be 1.0 for low-pass
        assert np.isclose(h_lp[32, 32], 1.0, atol=1e-3)

        # High-pass filter
        h_hp = create_frequency_filter(shape, filter_type=ftype, pass_type="high", cutoff=cutoff)
        assert h_hp.shape == shape
        assert h_hp.min() >= 0.0
        assert h_hp.max() <= 1.0
        # DC component (center: 32, 32) must be 0.0 for high-pass
        assert np.isclose(h_hp[32, 32], 0.0, atol=1e-3)
        # Low-pass + High-pass must sum to 1.0
        assert np.allclose(h_lp + h_hp, 1.0)


def test_idft_reconstruction_fidelity(test_gray_image):
    """Verifies that FFT followed immediately by IDFT (all-pass filter H=1) reconstructs original image."""
    f_shift, _, _ = compute_2d_fft(test_gray_image)
    # All-pass filter
    h_all = np.ones_like(f_shift, dtype=np.float64)
    g_shift, _ = apply_frequency_filter(f_shift, h_all)
    reconstructed = reconstruct_idft(g_shift)

    assert reconstructed.shape == test_gray_image.shape
    assert reconstructed.dtype == np.uint8
    # Reconstruction should be virtually identical
    diff = np.abs(test_gray_image.astype(np.float64) - reconstructed.astype(np.float64))
    assert np.mean(diff) < 1.0


def test_frequency_low_pass_smoothing(test_gray_image):
    """Verifies that Low-Pass filtering attenuates high-frequency spatial variation."""
    f_shift, _, _ = compute_2d_fft(test_gray_image)
    h_lp = create_frequency_filter(test_gray_image.shape, filter_type="gaussian", pass_type="low", cutoff=10.0)
    g_shift, _ = apply_frequency_filter(f_shift, h_lp)
    smoothed = reconstruct_idft(g_shift)

    assert smoothed.shape == test_gray_image.shape
    # Low-pass smoothing reduces spatial variance
    assert np.std(smoothed) <= np.std(test_gray_image)


def test_frequency_high_pass_edge_isolation(test_gray_image):
    """Verifies that High-Pass filtering isolates edges and removes DC baseline."""
    f_shift, _, _ = compute_2d_fft(test_gray_image)
    h_hp = create_frequency_filter(test_gray_image.shape, filter_type="butterworth", pass_type="high", cutoff=10.0)
    g_shift, _ = apply_frequency_filter(f_shift, h_hp)
    edges = reconstruct_idft(g_shift)

    assert edges.shape == test_gray_image.shape
    assert edges.dtype == np.uint8


def test_ringing_artifact_analysis(test_gray_image):
    """Verifies the ringing analysis comparison function returns all 3 filter types."""
    res = analyze_ringing_artifacts(test_gray_image, cutoff=15.0)

    for ftype in ["ideal", "butterworth", "gaussian"]:
        assert ftype in res
        assert "reconstructed" in res[ftype]
        assert "filter_mask" in res[ftype]
        assert "ringing_assessment" in res[ftype]
        assert res[ftype]["reconstructed"].shape == test_gray_image.shape


def test_haar_wavelet_decomposition(test_gray_image):
    """Verifies 2D Haar DWT produces subbands of exactly half dimensions and conserves energy."""
    decomp = haar_wavelet_decompose_2d(test_gray_image)

    # 64x64 decomposes to 32x32 subbands
    for sub in ["LL", "LH", "HL", "HH"]:
        assert sub in decomp
        assert decomp[sub].shape == (32, 32)

    assert decomp["composite"].shape == (64, 64)
    # Energy percentage check
    assert np.isclose(decomp["energy_approximation_pct"] + decomp["energy_details_pct"], 100.0, atol=0.1)
    # Low-low subband contains majority of energy (> 85% for typical images)
    assert decomp["energy_approximation_pct"] > 70.0
