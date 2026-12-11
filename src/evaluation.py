"""
Quantitative Evaluation & Performance Profiling Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Provides Full-Reference quality metrics (PSNR, SSIM, MSE, MAE), No-Reference
focus/sharpness metrics (Tenengrad, Spatial Frequency, Shannon Entropy, Contrast),
and cross-module execution latency benchmarking.
"""

import time
from typing import Dict, Any, List
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.enhancement import apply_clahe, apply_spatial_filter, equalize_histogram, apply_unsharp_mask
from src.frequency_analysis import compute_2d_fft, create_frequency_filter, apply_frequency_filter, reconstruct_idft, haar_wavelet_decompose_2d
from src.segmentation import apply_thresholding, detect_edges, apply_morphology, apply_watershed_segmentation
from src.feature_extraction import compile_feature_vector


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] >= 3:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = image.squeeze()
    return np.clip(gray, 0, 255).astype(np.uint8)


def compute_full_reference_metrics(ref_img: np.ndarray, test_img: np.ndarray) -> Dict[str, float]:
    """
    Computes exact full-reference quality metrics comparing a processed/test image
    against a known ground-truth clean reference image.

    Args:
        ref_img: Clean reference uint8 array.
        test_img: Processed/reconstructed uint8 array of matching spatial size.

    Returns:
        Dictionary containing mse, mae, psnr_db, and ssim.
    """
    if ref_img.shape[:2] != test_img.shape[:2]:
        raise ValueError(f"Spatial shape mismatch: {ref_img.shape[:2]} vs {test_img.shape[:2]}")

    r = _to_gray_uint8(ref_img) if ref_img.ndim != test_img.ndim else ref_img
    t = _to_gray_uint8(test_img) if ref_img.ndim != test_img.ndim else test_img

    diff = r.astype(np.float64) - t.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))

    if mse == 0.0:
        psnr_val = float("inf")
    else:
        psnr_val = float(peak_signal_noise_ratio(r, t, data_range=255))

    ch_axis = 2 if (r.ndim == 3 and r.shape[2] >= 3) else None
    ssim_val = float(structural_similarity(r, t, data_range=255, channel_axis=ch_axis))

    return {
        "mse": round(mse, 4),
        "mae": round(mae, 4),
        "psnr_db": round(psnr_val, 3) if np.isfinite(psnr_val) else 999.0,
        "ssim": round(ssim_val, 4),
    }


def compute_no_reference_metrics(image: np.ndarray) -> Dict[str, float]:
    """
    Computes objective No-Reference image quality metrics directly from raw clinical
    radiographs when no noise-free ground truth exists.

    Args:
        image: Input 2D grayscale or 3D RGB image array.

    Returns:
        Dictionary containing tenengrad_focus, spatial_frequency, entropy_bits,
        rms_contrast, and laplacian_sharpness.
    """
    gray = _to_gray_uint8(image)
    gf = gray.astype(np.float64)

    # Tenengrad Sobel Focus Measure
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx ** 2 + gy ** 2))

    # Spatial Frequency (Row & Column frequency energy)
    rf = float(np.sqrt(np.mean(np.diff(gf, axis=1) ** 2))) if gray.shape[1] > 1 else 0.0
    cf = float(np.sqrt(np.mean(np.diff(gf, axis=0) ** 2))) if gray.shape[0] > 1 else 0.0
    spatial_freq = float(np.sqrt(rf ** 2 + cf ** 2))

    # Shannon Entropy
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / max(1.0, hist.sum())
    p = p[p > 0]
    entropy = float(-np.sum(p * np.log2(p)))

    # RMS Contrast & Laplacian variance
    rms_contrast = float(np.std(gf))
    lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_64F, ksize=3)))

    return {
        "tenengrad_focus": round(tenengrad, 2),
        "spatial_frequency": round(spatial_freq, 3),
        "entropy_bits": round(entropy, 4),
        "rms_contrast": round(rms_contrast, 2),
        "laplacian_sharpness": round(lap_var, 2),
    }


def benchmark_pipeline_efficiency(image: np.ndarray) -> List[Dict[str, Any]]:
    """
    Profiles runtime efficiency (in milliseconds) and output quality indices across
    each core DIP module for the provided input radiograph.

    Args:
        image: Input image array.

    Returns:
        List of benchmark stage dictionaries.
    """
    gray = _to_gray_uint8(image)
    stages: List[Dict[str, Any]] = []

    def _run(name: str, module_week: str, fn):
        t0 = time.perf_counter()
        out = fn()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stages.append({"Stage": name, "Week": module_week, "Latency (ms)": ms, "Output Shape": str(getattr(out, "shape", type(out).__name__))})
        return out

    _run("Global Histogram Eq.", "Week 02", lambda: equalize_histogram(image))
    _run("CLAHE (LAB L* Space)", "Week 02", lambda: apply_clahe(image, clip_limit=2.5, tile_grid_size=(8, 8)))
    _run("Bilateral Denoising", "Week 02", lambda: apply_spatial_filter(image, filter_type="bilateral", d=9))
    _run("Unsharp Masking", "Week 02", lambda: apply_unsharp_mask(image, amount=1.8, threshold=3))

    def _fft_pipe():
        fs, _, _ = compute_2d_fft(gray)
        hm = create_frequency_filter(gray.shape, filter_type="gaussian", pass_type="low", cutoff=30.0)
        gs, _ = apply_frequency_filter(fs, hm)
        return reconstruct_idft(gs)

    _run("2D-FFT Gaussian LPF + IDFT", "Week 03", _fft_pipe)
    _run("2D Haar Wavelet (DWT)", "Week 03", lambda: haar_wavelet_decompose_2d(gray)["composite"])
    _run("Otsu Thresholding", "Week 04", lambda: apply_thresholding(gray, method="otsu")[0])
    _run("Canny Edge Detection", "Week 04", lambda: detect_edges(gray, method="canny")[0])
    _run("Morphological Opening", "Week 04", lambda: apply_morphology(gray, op="opening", kernel_size=5)[0])
    _run("Watershed Segmentation", "Week 04", lambda: apply_watershed_segmentation(gray)[0])
    _run("GLCM + Moments + Hu Features", "Week 05", lambda: compile_feature_vector(gray))

    return stages
