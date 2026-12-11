"""
Feature Extraction & Morphometric Characterization Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Extracts statistical intensity moments, Gray-Level Co-occurrence Matrix (GLCM)
Haralick texture features, and binary shape / Hu Invariant Moment descriptors.
"""

from typing import Dict, Any, Sequence, List
import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops

from src.segmentation import apply_thresholding


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Converts any valid image array into 2D uint8 grayscale."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim == 3 and image.shape[2] >= 3:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = image.squeeze()
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def extract_statistical_features(image: np.ndarray) -> Dict[str, float]:
    """
    Computes 1st to 4th order intensity statistical moments and Shannon entropy.

    Args:
        image: Input 2D grayscale or 3D RGB uint8 image.

    Returns:
        Dictionary of intensity moments and information entropy.
    """
    gray = _to_gray_uint8(image)
    flat = gray.astype(np.float64).ravel()

    mean_val = float(np.mean(flat))
    var_val = float(np.var(flat))
    std_val = float(np.sqrt(var_val))

    if std_val > 1e-8:
        centered = (flat - mean_val) / std_val
        skewness = float(np.mean(centered ** 3))
        kurtosis = float(np.mean(centered ** 4) - 3.0)  # Excess kurtosis
    else:
        skewness = 0.0
        kurtosis = 0.0

    # 256-bin probability distribution for Shannon Entropy and uniformity (energy)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    probs = hist / max(1.0, hist.sum())
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    hist_energy = float(np.sum(probs ** 2))

    return {
        "stat_mean": round(mean_val, 4),
        "stat_std": round(std_val, 4),
        "stat_variance": round(var_val, 4),
        "stat_skewness": round(skewness, 4),
        "stat_kurtosis": round(kurtosis, 4),
        "stat_entropy": round(entropy, 4),
        "stat_energy": round(hist_energy, 6),
        "stat_min": float(np.min(gray)),
        "stat_max": float(np.max(gray)),
        "stat_median": float(np.median(gray)),
    }


def extract_glcm_texture_features(
    image: np.ndarray,
    distances: Sequence[int] = (1, 2),
    angles: Sequence[float] = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0),
    levels: int = 32
) -> Dict[str, float]:
    """
    Computes symmetric, normalized Gray-Level Co-occurrence Matrix (GLCM) texture
    descriptors averaged across spatial angles and distances.

    Quantizes 8-bit grayscale into `levels` bins (default 32) for statistical stability
    and fast computation across clinical radiographs.

    Args:
        image: Input 2D grayscale or 3D RGB image.
        distances: Pixel offset distances.
        angles: Angular directions in radians.
        levels: Quantization levels (default 32).

    Returns:
        Dictionary containing contrast, dissimilarity, homogeneity, energy,
        correlation, and ASM metrics.
    """
    gray = _to_gray_uint8(image)
    bin_width = max(1, 256 // levels)
    quantized = np.clip(gray // bin_width, 0, levels - 1).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=list(distances),
        angles=list(angles),
        levels=levels,
        symmetric=True,
        normed=True,
    )

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    out: Dict[str, float] = {}
    for prop in props:
        mat = graycoprops(glcm, prop)
        val = float(np.mean(mat))
        if np.isnan(val):
            val = 0.0
        out[f"glcm_{prop.lower()}"] = round(val, 6)
    return out


def extract_shape_descriptors(image: np.ndarray) -> Dict[str, float]:
    """
    Extracts primary foreground contour shape descriptors and 7 log-transformed
    Hu Invariant Moments (rotation, scale, and reflection invariant).

    If input is not already binary, applies Otsu thresholding automatically.

    Args:
        image: Input binary mask or grayscale/RGB radiograph.

    Returns:
        Dictionary of contour geometry metrics and Hu moments (hu_1..hu_7).
    """
    gray = _to_gray_uint8(image)
    is_binary = np.all(np.isin(gray, [0, 255]))
    if is_binary:
        binary = gray
    else:
        binary, _ = apply_thresholding(gray, method="otsu", gaussian_preblur=True)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        empty_res: Dict[str, float] = {
            "shape_contour_count": 0.0,
            "shape_area": 0.0,
            "shape_perimeter": 0.0,
            "shape_circularity": 0.0,
            "shape_aspect_ratio": 0.0,
            "shape_solidity": 0.0,
            "shape_extent": 0.0,
        }
        for i in range(1, 8):
            empty_res[f"hu_{i}"] = 0.0
        return empty_res

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, True))
    circularity = float((4.0 * np.pi * area) / (perimeter ** 2)) if perimeter > 1e-6 else 0.0

    _, _, bw, bh = cv2.boundingRect(largest)
    aspect_ratio = float(bw / bh) if bh > 0 else 0.0
    extent = float(area / (bw * bh)) if (bw * bh) > 0 else 0.0

    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / hull_area) if hull_area > 1e-6 else 0.0

    # Compute Hu Moments on the binary foreground mask for consistency under rotation/scale
    moments = cv2.moments(binary)
    hu_raw = cv2.HuMoments(moments).ravel()
    hu_log: List[float] = []
    for h_val in hu_raw:
        if abs(h_val) > 1e-30:
            hu_log.append(round(float(-np.sign(h_val) * np.log10(abs(h_val))), 4))
        else:
            hu_log.append(0.0)

    result: Dict[str, float] = {
        "shape_contour_count": float(len(contours)),
        "shape_area": round(area, 2),
        "shape_perimeter": round(perimeter, 2),
        "shape_circularity": round(circularity, 4),
        "shape_aspect_ratio": round(aspect_ratio, 4),
        "shape_solidity": round(solidity, 4),
        "shape_extent": round(extent, 4),
    }
    for i, h_val in enumerate(hu_log, start=1):
        result[f"hu_{i}"] = h_val
    return result


def compile_feature_vector(image: np.ndarray) -> Dict[str, float]:
    """
    Compiles a unified quantitative feature dictionary combining intensity moments,
    GLCM Haralick texture features, Sobel/Tenengrad sharpness, and shape/Hu moments.

    Args:
        image: Input 2D grayscale or 3D RGB radiograph array.

    Returns:
        Flat dictionary of all extracted numeric DIP features.
    """
    gray = _to_gray_uint8(image)
    feats: Dict[str, float] = {}
    feats.update(extract_statistical_features(gray))
    feats.update(extract_glcm_texture_features(gray))
    feats.update(extract_shape_descriptors(gray))

    # Add spatial sharpness gradient features (useful for blur & noise discrimination)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_sq = gx ** 2 + gy ** 2
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)

    feats["grad_tenengrad"] = round(float(np.mean(grad_sq)), 4)
    feats["grad_laplacian_var"] = round(float(np.var(lap)), 4)
    return feats
