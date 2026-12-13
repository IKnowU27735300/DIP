"""
Spatial Domain Enhancement and Filtering Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Implements point transformations, histogram equalization, CLAHE,
spatial denoising filters (Gaussian, Median, Bilateral), and sharpening.
"""

from typing import Tuple, Optional, Union
import numpy as np
import cv2


def adjust_brightness_contrast(
    image: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.0
) -> np.ndarray:
    """
    Applies linear point transformation: g(x, y) = alpha * f(x, y) + beta.

    Args:
        image: Input uint8 image array.
        alpha: Contrast multiplier (> 0; 1.0 = unchanged).
        beta: Brightness offset (-100 to +100; 0.0 = unchanged).

    Returns:
        Adjusted uint8 image array.
    """
    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return adjusted


def apply_gamma_correction(
    image: np.ndarray,
    gamma: float = 1.0
) -> np.ndarray:
    """
    Applies power-law (gamma) intensity transformation: s = c * r^gamma (Gonzalez & Woods).

    Args:
        image: Input uint8 image array.
        gamma: Gamma exponent (> 0; gamma < 1.0 brightens shadows, gamma > 1.0 darkens highlights).

    Returns:
        Gamma-corrected uint8 image array.
    """
    if gamma <= 0:
        raise ValueError("Gamma must be strictly greater than 0.")

    # Pre-build 256-element lookup table using s = 255 * (r / 255)^gamma
    table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)
    return cv2.LUT(image, table)


def equalize_histogram(image: np.ndarray) -> np.ndarray:
    """
    Performs Global Histogram Equalization (HE).
    For grayscale, equalizes intensity directly.
    For RGB color images, converts to LAB color space and equalizes only the L*
    (Luminance) channel to enhance contrast without distorting chromaticity.

    Args:
        image: Input uint8 image array (Grayscale or RGB).

    Returns:
        Equalized uint8 image array.
    """
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        gray = image.squeeze()
        return cv2.equalizeHist(gray)
    elif image.ndim == 3 and image.shape[2] >= 3:
        # Convert RGB to LAB, equalize L channel, convert back
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l_eq = cv2.equalizeHist(l)
        merged = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    else:
        raise ValueError(f"Unsupported image shape for histogram equalization: {image.shape}")


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Limits noise over-amplification in uniform regions while enhancing local contrast.

    Args:
        image: Input uint8 image array (Grayscale or RGB).
        clip_limit: Threshold for contrast limiting (typically 1.0 to 4.0).
        tile_grid_size: Number of contextual grid tiles (default: 8x8).

    Returns:
        CLAHE-enhanced uint8 image array.
    """
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        gray = image.squeeze()
        return clahe.apply(gray)
    elif image.ndim == 3 and image.shape[2] >= 3:
        # Apply to L* channel in LAB space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l_clahe = clahe.apply(l)
        merged = cv2.merge([l_clahe, a, b])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    else:
        raise ValueError(f"Unsupported image shape for CLAHE: {image.shape}")


def apply_spatial_filter(
    image: np.ndarray,
    filter_type: str = "gaussian",
    kernel_size: int = 5,
    sigma: float = 1.0,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0
) -> np.ndarray:
    """
    Applies spatial domain noise reduction filtering.

    Args:
        image: Input uint8 image array.
        filter_type: 'gaussian', 'median', 'box', or 'bilateral'.
        kernel_size: Odd integer kernel size (e.g., 3, 5, 7).
        sigma: Standard deviation for Gaussian kernel.
        d: Diameter of pixel neighborhood for Bilateral filter.
        sigma_color: Filter sigma in color space for Bilateral filter.
        sigma_space: Filter sigma in coordinate space for Bilateral filter.

    Returns:
        Filtered uint8 image array.
    """
    ftype = filter_type.lower().strip()
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1  # Ensure odd

    if ftype == "gaussian":
        return cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)
    elif ftype == "median":
        return cv2.medianBlur(image, k)
    elif ftype == "box":
        return cv2.blur(image, (k, k))
    elif ftype == "bilateral":
        # Bilateral filter requires uint8
        return cv2.bilateralFilter(image, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    elif ftype in {"nlm", "nl_means", "non_local_means"}:
        h_strength = max(1.0, float(sigma) * 8.0)
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            return cv2.fastNlMeansDenoising(image.squeeze(), None, h=h_strength, templateWindowSize=7, searchWindowSize=21)
        return cv2.fastNlMeansDenoisingColored(image, None, h=h_strength, hColor=h_strength, templateWindowSize=7, searchWindowSize=21)
    else:
        raise ValueError(f"Unknown filter type: '{filter_type}'. Supported: gaussian, median, box, bilateral, nlm.")


def apply_laplacian_sharpening(
    image: np.ndarray,
    alpha: float = 0.4,
    kernel_size: int = 3
) -> np.ndarray:
    """
    Enhances spatial edges using discrete 2nd-order Laplacian sharpening:
    g(x, y) = f(x, y) - alpha * Laplacian(f(x, y))  (negative center sign convention).

    Args:
        image: Input uint8 image array.
        alpha: Scaling weight for Laplacian edge response (> 0).
        kernel_size: Odd aperture size for Laplacian operator (1, 3, 5, 7).

    Returns:
        Sharpened uint8 image array.
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    lap = cv2.Laplacian(image, cv2.CV_32F, ksize=k)
    sharpened = image.astype(np.float32) - float(alpha) * lap
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_unsharp_mask(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
    amount: float = 1.5,
    threshold: int = 0
) -> np.ndarray:
    """
    Enhances high-frequency spatial edge details using Unsharp Masking (High-Boost Filtering):
    g(x, y) = f(x, y) + amount * [f(x, y) - f_blurred(x, y)].

    Args:
        image: Input uint8 image array.
        kernel_size: Size of Gaussian blur kernel.
        sigma: Standard deviation for Gaussian blur.
        amount: Sharpening boost factor (> 0).
        threshold: Minimum difference threshold to apply boost (suppresses noise boost).

    Returns:
        Sharpened uint8 image array.
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    blurred = cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)

    # Compute high-frequency mask
    diff = image.astype(np.float32) - blurred.astype(np.float32)

    if threshold > 0:
        low_contrast_mask = np.abs(diff) < threshold
        diff[low_contrast_mask] = 0

    sharpened = image.astype(np.float32) + amount * diff
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_negative(image: np.ndarray) -> np.ndarray:
    """
    Applies photographic negative transformation: s = 255 - r.
    Highlights subtle dark hairline fractures against inverted bright backgrounds.

    Args:
        image: Input uint8 image array (Grayscale or RGB).

    Returns:
        Inverted uint8 image array.
    """
    return (255 - image.astype(np.uint8)).astype(np.uint8)


def apply_log_transform(
    image: np.ndarray,
    c: Optional[float] = None
) -> np.ndarray:
    """
    Applies logarithmic intensity transformation: s = c * log(1 + r).
    Expands dark low-intensity values (soft tissue / trabecular bone detail)
    while compressing high-intensity cortical peaks.

    Args:
        image: Input uint8 image array (Grayscale or RGB).
        c: Optional scaling constant; auto-computed from max intensity if None.

    Returns:
        Log-transformed uint8 image array.
    """
    def _log_plane(plane: np.ndarray) -> np.ndarray:
        arr = plane.astype(np.float32)
        max_val = float(np.max(arr))
        if max_val <= 0.0:
            return np.zeros_like(plane, dtype=np.uint8)
        scale = float(c) if c is not None else (255.0 / float(np.log1p(max_val)))
        out = scale * np.log1p(arr)
        return np.clip(out, 0, 255).astype(np.uint8)

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return _log_plane(image.squeeze())
    elif image.ndim == 3 and image.shape[2] >= 3:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_log = _log_plane(l_ch)
        return cv2.cvtColor(cv2.merge([l_log, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    else:
        raise ValueError(f"Unsupported image shape for log transform: {image.shape}")


def apply_contrast_stretching(
    image: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0
) -> np.ndarray:
    """
    Applies piecewise linear percentile contrast stretching: maps [P_low, P_high] -> [0, 255].
    Clips extreme outlier intensities and expands diagnostic bone dynamic range.

    Args:
        image: Input uint8 image array (Grayscale or RGB).
        low_percentile: Lower percentile bound (0 <= low < high <= 100).
        high_percentile: Upper percentile bound.

    Returns:
        Contrast-stretched uint8 image array.
    """
    if not (0.0 <= low_percentile < high_percentile <= 100.0):
        raise ValueError("Percentiles must satisfy 0 <= low_percentile < high_percentile <= 100.")

    def _stretch_plane(plane: np.ndarray) -> np.ndarray:
        arr = plane.astype(np.float32)
        p_low, p_high = np.percentile(arr, [low_percentile, high_percentile])
        if p_high - p_low <= 1e-6:
            return plane.astype(np.uint8)
        stretched = (arr - p_low) * (255.0 / (p_high - p_low))
        return np.clip(stretched, 0, 255).astype(np.uint8)

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return _stretch_plane(image.squeeze())
    elif image.ndim == 3 and image.shape[2] >= 3:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_str = _stretch_plane(l_ch)
        return cv2.cvtColor(cv2.merge([l_str, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    else:
        raise ValueError(f"Unsupported image shape for contrast stretching: {image.shape}")
