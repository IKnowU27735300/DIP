"""
Image Segmentation, Edge Detection, and Mathematical Morphology Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Implements global/Otsu/adaptive thresholding, gradient edge detectors (Sobel,
Scharr, LoG, Canny), morphological structuring-element operators, and
distance-transform marker-controlled Watershed segmentation.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import cv2


STRUCTURING_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "rectangle": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "disk": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def _to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Converts RGB/BGR or squeezed single-channel image to 2D uint8 grayscale."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim == 3 and image.shape[2] >= 3:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = image.squeeze()
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def apply_thresholding(
    image: np.ndarray,
    method: str = "otsu",
    threshold: int = 128,
    block_size: int = 15,
    c_val: float = 3.0,
    gaussian_preblur: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Segments foreground bone/structures from dark radiograph background via thresholding.

    Args:
        image: Input 2D Grayscale or 3D RGB image array.
        method: 'manual', 'otsu', 'adaptive_gaussian', or 'adaptive_mean'.
        threshold: Cutoff threshold [0, 255] used when method='manual'.
        block_size: Odd local neighborhood size (>= 3) for adaptive methods.
        c_val: Constant subtracted from local weighted mean in adaptive methods.
        gaussian_preblur: Applies mild 5x5 Gaussian smoothing prior to Otsu thresholding.

    Returns:
        Tuple of (binary_mask_uint8 [0 or 255], info_dict).
    """
    gray = _to_grayscale_uint8(image)
    m = method.lower().strip()

    if m in {"manual", "global"}:
        t_val = int(np.clip(threshold, 0, 255))
        _, binary = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY)
        used_thresh: Any = t_val
    elif m == "otsu":
        src = cv2.GaussianBlur(gray, (5, 5), 0) if gaussian_preblur else gray
        otsu_t, binary = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        used_thresh = round(float(otsu_t), 2)
    elif m in {"adaptive_gaussian", "adaptive", "adaptive_mean"}:
        blk = max(3, int(block_size))
        if blk % 2 == 0:
            blk += 1
        adapt_mode = (
            cv2.ADAPTIVE_THRESH_MEAN_C
            if m == "adaptive_mean"
            else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        )
        binary = cv2.adaptiveThreshold(
            gray, 255, adapt_mode, cv2.THRESH_BINARY, blk, float(c_val)
        )
        used_thresh = f"{m} (block={blk}, C={c_val})"
    else:
        raise ValueError(
            f"Unknown thresholding method '{method}'. "
            "Supported: manual, otsu, adaptive_gaussian, adaptive_mean."
        )

    fg_pct = round(float(np.mean(binary == 255) * 100.0), 2)
    return binary, {
        "method": m,
        "threshold_value": used_thresh,
        "foreground_pct": fg_pct,
        "background_pct": round(100.0 - fg_pct, 2),
    }


def detect_edges(
    image: np.ndarray,
    method: str = "canny",
    t_low: int = 50,
    t_high: int = 150,
    ksize: int = 3
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Detects cortical bone boundaries and intensity discontinuities via gradient/edge operators.

    Args:
        image: Input 2D Grayscale or 3D RGB image array.
        method: 'canny', 'sobel', 'scharr', or 'log' (Laplacian of Gaussian).
        t_low: Lower hysteresis threshold for Canny edge detection.
        t_high: Upper hysteresis threshold for Canny edge detection.
        ksize: Odd kernel aperture for Sobel/LoG (1, 3, 5, 7).

    Returns:
        Tuple of (edge_map_uint8, info_dict).
    """
    gray = _to_grayscale_uint8(image)
    m = method.lower().strip()
    k = max(3, int(ksize))
    if k % 2 == 0:
        k += 1

    info: Dict[str, Any] = {"method": m}

    if m == "canny":
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        edges = cv2.Canny(blurred, int(t_low), int(t_high))
        info["thresholds"] = f"({t_low}, {t_high})"
    elif m == "sobel":
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
        mag = np.hypot(gx, gy)
        edges = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        info["ksize"] = k
    elif m == "scharr":
        gx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        gy = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        mag = np.hypot(gx, gy)
        edges = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    elif m in {"log", "laplacian"}:
        blurred = cv2.GaussianBlur(gray, (k, k), 1.0)
        lap = np.abs(cv2.Laplacian(blurred, cv2.CV_64F, ksize=k))
        edges = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        info["ksize"] = k
    else:
        raise ValueError(f"Unknown edge method '{method}'. Supported: canny, sobel, scharr, log.")

    info["edge_density_pct"] = round(float(np.mean(edges > 32) * 100.0), 2)
    return edges, info


def create_structuring_element(shape: str = "ellipse", kernel_size: int = 5) -> np.ndarray:
    """
    Constructs a binary morphological structuring element (SE).

    Args:
        shape: 'ellipse', 'rect', or 'cross'.
        kernel_size: Odd integer kernel dimension (>= 3).

    Returns:
        Binary uint8 structuring element matrix.
    """
    s = shape.lower().strip()
    if s not in STRUCTURING_SHAPES:
        raise ValueError(f"Unsupported SE shape '{shape}'. Supported: {sorted(list(STRUCTURING_SHAPES.keys()))}")
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(STRUCTURING_SHAPES[s], (k, k))


def apply_morphology(
    image: np.ndarray,
    op: str = "opening",
    shape: str = "ellipse",
    kernel_size: int = 5,
    iterations: int = 1,
    auto_binarize: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies mathematical morphology operations on a binary mask or grayscale image.

    Args:
        image: Input grayscale, RGB, or binary mask image array.
        op: 'erosion', 'dilation', 'opening', 'closing', 'gradient', 'tophat', or 'blackhat'.
        shape: Structuring element geometry ('ellipse', 'rect', 'cross').
        kernel_size: Odd kernel size (>= 3).
        iterations: Number of sequential morphological passes (>= 1).
        auto_binarize: If True, Otsu-binarizes non-binary images for binary ops
                       ('erosion', 'dilation', 'opening', 'closing').

    Returns:
        Tuple of (result_uint8, info_dict).
    """
    gray = _to_grayscale_uint8(image)
    op_name = op.lower().strip()
    se = create_structuring_element(shape=shape, kernel_size=kernel_size)
    iters = max(1, int(iterations))

    is_binary = np.all(np.isin(gray, [0, 255]))
    if auto_binarize and not is_binary and op_name in {"erosion", "dilation", "opening", "closing"}:
        work, _ = apply_thresholding(gray, method="otsu")
    else:
        work = gray

    if op_name == "erosion":
        out = cv2.erode(work, se, iterations=iters)
    elif op_name == "dilation":
        out = cv2.dilate(work, se, iterations=iters)
    elif op_name == "opening":
        out = cv2.morphologyEx(work, cv2.MORPH_OPEN, se, iterations=iters)
    elif op_name == "closing":
        out = cv2.morphologyEx(work, cv2.MORPH_CLOSE, se, iterations=iters)
    elif op_name == "gradient":
        out = cv2.morphologyEx(work, cv2.MORPH_GRADIENT, se, iterations=iters)
    elif op_name == "tophat":
        out = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se, iterations=iters)
    elif op_name == "blackhat":
        out = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se, iterations=iters)
    else:
        raise ValueError(
            f"Unknown morphological operation '{op}'. "
            "Supported: erosion, dilation, opening, closing, gradient, tophat, blackhat."
        )

    return out, {
        "operation": op_name,
        "structuring_element": f"{shape} ({se.shape[0]}x{se.shape[1]})",
        "iterations": iters,
        "foreground_pct": round(float(np.mean(out > 127) * 100.0), 2),
    }


def apply_watershed_segmentation(
    image: np.ndarray,
    min_dist_ratio: float = 0.35,
    opening_ksize: int = 3
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Performs Distance-Transform Marker-Controlled Watershed segmentation to separate
    connected bone structures or overlapping foreground regions.

    Args:
        image: Input 2D Grayscale or 3D RGB image array.
        min_dist_ratio: Fraction of max Euclidean distance used to define sure foreground seeds.
        opening_ksize: Odd kernel size for morphological noise cleaning prior to distance transform.

    Returns:
        Tuple of (boundary_overlay_rgb, marker_labels_2d, info_dict).
    """
    gray = _to_grayscale_uint8(image)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image[:, :, :3].copy()

    # Step 1: Otsu binarization
    thresh, _ = apply_thresholding(gray, method="otsu", gaussian_preblur=True)

    # Step 2: Morphological Opening to suppress small speckles
    se = create_structuring_element("ellipse", max(3, opening_ksize))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, se, iterations=2)

    # Step 3: Sure background via Dilation
    sure_bg = cv2.dilate(opening, se, iterations=3)

    # Step 4: Sure foreground via Euclidean Distance Transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    max_dist = float(dist_transform.max())
    if max_dist > 0:
        _, sure_fg = cv2.threshold(dist_transform, float(min_dist_ratio) * max_dist, 255, 0)
    else:
        sure_fg = np.zeros_like(opening)
    sure_fg = sure_fg.astype(np.uint8)

    # Step 5: Unknown boundary zone
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Step 6: Connected components labeling (offset by +1 so unknown can be 0)
    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Step 7: Marker-controlled Watershed flooding
    labels = cv2.watershed(rgb, markers)
    overlay = rgb.copy()
    # Mark Watershed ridgelines (-1) in crisp cyan/red
    overlay[labels == -1] = [255, 64, 64]

    # Connected regions excluding background (label 1) and boundaries (-1)
    unique_regions = [int(v) for v in np.unique(labels) if v > 1]

    return overlay, labels, {
        "method": "watershed",
        "detected_regions": len(unique_regions),
        "raw_components": max(0, int(num_labels) - 1),
        "max_distance_px": round(max_dist, 2),
        "dist_ratio": float(min_dist_ratio),
    }
