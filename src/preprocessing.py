"""
Image Preprocessing and Color Space Conversion Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Implements color-space transformations, aspect-ratio preserving resizing,
and pixel dynamic range normalizations.
"""

from typing import Tuple, Optional, Union
import numpy as np
import cv2


SUPPORTED_COLOR_SPACES = {"RGB", "GRAY", "GRAYSCALE", "HSV", "LAB", "YCRCB"}
INTERPOLATION_METHODS = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


def convert_color_space(image: np.ndarray, target_space: str) -> np.ndarray:
    """
    Converts a canonical RGB or Grayscale image into the requested target color space.

    Args:
        image: Source image array (RGB or Grayscale uint8).
        target_space: Target color space ('RGB', 'GRAY', 'HSV', 'LAB', 'YCRCB').

    Returns:
        Transformed image array.

    Raises:
        ValueError: If unsupported color space or invalid input array is provided.
    """
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a valid NumPy array.")

    target = target_space.upper().strip()
    if target not in SUPPORTED_COLOR_SPACES:
        raise ValueError(f"Unsupported color space: '{target_space}'. Supported: {sorted(list(SUPPORTED_COLOR_SPACES))}")

    is_gray = image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)

    if target in {"GRAY", "GRAYSCALE"}:
        if is_gray:
            return image.squeeze()
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    if is_gray:
        # Convert Grayscale to RGB first, then to target
        rgb = cv2.cvtColor(image.squeeze(), cv2.COLOR_GRAY2RGB)
    else:
        rgb = image

    if target == "RGB":
        return rgb
    elif target == "HSV":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    elif target == "LAB":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    elif target == "YCRCB":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    else:
        raise ValueError(f"Unhandled color conversion: {target}")


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    preserve_aspect_ratio: bool = True,
    interpolation: str = "bilinear"
) -> np.ndarray:
    """
    Resizes an image to the specified (width, height), optionally preserving aspect ratio.

    Args:
        image: Input image array.
        target_size: Tuple of (target_width, target_height).
        preserve_aspect_ratio: If True, scales image proportionally and fits within target_size.
        interpolation: Interpolation method ('nearest', 'bilinear', 'bicubic', 'area', 'lanczos').

    Returns:
        Resized NumPy image array.
    """
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target dimensions must be positive integers, got: ({target_w}, {target_h})")

    interp_flag = INTERPOLATION_METHODS.get(interpolation.lower(), cv2.INTER_LINEAR)
    h, w = image.shape[:2]

    if not preserve_aspect_ratio:
        return cv2.resize(image, (target_w, target_h), interpolation=interp_flag)

    # Scale proportionally to fit inside target box
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    return cv2.resize(image, (new_w, new_h), interpolation=interp_flag)


def normalize_dynamic_range(
    image: np.ndarray,
    method: str = "minmax",
    target_range: Tuple[float, float] = (0.0, 255.0)
) -> np.ndarray:
    """
    Normalizes the intensity dynamic range of an image array.

    Args:
        image: Input image array.
        method: 'minmax' or 'zscore'.
        target_range: (min_val, max_val) for minmax scaling.

    Returns:
        Normalized array.
    """
    arr = image.astype(np.float32)

    if method.lower() == "minmax":
        min_in, max_in = np.min(arr), np.max(arr)
        if max_in - min_in == 0:
            return np.full_like(image, fill_value=int(target_range[0]), dtype=np.uint8)
        norm = (arr - min_in) / (max_in - min_in)
        scaled = norm * (target_range[1] - target_range[0]) + target_range[0]
        return np.clip(scaled, target_range[0], target_range[1]).astype(np.uint8)

    elif method.lower() == "zscore":
        mean, std = np.mean(arr), np.std(arr)
        if std == 0:
            return np.zeros_like(arr)
        return (arr - mean) / std

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def decompose_channels(image: np.ndarray, color_space: str = "RGB") -> dict:
    """
    Decomposes an image into its individual constituent channels as 2D intensity maps.

    Args:
        image: Source image array.
        color_space: Color space ('RGB', 'GRAY', 'HSV', 'LAB', 'YCRCB').

    Returns:
        Dictionary mapping channel names to 2D uint8 NumPy arrays.
    """
    space = color_space.upper().strip()
    converted = convert_color_space(image, space)

    if converted.ndim == 2:
        return {"Luminance (Y)": converted}

    ch1 = converted[:, :, 0]
    ch2 = converted[:, :, 1]
    ch3 = converted[:, :, 2]

    if space == "RGB":
        return {
            "R (Red Channel)": ch1,
            "G (Green Channel)": ch2,
            "B (Blue Channel)": ch3
        }
    elif space == "HSV":
        return {
            "H (Hue - Angular Tint 0-179)": ch1,
            "S (Saturation - Purity 0-255)": ch2,
            "V (Value - Brightness 0-255)": ch3
        }
    elif space == "LAB":
        return {
            "L* (Lightness 0-255)": ch1,
            "a* (Green to Red Chrominance)": ch2,
            "b* (Blue to Yellow Chrominance)": ch3
        }
    elif space == "YCRCB":
        return {
            "Y (Luma / Brightness)": ch1,
            "Cr (Chroma Red Difference)": ch2,
            "Cb (Chroma Blue Difference)": ch3
        }
    else:
        return {
            "Channel 1": ch1,
            "Channel 2": ch2,
            "Channel 3": ch3
        }


def clean_image_pipeline(
    image: np.ndarray,
    standardize_grayscale: bool = False,
    trim_dark_borders: bool = True,
    border_threshold: int = 8,
    clip_outliers: bool = True,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
    denoise_method: str = "bilateral",
    remove_speckles: bool = True,
    normalize_range: bool = True,
) -> Tuple[np.ndarray, dict]:
    """
    Executes a configurable, auditable Image Data Cleaning pipeline on an input image.

    Stages:
        1. Channel / Color Standardization (canonical uint8 RGB or single-channel Grayscale).
        2. Empty / Dark Scanner Border Removal (auto-crops zero/near-black framing).
        3. Intensity Outlier Clipping (suppresses hot/dead sensor spikes via percentile bounds).
        4. Spatial Noise Removal (Bilateral, Median, Gaussian, NLM, or None).
        5. Salt-and-Pepper Impulse Despeckling (replaces isolated >35-intensity spikes with 3x3 median).
        6. Dynamic Range Min-Max Normalization [0, 255].

    Returns:
        Tuple of (cleaned_image_uint8, cleaning_report_dict).
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")

    from src.enhancement import apply_spatial_filter

    work = image.copy()
    if work.dtype != np.uint8:
        work = np.clip(work, 0, 255).astype(np.uint8)

    orig_shape = work.shape
    orig_min, orig_max = int(np.min(work)), int(np.max(work))
    stages_applied = []

    # Stage 1: Color / Channel Standardization
    if standardize_grayscale:
        work = convert_color_space(work, "GRAY")
        stages_applied.append("Standardized to 1-channel Grayscale luminance")
    elif work.ndim == 2:
        work = cv2.cvtColor(work, cv2.COLOR_GRAY2RGB)
        stages_applied.append("Standardized Grayscale to canonical 3-channel RGB")

    # Stage 2: Dark Scanner Border Trimming
    borders_cropped_px = 0
    if trim_dark_borders:
        gray_chk = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY) if work.ndim == 3 else work
        mask = gray_chk > int(border_threshold)
        if np.any(mask):
            ys, xs = np.where(mask)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            # Only crop when trimmed area stays meaningful (>= 40% of original dims)
            if (y1 - y0) >= max(16, int(0.4 * work.shape[0])) and (x1 - x0) >= max(16, int(0.4 * work.shape[1])):
                cropped_rows = work.shape[0] - (y1 - y0)
                cropped_cols = work.shape[1] - (x1 - x0)
                if cropped_rows > 0 or cropped_cols > 0:
                    work = work[y0:y1, x0:x1]
                    borders_cropped_px = cropped_rows + cropped_cols
                    stages_applied.append(
                        f"Trimmed dark scanner borders ({cropped_cols}px W, {cropped_rows}px H removed)"
                    )
                else:
                    stages_applied.append("Border scan clean (0 empty border rows/cols)")

    # Stage 3: Percentile Outlier Clipping (Dead/Hot Pixels)
    outlier_pixels_clipped = 0
    if clip_outliers:
        p_lo, p_hi = np.percentile(work, [float(low_pct), float(high_pct)])
        if p_hi > p_lo:
            outlier_mask = (work < p_lo) | (work > p_hi)
            outlier_pixels_clipped = int(np.sum(outlier_mask))
            work = np.clip(work, p_lo, p_hi).astype(np.uint8)
            stages_applied.append(
                f"Clipped intensity outliers outside [{low_pct:.1f}%, {high_pct:.1f}%] ({outlier_pixels_clipped} values)"
            )

    # Stage 4: Impulse / Salt-and-Pepper Despeckling (targeted spike replacement)
    speckles_repaired = 0
    if remove_speckles:
        med3 = cv2.medianBlur(work, 3)
        diff = np.abs(work.astype(np.int16) - med3.astype(np.int16))
        spike_mask = diff > 35
        speckles_repaired = int(np.sum(spike_mask))
        if speckles_repaired > 0:
            work = np.where(spike_mask, med3, work).astype(np.uint8)
        stages_applied.append(f"Salt-and-pepper despeckling ({speckles_repaired} spike values repaired)")

    # Stage 5: Spatial Denoising Filter
    d_method = str(denoise_method or "none").lower().strip()
    if d_method != "none":
        work = apply_spatial_filter(work, filter_type=d_method, kernel_size=3, sigma=1.0, d=7, sigma_color=50.0, sigma_space=50.0)
        stages_applied.append(f"Applied {d_method.upper()} noise reduction")

    # Stage 6: Dynamic Range Standardization [0, 255]
    if normalize_range:
        work = normalize_dynamic_range(work, method="minmax", target_range=(0.0, 255.0))
        stages_applied.append("Normalized dynamic range to [0, 255]")

    report = {
        "original_shape": f"{orig_shape[1]}x{orig_shape[0]}x{orig_shape[2] if len(orig_shape) == 3 else 1}",
        "cleaned_shape": f"{work.shape[1]}x{work.shape[0]}x{work.shape[2] if work.ndim == 3 else 1}",
        "borders_cropped_px": borders_cropped_px,
        "outlier_values_clipped": outlier_pixels_clipped,
        "speckles_repaired": speckles_repaired,
        "denoise_method": d_method,
        "dynamic_range_before": f"[{orig_min}, {orig_max}]",
        "dynamic_range_after": f"[{int(np.min(work))}, {int(np.max(work))}]",
        "stages_applied": stages_applied,
        "stage_count": len(stages_applied),
    }
    return work, report


