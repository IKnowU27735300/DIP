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

