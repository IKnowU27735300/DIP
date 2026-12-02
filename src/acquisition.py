"""
Image Acquisition and Ingestion Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

This module implements robust file ingestion, validation, metadata extraction,
and raw dataset inventory scanning according to faculty requirements.
"""

import os
import io
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional, Union
import numpy as np
import cv2
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MAX_IMAGE_DIMENSION,
    RAW_DATA_DIR,
)


class ImageAcquisitionError(Exception):
    """Custom exception raised for image loading and validation failures."""
    pass


def validate_image_file(
    source: Union[str, Path, bytes, io.BytesIO],
    filename: Optional[str] = None
) -> Tuple[bool, str]:
    """
    Validates whether an input file has a supported extension, within size limits,
    and is structurally readable.

    Args:
        source: File path, bytes, or BytesIO object.
        filename: Optional filename for extension checks when source is bytes.

    Returns:
        Tuple of (is_valid: bool, message: str)
    """
    name = ""
    file_size = 0

    if isinstance(source, (str, Path)):
        path = Path(source)
        name = path.name
        if not path.exists():
            return False, f"File does not exist: {path}"
        if not path.is_file():
            return False, f"Path is not a regular file: {path}"
        file_size = path.stat().st_size
    elif isinstance(source, bytes):
        name = filename or "uploaded_image"
        file_size = len(source)
    elif isinstance(source, io.BytesIO):
        name = filename or "uploaded_image"
        curr_pos = source.tell()
        source.seek(0, io.SEEK_END)
        file_size = source.tell()
        source.seek(curr_pos)
    else:
        return False, f"Unsupported source type: {type(source)}"

    # Check extension
    ext = Path(name).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file extension '{ext}'. Allowed: {sorted(list(ALLOWED_EXTENSIONS))}"

    # Check file size
    if file_size == 0:
        return False, "File is empty (0 bytes)."
    if file_size > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
        actual_mb = file_size / (1024 * 1024)
        return False, f"File size ({actual_mb:.2f} MB) exceeds maximum allowed ({max_mb:.0f} MB)."

    return True, "File validation passed."


def load_image(
    source: Union[str, Path, bytes, io.BytesIO, Any],
    as_gray: bool = False,
    filename: Optional[str] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Loads an image from a file path, byte stream, or Streamlit UploadedFile,
    converts to canonical RGB (or single-channel Grayscale), validates structural integrity,
    and returns the NumPy image array along with its extracted metadata.

    Args:
        source: File path, bytes, BytesIO, or Streamlit UploadedFile.
        as_gray: If True, converts image to single-channel 8-bit grayscale.
        filename: Optional filename override.

    Returns:
        Tuple of (image_array: np.ndarray, metadata: Dict[str, Any])

    Raises:
        ImageAcquisitionError: If file validation or image decoding fails.
    """
    # Handle Streamlit UploadedFile duck-typing
    orig_filename = filename
    if hasattr(source, "name") and not orig_filename:
        orig_filename = getattr(source, "name")

    # Read bytes if needed
    raw_bytes: Optional[bytes] = None
    file_size: int = 0
    resolved_path: Optional[str] = None

    if isinstance(source, (str, Path)):
        resolved_path = str(Path(source).resolve())
        is_valid, msg = validate_image_file(source, orig_filename)
        if not is_valid:
            raise ImageAcquisitionError(msg)
        file_size = Path(source).stat().st_size
    elif hasattr(source, "read"):
        # File-like object (BytesIO or UploadedFile)
        curr_pos = getattr(source, "tell", lambda: 0)()
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(curr_pos)
        file_size = len(raw_bytes)
        is_valid, msg = validate_image_file(raw_bytes, orig_filename)
        if not is_valid:
            raise ImageAcquisitionError(msg)
    elif isinstance(source, bytes):
        raw_bytes = source
        file_size = len(raw_bytes)
        is_valid, msg = validate_image_file(raw_bytes, orig_filename)
        if not is_valid:
            raise ImageAcquisitionError(msg)
    else:
        raise ImageAcquisitionError(f"Unsupported image source: {type(source)}")

    # Decode image using OpenCV with fallback to PIL
    img_array: Optional[np.ndarray] = None
    try:
        if resolved_path:
            # Read via OpenCV
            img_bgr = cv2.imread(resolved_path, cv2.IMREAD_UNCHANGED)
            if img_bgr is not None:
                if len(img_bgr.shape) == 2:
                    img_array = img_bgr if as_gray else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
                elif img_bgr.shape[2] == 4:
                    # RGBA -> RGB or Gray
                    if as_gray:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2GRAY)
                    else:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
                else:
                    if as_gray:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                    else:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        elif raw_bytes is not None:
            nparr = np.frombuffer(raw_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if img_bgr is not None:
                if len(img_bgr.shape) == 2:
                    img_array = img_bgr if as_gray else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
                elif img_bgr.shape[2] == 4:
                    if as_gray:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2GRAY)
                    else:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
                else:
                    if as_gray:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                    else:
                        img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    except Exception as e:
        # Fall through to PIL
        pass

    # Fallback to PIL if OpenCV failed
    if img_array is None:
        try:
            if resolved_path:
                pil_img = Image.open(resolved_path)
            else:
                pil_img = Image.open(io.BytesIO(raw_bytes))
            
            pil_img.load()  # Force reading to verify not corrupt
            if as_gray:
                pil_img = pil_img.convert("L")
            else:
                pil_img = pil_img.convert("RGB")
            img_array = np.array(pil_img)
        except Exception as err:
            raise ImageAcquisitionError(f"Failed to decode image: Corrupt, unreadable, or invalid image file. Detail: {err}")

    if img_array is None or img_array.size == 0:
        raise ImageAcquisitionError("Decoded image is empty or invalid.")

    # Validate dimensions
    h, w = img_array.shape[:2]
    if h > MAX_IMAGE_DIMENSION or w > MAX_IMAGE_DIMENSION:
        raise ImageAcquisitionError(
            f"Image dimensions ({w}x{h}) exceed maximum supported dimension ({MAX_IMAGE_DIMENSION}px)."
        )

    # Standardize to uint8 if float
    if img_array.dtype != np.uint8:
        if np.issubdtype(img_array.dtype, np.floating):
            # Normalize [0, 1] to [0, 255] if applicable
            if img_array.max() <= 1.0:
                img_array = (img_array * 255.0).clip(0, 255).astype(np.uint8)
            else:
                img_array = img_array.clip(0, 255).astype(np.uint8)
        else:
            # 16-bit or other integer formats
            img_array = cv2.normalize(img_array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Extract metadata
    meta = extract_metadata(
        img_array,
        filename=orig_filename or (Path(resolved_path).name if resolved_path else "memory_image"),
        file_size=file_size,
        source_path=resolved_path
    )

    return img_array, meta


def extract_metadata(
    image: np.ndarray,
    filename: Optional[str] = None,
    file_size: Optional[int] = None,
    source_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Extracts comprehensive dimensional, spectral, and statistical metadata from an image array.

    Args:
        image: NumPy array representing the image (2D or 3D).
        filename: Optional filename.
        file_size: Optional size in bytes.
        source_path: Optional file path.

    Returns:
        Dictionary containing metadata keys.
    """
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array.")

    ndim = image.ndim
    if ndim == 2:
        h, w = image.shape
        c = 1
        color_mode = "Grayscale"
    elif ndim == 3:
        h, w, c = image.shape
        color_mode = "RGB" if c == 3 else ("RGBA" if c == 4 else f"{c}-Channel")
    else:
        raise ValueError(f"Unsupported array dimension: {ndim}")

    aspect_ratio = round(w / h, 4) if h > 0 else 0.0
    mem_kb = round(image.nbytes / 1024.0, 2)
    file_kb = round(file_size / 1024.0, 2) if file_size is not None else None

    # Compute intensity statistics
    min_val = float(np.min(image))
    max_val = float(np.max(image))
    mean_val = round(float(np.mean(image)), 2)
    std_val = round(float(np.std(image)), 2)

    return {
        "filename": filename or "unknown",
        "source_path": source_path,
        "width": w,
        "height": h,
        "channels": c,
        "color_mode": color_mode,
        "aspect_ratio": aspect_ratio,
        "dtype": str(image.dtype),
        "bit_depth_per_channel": image.dtype.itemsize * 8,
        "min_intensity": min_val,
        "max_intensity": max_val,
        "mean_intensity": mean_val,
        "std_intensity": std_val,
        "memory_size_kb": mem_kb,
        "file_size_kb": file_kb,
        "total_pixels": h * w,
    }


def scan_dataset_inventory(raw_dir: Union[str, Path] = RAW_DATA_DIR) -> Dict[str, Any]:
    """
    Recursively scans the raw dataset directory, cataloging image counts,
    format distributions, file sizes, and dimensional summaries.

    Args:
        raw_dir: Root directory of raw dataset.

    Returns:
        Dictionary summarizing inventory findings.
    """
    target = Path(raw_dir)
    if not target.exists():
        return {
            "status": "NOT_FOUND",
            "directory": str(target.resolve()),
            "total_images": 0,
            "formats": {},
            "files": [],
            "message": f"Target directory does not exist: {target}"
        }

    all_files = sorted([p for p in target.rglob("*") if p.is_file()], key=lambda p: str(p.relative_to(target)))
    image_files = [p for p in all_files if p.suffix.lower() in ALLOWED_EXTENSIONS]

    format_counts: Dict[str, int] = {}
    class_counts: Dict[str, int] = {}
    file_records: List[Dict[str, Any]] = []
    total_bytes = 0

    for p in image_files:
        ext = p.suffix.lower()
        format_counts[ext] = format_counts.get(ext, 0) + 1
        rel = p.relative_to(target)
        rel_posix = rel.as_posix()
        cls_name = rel.parts[0] if len(rel.parts) > 1 else "root"
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        sz = p.stat().st_size
        total_bytes += sz
        file_records.append({
            "name": p.name,
            "class": cls_name,
            "relative_path": rel_posix,
            "extension": ext,
            "size_kb": round(sz / 1024.0, 2),
        })

    return {
        "status": "VERIFIED" if len(image_files) > 0 else "EMPTY",
        "directory": str(target.resolve()),
        "total_images": len(image_files),
        "non_image_files": len(all_files) - len(image_files),
        "formats": format_counts,
        "classes": class_counts,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "files": file_records,
        "message": f"Discovered {len(image_files)} image files." if image_files else "Directory exists but contains no valid image files."
    }
