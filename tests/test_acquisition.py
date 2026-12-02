"""
Unit tests for Image Acquisition and Validation.
Course: DSC4019 - Digital Image Processing
"""

import io
import tempfile
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import pytest

from src.acquisition import (
    load_image,
    validate_image_file,
    extract_metadata,
    scan_dataset_inventory,
    ImageAcquisitionError
)


@pytest.fixture
def sample_rgb_image():
    """Generates a synthetic 100x120 RGB uint8 test image."""
    arr = np.zeros((100, 120, 3), dtype=np.uint8)
    arr[:50, :60, 0] = 255  # Red quadrant
    arr[:50, 60:, 1] = 200  # Green quadrant
    arr[50:, :60, 2] = 150  # Blue quadrant
    arr[50:, 60:, :] = 100  # Gray quadrant
    return arr


@pytest.fixture
def sample_gray_image():
    """Generates a synthetic 80x90 Grayscale uint8 test image."""
    return np.linspace(0, 255, 80 * 90, dtype=np.uint8).reshape((80, 90))


def test_load_valid_rgb_image(sample_rgb_image, tmp_path):
    """Verifies that a valid RGB image file is decoded and metadata extracted correctly."""
    img_path = tmp_path / "test_rgb.png"
    # Save as BGR for OpenCV
    cv2.imwrite(str(img_path), cv2.cvtColor(sample_rgb_image, cv2.COLOR_RGB2BGR))

    loaded_img, meta = load_image(img_path)

    assert isinstance(loaded_img, np.ndarray)
    assert loaded_img.shape == (100, 120, 3)
    assert loaded_img.dtype == np.uint8
    assert meta["width"] == 120
    assert meta["height"] == 100
    assert meta["channels"] == 3
    assert meta["color_mode"] == "RGB"
    assert meta["aspect_ratio"] == 1.2
    assert meta["min_intensity"] >= 0
    assert meta["max_intensity"] <= 255


def test_load_valid_grayscale_image(sample_gray_image, tmp_path):
    """Verifies single-channel grayscale loading."""
    img_path = tmp_path / "test_gray.png"
    cv2.imwrite(str(img_path), sample_gray_image)

    loaded_img, meta = load_image(img_path, as_gray=True)

    assert loaded_img.ndim == 2
    assert loaded_img.shape == (80, 90)
    assert meta["channels"] == 1
    assert meta["color_mode"] == "Grayscale"
    assert meta["min_intensity"] == 0
    assert meta["max_intensity"] == 255


def test_load_as_gray_flag(sample_rgb_image, tmp_path):
    """Verifies that setting as_gray=True on an RGB file produces a 2D grayscale array."""
    img_path = tmp_path / "test_rgb_to_gray.jpg"
    cv2.imwrite(str(img_path), cv2.cvtColor(sample_rgb_image, cv2.COLOR_RGB2BGR))

    loaded_img, meta = load_image(img_path, as_gray=True)
    assert loaded_img.ndim == 2
    assert meta["channels"] == 1
    assert meta["color_mode"] == "Grayscale"


def test_load_from_bytes(sample_rgb_image):
    """Simulates loading from an in-memory byte buffer (e.g. Streamlit UploadedFile)."""
    pil_img = Image.fromarray(sample_rgb_image)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    loaded_img, meta = load_image(raw_bytes, filename="buffer.png")
    assert loaded_img.shape == (100, 120, 3)
    assert meta["filename"] == "buffer.png"
    assert meta["channels"] == 3


def test_invalid_extension_rejection(tmp_path):
    """Verifies that non-image file extensions are rejected."""
    bad_file = tmp_path / "script.sh"
    bad_file.write_text("echo 'not an image'")

    is_valid, msg = validate_image_file(bad_file)
    assert is_valid is False
    assert "Unsupported file extension" in msg

    with pytest.raises(ImageAcquisitionError):
        load_image(bad_file)


def test_corrupt_file_handling(tmp_path):
    """Verifies that corrupted image bytes raise an ImageAcquisitionError gracefully."""
    corrupt_file = tmp_path / "corrupt.png"
    # Write corrupt header/payload
    corrupt_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"random_corrupt_data" * 20)

    with pytest.raises(ImageAcquisitionError) as exc_info:
        load_image(corrupt_file)
    assert "corrupt" in str(exc_info.value).lower() or "decode" in str(exc_info.value).lower()


def test_empty_file_rejection(tmp_path):
    """Verifies that 0-byte files fail validation."""
    empty_file = tmp_path / "empty.png"
    empty_file.touch()

    is_valid, msg = validate_image_file(empty_file)
    assert is_valid is False
    assert "empty" in msg.lower()


def test_dataset_inventory_scanner(tmp_path):
    """Tests the dataset inventory scanning function across formats."""
    # Test on empty directory
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    res_empty = scan_dataset_inventory(empty_dir)
    assert res_empty["status"] == "EMPTY"
    assert res_empty["total_images"] == 0

    # Populate with synthetic images
    pop_dir = tmp_path / "bone_xray_mock"
    pop_dir.mkdir()
    sub_dir = pop_dir / "fracture"
    sub_dir.mkdir()

    img1 = np.ones((50, 50, 3), dtype=np.uint8) * 128
    cv2.imwrite(str(pop_dir / "img1.png"), img1)
    cv2.imwrite(str(sub_dir / "img2.jpg"), img1)
    (pop_dir / "notes.txt").write_text("metadata note")

    res_pop = scan_dataset_inventory(pop_dir)
    assert res_pop["status"] == "VERIFIED"
    assert res_pop["total_images"] == 2
    assert res_pop["non_image_files"] == 1
    assert ".png" in res_pop["formats"]
    assert ".jpg" in res_pop["formats"]
    assert res_pop["classes"].get("fracture") == 1
