"""
Configuration module for the AI-Based Intelligent Image Processing and Analysis System.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "qbi_image_enhancement"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXPERIMENTS_DATA_DIR = DATA_DIR / "experiments"

OUTPUT_DIR = BASE_DIR / "outputs"
ENHANCED_DIR = OUTPUT_DIR / "enhanced_images"
SEGMENTED_DIR = OUTPUT_DIR / "segmented_images"
FREQUENCY_DIR = OUTPUT_DIR / "frequency_visualizations"
FEATURE_TABLES_DIR = OUTPUT_DIR / "feature_tables"
EVALUATION_RESULTS_DIR = OUTPUT_DIR / "evaluation_results"
CHARTS_DIR = OUTPUT_DIR / "charts"

REPORTS_DIR = BASE_DIR / "reports"
DOCS_DIR = BASE_DIR / "docs"

# Reproducibility settings
RANDOM_SEED = 42

# Allowed file formats and validation constraints
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB limit
MAX_IMAGE_DIMENSION = 4096  # Max width or height

# Dataset details (Locked to QBI Image Enhancement)
DATASET_METADATA = {
    "name": "QBI Image Enhancement",
    "owner": "kmader",
    "kaggle_slug": "kmader/qbi-image-enhancement",
    "url": "https://www.kaggle.com/datasets/kmader/qbi-image-enhancement",
    "domain": "Biomedical / Quantitative Bio-Imaging Enhancement & Restoration",
}

# Ensure all essential output directories exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    EXPERIMENTS_DATA_DIR,
    ENHANCED_DIR,
    SEGMENTED_DIR,
    FREQUENCY_DIR,
    FEATURE_TABLES_DIR,
    EVALUATION_RESULTS_DIR,
    CHARTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
