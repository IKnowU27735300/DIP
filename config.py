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
RAW_DATA_DIR = DATA_DIR / "raw" / "bone_fracture_tibia_fibula"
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
MAX_IMAGE_DIMENSION = 8192  # Supports high-res clinical radiographs (up to 4248x4909 px)

# Dataset details (Locked to Bone Fracture Dataset - Tibia and Fibula)
DATASET_METADATA = {
    "name": "Bone Fracture Dataset - Tibia and Fibula",
    "owner": "Faculty-Assigned Orthopedic Radiograph Repository",
    "kaggle_slug": "bone-fracture-tibia-fibula",
    "url": "Local Archive: data/Bone Facture Dataset - Tiba and Fibula.zip",
    "domain": "Orthopedic Medical Imaging / Tibia & Fibula Bone Fracture X-Ray Analysis",
    "classes": {"fracture": 2000, "normal": 127},
}

# Ensure all essential output directories exist (ignore safely on read-only paths)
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
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
