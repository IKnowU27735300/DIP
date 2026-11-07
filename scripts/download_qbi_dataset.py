"""
Safe QBI Dataset Ingestion & Verification Helper
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Dataset: QBI Image Enhancement (kmader/qbi-image-enhancement)
URL: https://www.kaggle.com/datasets/kmader/qbi-image-enhancement

This script verifies if the QBI Image Enhancement dataset is present in
data/raw/qbi_image_enhancement/. If absent, it provides clear, safe instructions
for manual or API download without storing secrets in the repository.
"""

import sys
import os
import zipfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW_DATA_DIR, DATASET_METADATA, ALLOWED_EXTENSIONS

def check_dataset_status():
    print("=" * 70)
    print("DSC4019 - Primary Dataset Verification (Locked: QBI Image Enhancement)")
    print("=" * 70)
    print(f"Target Directory: {RAW_DATA_DIR}")
    print(f"Dataset Title:    {DATASET_METADATA['name']}")
    print(f"Dataset Owner:    {DATASET_METADATA['owner']}")
    print(f"Kaggle URL:       {DATASET_METADATA['url']}")
    print("-" * 70)

    if not RAW_DATA_DIR.exists():
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check for zip archives or extracted images
    zip_files = list(RAW_DATA_DIR.glob("*.zip"))
    image_files = [
        f for f in RAW_DATA_DIR.rglob("*")
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
    ]

    if zip_files and not image_files:
        print(f"Found archive(s): {[z.name for z in zip_files]}")
        print("Extracting archive...")
        for z in zip_files:
            try:
                with zipfile.ZipFile(z, 'r') as zip_ref:
                    zip_ref.extractall(RAW_DATA_DIR)
                print(f"Successfully extracted {z.name}")
            except Exception as e:
                print(f"Error extracting {z.name}: {e}")
        # Re-check image files
        image_files = [
            f for f in RAW_DATA_DIR.rglob("*")
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
        ]

    if image_files:
        print(f"STATUS: VERIFIED. Found {len(image_files)} image files in {RAW_DATA_DIR}.")
        # Print sample of discovered files
        print("\nSample discovered files:")
        for img in image_files[:5]:
            print(f"  - {img.relative_to(RAW_DATA_DIR)}")
        if len(image_files) > 5:
            print(f"  ... and {len(image_files) - 5} more files.")
        return True
    else:
        print("STATUS: DATASET NOT FOUND in data/raw/qbi_image_enhancement/")
        print("\n--- INSTRUCTIONS FOR ACQUIRING THE QBI DATASET ---")
        print("Option A (Manual Download - Recommended):")
        print(f"  1. Visit: {DATASET_METADATA['url']}")
        print("  2. Click 'Download' (creates an archive such as 'archive.zip' or 'qbi-image-enhancement.zip').")
        print(f"  3. Extract the archive contents into:")
        print(f"     {RAW_DATA_DIR.resolve()}")
        print("\nOption B (Kaggle CLI - Requires Kaggle API token):")
        print("  1. Place your kaggle.json in ~/.kaggle/ (or set KAGGLE_USERNAME and KAGGLE_KEY).")
        print("  2. Run:")
        print(f"     kaggle datasets download -d {DATASET_METADATA['kaggle_slug']} -p data/raw/qbi_image_enhancement/ --unzip")
        print("=" * 70)
        return False

if __name__ == "__main__":
    check_dataset_status()
