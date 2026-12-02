"""
Bone Fracture Dataset (Tibia & Fibula) Verification & Extraction Helper
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Dataset: Bone Fracture Dataset - Tibia and Fibula
Classes: fracture (2,000 PNGs), normal (127 PNGs)

Verifies if the Bone Fracture dataset is extracted under data/raw/bone_fracture_tibia_fibula/.
If an archive (.zip) exists in data/, extracts it cleanly into the expected folders.
"""

import sys
import zipfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, RAW_DATA_DIR, DATASET_METADATA, ALLOWED_EXTENSIONS
from src.acquisition import scan_dataset_inventory


def extract_if_needed() -> bool:
    zip_candidates = list(DATA_DIR.glob("*.zip"))
    if not zip_candidates:
        return False

    zip_path = zip_candidates[0]
    print(f"Found archive: {zip_path.name}. Extracting into {RAW_DATA_DIR}...")
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            parts = p.parts
            if "Dataset" in parts:
                idx = parts.index("Dataset")
                rel = Path(*parts[idx + 1 :])
            else:
                rel = Path(p.name)
            out = RAW_DATA_DIR / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(info.filename))
    return True


def check_dataset_status():
    print("=" * 70)
    print("DSC4019 - Primary Dataset Verification (Bone Fracture - Tibia & Fibula)")
    print("=" * 70)
    print(f"Target Directory: {RAW_DATA_DIR}")
    print(f"Dataset Title:    {DATASET_METADATA['name']}")
    print(f"Domain:           {DATASET_METADATA['domain']}")
    print("-" * 70)

    inv = scan_dataset_inventory(RAW_DATA_DIR)
    if inv["total_images"] == 0:
        extracted = extract_if_needed()
        if extracted:
            inv = scan_dataset_inventory(RAW_DATA_DIR)

    if inv["total_images"] > 0:
        print(f"STATUS: VERIFIED. Found {inv['total_images']} radiograph images ({inv['total_size_mb']} MB).")
        print(f"Classes: {inv.get('classes', {})}")
        print(f"Formats: {inv.get('formats', {})}")
        print("\nSample discovered files:")
        for item in inv["files"][:5]:
            print(f"  - {item['relative_path']} ({item['size_kb']} KB)")
        return True
    else:
        print("STATUS: DATASET NOT FOUND in data/raw/bone_fracture_tibia_fibula/")
        print(f"Place extracted 'fracture/' and 'normal/' folders or the dataset zip in {DATA_DIR}.")
        return False


if __name__ == "__main__":
    check_dataset_status()
