# Dataset Card: QBI Image Enhancement

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Date of Record:** 7 November 2026  
**Status:** Ingestion Pipeline Configured (Awaiting local uncompressed download)  

---

## 1. Dataset Provenance & Overview

- **Dataset Title:** QBI Image Enhancement
- **Kaggle Slug:** `kmader/qbi-image-enhancement`
- **Owner / Author:** Kevin Mader (`kmader`)
- **Dataset URL:** [https://www.kaggle.com/datasets/kmader/qbi-image-enhancement](https://www.kaggle.com/datasets/kmader/qbi-image-enhancement)
- **Domain:** Quantitative Bio-Imaging (QBI), Microscopy, and Bio-Medical Imaging
- **Access / Ingestion Date:** 7 November 2026
- **License:** Open Access / Creative Commons / Public Domain (as specified on Kaggle)
- **Primary Use Case in DSC4019:** Evaluating classical and advanced digital image processing algorithms (contrast enhancement, adaptive equalization, spatial denoising, frequency filtering, segmentation, and feature characterization) on quantitative bio-imaging data.

---

## 2. Ingestion & Storage Architecture

```
s:\CODE\DIP\
└── data/
    ├── raw/
    │   └── qbi_image_enhancement/    <-- Immutable source images (read-only, Git ignored)
    ├── processed/                    <-- Standardized, color-converted, resized assets
    └── experiments/                  <-- Synthetic degradation benchmark pairs (seed=42)
```

### Reproducible Ingestion Rules:
1. **Source Immutability:** Files placed in `data/raw/qbi_image_enhancement/` are treated as strictly read-only. No script modifies or overwrites raw data in place.
2. **Version Control Exclusion:** Raw images are strictly excluded from Git commits via `.gitignore`.
3. **Automated Verification:** The project provides an automated scan utility (`src/acquisition.py:scan_dataset_inventory()`) and verification script (`scripts/download_qbi_dataset.py`) to catalog file counts, file formats, dimension distributions, and byte sizes.

---

## 3. Dataset Characteristics & Bio-Imaging Properties

Bio-imaging data presents unique digital image processing challenges that make it an ideal testbed for DSC4019:
- **Uneven Illumination / Autofluorescence:** Low dynamic range in regions of interest coupled with bright background autofluorescence requires localized contrast adjustment (CLAHE) rather than standard global histogram equalization.
- **Poisson & Gaussian Noise:** Photomultiplier detector noise and low-photon microscopy imaging introduce Poisson-Gaussian mixed noise, requiring edge-preserving smoothing (Bilateral and Non-Local Means).
- **Complex Textures & Fine Boundaries:** Cellular structures and fibrous textures require multi-directional Gray-Level Co-occurrence Matrix (GLCM) analysis and spatial frequency filtering (Butterworth/Gaussian band-pass).

---

## 4. Evaluation Strategy & Data Splits

### A. Paired Reference Benchmark (Full-Reference Evaluation):
- Real bio-imaging datasets often do not provide paired "noise-free" ground truth for every acquisition.
- To enable rigorous full-reference evaluation (**PSNR** and **SSIM**), representative high-quality QBI images will serve as clean references, and controlled synthetic degradations (Gaussian additive noise $\sigma \in [10, 50]$, Poisson photon noise, Gaussian blur with varying kernel sizes, and contrast reduction) will be generated with a fixed seed (`seed=42`).
- **Transparency Statement:** All synthetic degradation pairs will be strictly and explicitly labeled in all tables, plots, and reports to uphold academic integrity.

### B. Real Degradation Assessment (No-Reference Evaluation):
- On un-augmented raw QBI images, objective no-reference quality metrics will be computed:
  - **Tenengrad Focus Measure:** Gradient-based sharpness index.
  - **Spatial Frequency Sharpness Index:** High-frequency energy proportion.
  - **Information Entropy:** Measuring information content across intensity bins.
  - **Contrast & Dynamic Range Span:** Measuring standard deviation and dynamic range coverage.

### C. Partitioning & Leakage Prevention:
- Any feature extraction or machine-learning-based classification (e.g., degradation severity classification) will be split at the **original image level** (70% Train, 15% Validation, 15% Test) *prior* to any augmentation or degradation generation, preventing data leakage.

---

## 5. Download & Ingestion Instructions

### Option 1: Manual Web Ingestion (Recommended)
1. Navigate to: `https://www.kaggle.com/datasets/kmader/qbi-image-enhancement`
2. Download the archive.
3. Extract archive contents into `s:\CODE\DIP\data\raw\qbi_image_enhancement\`.
4. Run `python scripts/download_qbi_dataset.py` to confirm verification.

### Option 2: Automated Kaggle CLI
1. Configure `~/.kaggle/kaggle.json` with your Kaggle API key.
2. Execute:
   ```bash
   kaggle datasets download -d kmader/qbi-image-enhancement -p data/raw/qbi_image_enhancement/ --unzip
   ```
