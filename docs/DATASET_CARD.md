# Dataset Card: Bone Fracture Dataset - Tibia and Fibula

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Date of Record:** 2 December 2026  
**Status:** Verified & Extracted Locally (`2,127` PNG Radiographs)

---

## 1. Dataset Provenance & Overview

- **Dataset Title:** Bone Fracture Dataset - Tibia and Fibula
- **Source / Assignment:** Faculty-Assigned Clinical Orthopedic X-Ray Archive (`Bone Facture Dataset - Tiba and Fibula.zip`)
- **Domain:** Orthopedic Medical Imaging — Lower-Limb Radiographs (Tibia & Fibula)
- **File Format:** 100% PNG (`.png`) across `fracture` and `normal` directories, plus `bone.txt` count manifest
- **Total Images:** **2,127 radiographs** (~349.52 MB uncompressed)
  - **`fracture` class:** **2,000 PNGs** (3-channel RGB PNGs; 1,660 at $224 \times 224$ px and 340 at $700 \times 700$ px)
  - **`normal` class:** **127 PNGs** (1-channel 8-bit Grayscale `L` PNGs; high-resolution clinical radiographs ranging from $1352 \times 803$ px up to $4248 \times 4909$ px)
- **Primary Use Case in DSC4019:** Evaluating classical and advanced digital image processing pipelines (standardization, contrast enhancement/CLAHE, spatial/frequency denoising, cortical bone edge detection, morphology, GLCM trabecular texture, and imbalanced classification baselines).

---

## 2. Ingestion & Storage Architecture

```
s:\CODE\DIP\
└── data/
    ├── raw/
    │   └── bone_fracture_tibia_fibula/   <-- Immutable source X-rays (read-only, Git ignored)
    │       ├── fracture/                 <-- 2,000 PNGs
    │       ├── normal/                   <-- 127 PNGs
    │       └── bone.txt                  <-- Directory count manifest
    ├── processed/                        <-- Standardized, color-converted, resized assets
    └── experiments/                      <-- Controlled benchmark pairs (seed=42)
```

### Reproducible Ingestion Rules:
1. **Source Immutability:** Files in `data/raw/bone_fracture_tibia_fibula/` are strictly read-only.
2. **Version Control Exclusion:** Raw images are excluded from Git commits via `.gitignore`.
3. **Automated Verification:** `src/acquisition.py:scan_dataset_inventory()` and `scripts/verify_dataset.py` recursively inspect both class folders and report counts, sizes, and extensions.
4. **High-Resolution Guardrail:** `MAX_IMAGE_DIMENSION` in `config.py` is set to `8192` px so that large clinical normal radiographs (up to `4248 x 4909` px) ingest cleanly without rejection.

---

## 3. Observed Dataset Characteristics & DIP Challenges

Auditing all 2,127 images revealed critical real-world DIP challenges:
1. **Cross-Class Channel & Resolution Mismatch:** `fracture` PNGs are 3-channel RGB (`224x224` or `700x700`), whereas `normal` PNGs are 1-channel Grayscale (`L`, up to `4248x4909`). Week 01 preprocessing (`convert_color_space` and `resize_image` with aspect-ratio preservation) is essential to unify both classes without distorting bone geometry.
2. **Severe Class Imbalance (15.75 : 1):** With `2,000` fracture vs. `127` normal radiographs, any downstream classifier (Week 05) must use patient/image-level stratified splitting, balanced class weights, and macro-F1 / PR-AUC reporting rather than raw accuracy alone.
3. **Quantum X-Ray Noise & Variable Exposure:** Radiographs vary in dark-background exposure and soft-tissue scatter, motivating local contrast enhancement (CLAHE) and edge-preserving denoising (Week 02) to highlight hairline cortical fractures without blurring fracture gaps.

---

## 4. Evaluation Strategy & Data Splits

- **Full-Reference Benchmarks (PSNR / SSIM):** Generated from clean high-resolution radiographs subjected to controlled synthetic noise/blur (`seed=42`) with explicit disclosure.
- **No-Reference Metrics:** Tenengrad focus measure, Shannon entropy, and contrast span on raw original X-rays.
- **Zero-Leakage Splits:** Stratified split (70% Train / 15% Validation / 15% Test) performed strictly at the original radiograph level *before* any augmentation or feature extraction.
