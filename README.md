# AI-Based Intelligent Image Processing and Analysis System

[![Course: DSC4019](https://img.shields.io/badge/Course-DSC4019%20Digital%20Image%20Processing-blue.svg)](https://)
[![Program: M.Tech Data Science](https://img.shields.io/badge/Program-M.Tech%20Data%20Science-green.svg)](https://)
[![Tests: 8 Passing](https://img.shields.io/badge/Tests-8%20Passing%20(100%25)-success.svg)](https://)
[![Dataset: QBI Enhancement](https://img.shields.io/badge/Dataset-QBI%20Image%20Enhancement%20(Locked)-orange.svg)](https://www.kaggle.com/datasets/kmader/qbi-image-enhancement)
[![App: Streamlit](https://img.shields.io/badge/Interface-Streamlit-red.svg)](https://streamlit.io/)

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Candidate:** Anish Inamadar (M.Tech Data Science)  
**Assessment:** 20 Marks across 4 Compulsory Reviews (5 Marks each)  
**Target Submission Date:** 23 December 2026 | **Hard Deadline:** 24 December 2026  

---

## 1. Project Overview

The **AI-Based Intelligent Image Processing and Analysis System** is a unified, explainable digital image processing pipeline engineered for **Quantitative Bio-Imaging (QBI)** data. Biological and microscopic imaging frequently exhibits severe noise (Poisson-Gaussian), non-uniform illumination, and low contrast in subcellular structures. This project addresses these constraints through:

1. **Robust Acquisition & Ingestion:** Multi-format validation, corruption detection, bit-depth standardization, and automated dataset inventory scanning.
2. **Spatial Enhancement & Denoising:** Global Histogram Equalization vs. Contrast Limited Adaptive Histogram Equalization (CLAHE), combined with edge-preserving filtering (Gaussian, Median, Bilateral, Non-Local Means) and spatial sharpening (Laplacian, Unsharp Masking).
3. **Frequency-Domain Spectral Analysis:** Centered 2D-FFT magnitude/phase spectra, Butterworth/Gaussian Low-Pass/High-Pass filtering, and inverse spatial reconstruction (IDFT).
4. **Segmentation & Mathematical Morphology:** Otsu optimal thresholding, Sobel/Canny edge detection, structuring element morphology (erosion, dilation, opening, closing), and marker-controlled Watershed segmentation.
5. **Feature Characterization:** Statistical intensity moments (mean, variance, skewness, kurtosis, entropy), Gray-Level Co-occurrence Matrix (GLCM) texture features, and Hu Invariant Moments.
6. **Intelligent Quality Analytics:** Scoped bio-imaging degradation classification and objective image quality assessment (PSNR, SSIM, Tenengrad focus index, entropy) with zero test-set leakage.
7. **Interactive Streamlit Interface:** Integrated web application featuring side-by-side diagnostic visualizers, real-time parameter controls, and exportable data tables.

---

## 2. Locked Primary Dataset: QBI Image Enhancement

This project strictly utilizes the **QBI Image Enhancement** dataset:
- **Kaggle URL:** [https://www.kaggle.com/datasets/kmader/qbi-image-enhancement](https://www.kaggle.com/datasets/kmader/qbi-image-enhancement)
- **Author:** Kevin Mader (`kmader`)
- **Local Storage Path:** `data/raw/qbi_image_enhancement/` *(immutable, uncommitted)*
- **Dataset Card:** Documented in detail at [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)

### Dataset Acquisition Options:
- **Option A (Manual Web Download):**
  1. Download the archive from the [Kaggle URL](https://www.kaggle.com/datasets/kmader/qbi-image-enhancement).
  2. Extract the uncompressed image files directly into `data/raw/qbi_image_enhancement/`.
  3. Run the verification script: `python scripts/download_qbi_dataset.py`.
- **Option B (Kaggle CLI):**
  ```bash
  kaggle datasets download -d kmader/qbi-image-enhancement -p data/raw/qbi_image_enhancement/ --unzip
  ```

---

## 3. Repository Architecture

```
AI_Image_Processing_Project/
├── app.py                             # Single integrated Streamlit application
├── README.md                          # Comprehensive setup & project guide
├── PLAN.md                            # Master execution roadmap
├── TASKS.md                           # Real-time task tracker
├── requirements.txt                   # Tested Python dependencies
├── config.py                          # Global configuration, paths & constants
├── .gitignore                         # Strict exclusion for raw data and secrets
├── .env.example                       # Environment variables template
├── data/
│   ├── raw/qbi_image_enhancement/     # Immutable source images (uncommitted)
│   ├── processed/                     # Standardized / normalized image assets
│   └── experiments/                   # Controlled synthetic evaluation pairs
├── src/
│   ├── __init__.py
│   ├── acquisition.py                 # File validation, metadata, dataset inventory
│   ├── preprocessing.py               # Color spaces, resizing, dynamic range
│   ├── enhancement.py                 # CLAHE, spatial filtering, sharpening
│   ├── frequency_analysis.py          # 2D-FFT, frequency filters, IDFT
│   ├── segmentation.py                # Thresholding, Canny/Sobel, morphology
│   ├── feature_extraction.py          # Moments, GLCM texture, Hu moments
│   ├── intelligent_analytics.py       # Quality assessment & degradation classifier
│   ├── evaluation.py                  # PSNR, SSIM, Tenengrad focus, profiling
│   └── visualization.py               # Side-by-side comparisons, histograms
├── tests/
│   ├── __init__.py
│   └── test_acquisition.py            # Unit tests for loading and validation
├── outputs/                           # Generated figures, tables, and metrics
├── reports/
│   ├── weekly_reviews/                # 5-mark review packages & slide decks
│   ├── interim_report/                # Mid-term progress report (Review 2)
│   └── final_report/                  # Final academic report
├── docs/
│   ├── DATASET_CARD.md                # QBI dataset provenance & characteristics
│   ├── REQUIREMENTS_TRACEABILITY.md   # Faculty requirements mapping
│   ├── PROJECT_ARCHITECTURE.md        # Technical architecture & contracts
│   ├── EXPERIMENT_LOG.md              # Reproducible experiment records
│   ├── REVIEW_LOG.md                  # Compulsory review audit log
│   ├── VIVA_QUESTIONS.md              # Faculty viva preparation guide
│   └── DEMO_SCRIPT.md                 # 5-7 minute demonstration script
└── scripts/
    └── download_qbi_dataset.py        # Dataset verification & download helper
```

---

## 4. Setup and Installation

### Prerequisites
- Python 3.10 – 3.14
- Operating System: Windows / Linux / macOS

### Installation Steps
1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd DIP
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify dataset and environment:**
   ```bash
   python scripts/download_qbi_dataset.py
   ```

4. **Execute automated unit tests:**
   ```bash
   python -m pytest tests/ -v
   ```

5. **Launch the interactive Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   Open your browser at `http://localhost:8501`.

---

## 5. Compulsory Review Schedule (20 Marks)

| Review Milestone | Date | Marks | Core Scope & Deliverables |
| :--- | :--- | :--- | :--- |
| **Review 1** | **13 Nov 2026** | 5 | Proposal, QBI dataset card, repository architecture, acquisition engine, unit tests, review slides. |
| **Review 2** | **27 Nov 2026** | 5 | Core DIP: Spatial enhancement (CLAHE, Bilateral/NLM), 2D-FFT frequency analysis, interim report. |
| **Review 3** | **11 Dec 2026** | 5 | Segmentation, morphology, GLCM feature extraction, intelligent quality classifier, Streamlit beta. |
| **Review 4** | **18 Dec 2026** | 5 | Final evaluation on unseen QBI images, PSNR/SSIM benchmarks, runtime profiling, final report & viva prep. |
| **Final Submission**| **23 Dec 2026**| -- | Code frozen, clean reproduction verified, final backup (24 Dec is emergency buffer). |

---

## 6. Faculty Requirements Traceability

Full bidirectional mapping between faculty instructions, code modules, unit tests, and documentation is maintained in [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md).

---

## 7. Quality & Integrity Standards
- **Zero Fabrication:** All performance numbers, test logs, and timings are directly produced by code execution.
- **Data Protection:** Raw bio-imaging datasets remain read-only under `data/raw/` and are never committed to version control.
- **Reproducibility:** All synthetic degradation benchmarks and classifier splits enforce fixed random seeds (`seed=42`).
