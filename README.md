# AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)

[![Course: DSC4019](https://img.shields.io/badge/Course-DSC4019%20Digital%20Image%20Processing-blue.svg)](https://)
[![Program: M.Tech Data Science](https://img.shields.io/badge/Program-M.Tech%20Data%20Science-green.svg)](https://)
[![Tests: Passing](https://img.shields.io/badge/Tests-Week%2001%20100%25%20Passing-success.svg)](https://)
[![Dataset: Tibia & Fibula Bone Fracture](https://img.shields.io/badge/Dataset-Bone%20Fracture%20(Tibia%20%26%20Fibula)-orange.svg)](https://)
[![App: Flask + Streamlit + Docker](https://img.shields.io/badge/Interface-Web%20%2B%20Streamlit%20%2B%20Docker-red.svg)](https://streamlit.io/)

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Candidate:** Anish Inamadar (M.Tech Data Science)  
**Assessment:** 20 Marks across 4 Compulsory Reviews (5 Marks each)  
**Target Submission Date:** 22 December 2026  

---

## 1. Project Overview

The **AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)** is a unified, explainable digital image processing pipeline engineered for **Orthopedic Medical X-Ray Radiographs** (**Bone Fracture Dataset – Tibia and Fibula**). Lower-limb X-ray radiographs frequently exhibit varying exposure levels, quantum X-ray noise, soft-tissue scatter, and wide dimensional/channel heterogeneity (`fracture` images stored as `224x224` / `700x700` RGB PNGs vs. high-resolution clinical `normal` radiographs up to `4248x4909` Grayscale PNGs). This project addresses these constraints through:

1. **Robust Acquisition & Ingestion (Week 01 Active):** Multi-format validation, corruption detection, up-to-8192px dimension support, and class-aware dataset inventory scanning (`fracture` vs. `normal`).
2. **Color Spaces & Preprocessing (Week 01 Active):** Standardized conversions (`RGB <-> Grayscale`, `HSV`, `LAB`, `YCrCb`), constituent channel decomposition, aspect-ratio preserving resizing, and dynamic range normalization.
3. **Spatial Enhancement & Denoising (Week 02+):** Global Histogram Equalization vs. CLAHE, combined with edge-preserving filtering and spatial sharpening.
4. **Frequency-Domain Spectral Analysis (Week 03+):** Centered 2D-FFT magnitude/phase spectra, Butterworth/Gaussian filters, IDFT reconstruction, and 2D Haar DWT.
5. **Segmentation & Mathematical Morphology (Week 04+):** Otsu thresholding, Sobel/Canny bone edge detection, structuring element morphology, and Watershed segmentation.
6. **Feature Characterization & Intelligent Analytics (Week 05+):** Statistical intensity moments, GLCM trabecular texture features, Hu moments, and a scoped fracture/quality classifier baseline.
7. **Unified Web & Docker Interface:** Both an HTML/CSS/JS frontend (`server.py`, port `5000`) and a Streamlit dashboard (`app.py`, port `8501`), packaged for single-container Docker deployment.

---

## 2. Locked Primary Dataset: Bone Fracture Dataset - Tibia and Fibula

This project utilizes the faculty-assigned **Bone Fracture Dataset - Tibia and Fibula**:
- **Source Archive:** `data/Bone Facture Dataset - Tiba and Fibula.zip`
- **Local Storage Path:** `data/raw/bone_fracture_tibia_fibula/` *(immutable, uncommitted)*
- **Dataset Composition:** **2,127 PNG radiographs** across 2 classes:
  - **`fracture/`**: 2,000 radiographs (RGB PNG, resolutions `224x224` and `700x700` px)
  - **`normal/`**: 127 high-resolution radiographs (1-channel Grayscale `L` PNG, up to `4248x4909` px)
- **Dataset Card:** Documented in detail at [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)

### Dataset Verification & Setup:
- Place `Bone Facture Dataset - Tiba and Fibula.zip` in `data/` (or extract into `data/raw/bone_fracture_tibia_fibula/`).
- Run the verification script:
  ```bash
  python scripts/verify_dataset.py
  ```

---

## 3. Repository Architecture

```
DIP/
├── app.py                             # Streamlit application (Week 01 Active)
├── server.py                          # Unified Flask backend + static frontend server
├── frontend/                          # HTML/CSS/JS web frontend
├── Dockerfile                         # Single-image container merging backend & frontend
├── docker-compose.yml                 # Local container orchestration
├── config.py                          # Global configuration, paths & dataset metadata
├── data/
│   ├── raw/bone_fracture_tibia_fibula/ # Immutable X-rays (fracture/ + normal/, uncommitted)
│   ├── processed/                     # Standardized / normalized image assets
│   └── experiments/                   # Controlled synthetic evaluation pairs
├── src/
│   ├── acquisition.py                 # File validation, metadata, class-aware inventory
│   ├── preprocessing.py               # Color spaces, channel decomposition, resizing, norm
│   ├── enhancement.py                 # CLAHE, spatial filtering, sharpening (Week 02)
│   ├── frequency_analysis.py          # 2D-FFT, frequency filters, DWT (Week 03)
│   └── visualization.py               # Side-by-side comparisons, histograms
├── tests/
│   ├── test_acquisition.py            # Unit tests for loading, validation & inventory
│   └── test_preprocessing.py          # Unit tests for color spaces, resizing & channels
├── docs/                              # Dataset card, architecture, traceability, viva guide
├── reports/                           # Week-wise simple progress reports & review packs
└── scripts/
    └── verify_dataset.py              # Dataset extraction & verification helper
```

---

## 4. Setup and Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Verify dataset:**
   ```bash
   python scripts/verify_dataset.py
   ```
3. **Run Week 01 unit tests:**
   ```bash
   python -m pytest tests/test_acquisition.py tests/test_preprocessing.py -v
   ```
4. **Launch HTML/CSS/JS Web App:**
   ```bash
   python server.py
   ```
   Open `http://localhost:5000`.
5. **Or Launch Streamlit App:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501`.
6. **Or Run via Docker:**
   ```bash
   docker compose up --build
   ```
