# AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)

[![Course: DSC4019](https://img.shields.io/badge/Course-DSC4019%20Digital%20Image%20Processing-blue.svg)](https://)
[![Program: M.Tech Data Science](https://img.shields.io/badge/Program-M.Tech%20Data%20Science-green.svg)](https://)
[![Tests: 48 Passing](https://img.shields.io/badge/Tests-48%2F48%20Passing-success.svg)](https://)
[![Dataset: Tibia & Fibula Bone Fracture](https://img.shields.io/badge/Dataset-Bone%20Fracture%20(Tibia%20%26%20Fibula)-orange.svg)](https://)
[![Vercel: Container Live](https://img.shields.io/badge/Vercel-Container%20Deployed-000000.svg)](https://orthoscan-dip.vercel.app)

**Live Deployment:** https://orthoscan-dip.vercel.app  
**Course:** DSC4019 – Digital Image Processing Mini Project  
**Candidate:** Anish Inamadar (M.Tech Data Science)  
**Target Submission Date:** 22 December 2026  

---

## 1. Project Overview

**OrthoScan AI** is an end-to-end Intelligent Image Processing & Medical Imaging workbench engineered for **Orthopedic X-Ray Radiographs** (**Bone Fracture Dataset – Tibia and Fibula**). It merges an interactive HTML/CSS/JS frontend with a Python Flask + OpenCV/scikit-image/scikit-learn backend inside a single OCI container:

1. **Image Data Cleaning Studio ([src/preprocessing.py](src/preprocessing.py)):** Configurable multi-stage cleaning pipeline (dark scanner border trimming, percentile outlier clipping `[P1–P99]`, 3×3 salt-and-pepper despeckling, Bilateral/Median/Gaussian/NLM noise reduction, grayscale luminance standardization, and `[0, 255]` dynamic range normalization) with stage-by-stage audit metrics.
2. **10 Interactive Image Enhancement Types ([src/enhancement.py](src/enhancement.py)):** CLAHE, Global Histogram Equalization, Percentile Contrast Stretching, Power-Law Gamma Correction, Logarithmic Transform, Image Negative, Linear Brightness/Contrast, Spatial Denoising Filters, High-Boost Unsharp Masking, and 2nd-Order Laplacian Sharpening — with pixel-aligned split-curtain and side-by-side comparison, 256-bin histograms, and PSNR/SSIM/Tenengrad readouts.
3. **Acquisition & Color Preprocessing ([src/acquisition.py](src/acquisition.py), [src/preprocessing.py](src/preprocessing.py)):** Multi-format validation (`.png`, `.jpg`, `.tif`, `.bmp`, up to `8192 px` / `50 MB`), `RGB ↔ Gray / HSV / LAB / YCrCb` conversions, channel decomposition, and aspect-ratio preserving resizing.
4. **Frequency & Wavelet Analysis ([src/frequency_analysis.py](src/frequency_analysis.py)):** 2D-FFT spectrum analysis, Ideal/Butterworth/Gaussian filtering, IDFT reconstruction, Gibbs ringing benchmarks, and 2D Haar Discrete Wavelet Transform (`LL`, `LH`, `HL`, `HH`).
5. **Segmentation & Morphology ([src/segmentation.py](src/segmentation.py)):** Otsu optimal & Adaptive Gaussian thresholding, Sobel/Scharr/Canny edge detection, morphological operations, and marker-controlled Watershed segmentation.
6. **Feature Extraction, ML Analytics & Benchmarking ([src/feature_extraction.py](src/feature_extraction.py), [src/intelligent_analytics.py](src/intelligent_analytics.py), [src/evaluation.py](src/evaluation.py)):** Statistical moments, GLCM Haralick textures, 7 Hu Invariant Moments, zero-leakage Random Forest degradation/screening models, PSNR/SSIM, No-Reference Tenengrad focus, and 11-stage latency profiling.

---

## 2. Dataset & Git LFS Storage

- **Primary Archive (Git LFS):** `data/Bone Facture Dataset - Tiba and Fibula.zip` (`2,127` PNG radiographs: `2,000 fracture` RGB + `127 normal` high-res Grayscale up to `4248x4909` px)
- **Container Sample Pack:** `data/samples/` (`6` lightweight PNGs bundled for cloud container preview)
- **Reference Sheet & Notebook:** `DSC4019_Mini_Project_and_Datasets.xlsx`, `DSC4019_Image_Enhancement.ipynb`

---

## 3. Repository Structure

```text
DIP/
├── app.py                               # Streamlit analytical dashboard (port 8501)
├── server.py                            # Unified Flask REST API + static frontend server
├── frontend/                            # HTML/CSS/JS studio (with Browser Canvas fallback)
├── Dockerfile                           # Local/cloud Docker image (port 5000)
├── Dockerfile.vercel                    # Vercel OCI Container image (port 80)
├── docker-compose.yml                   # Local container orchestration
├── config.py                            # Paths, validation limits & metadata
├── src/                                 # Core DIP & ML modules (W1–W7)
├── tests/                               # Pytest suite (48 unit tests)
├── outputs/models/                      # Pretrained Random Forest & baseline bundles
├── data/
│   ├── Bone Facture Dataset - Tiba and Fibula.zip  # Full dataset (Git LFS)
│   └── samples/                         # Lightweight cloud sample X-rays
└── reports/
    ├── Week 1.pdf ... Week 7.pdf        # Weekly progress reports (PDF)
    └── final_report/FINAL_PROJECT_REPORT.md
```

---

## 4. Quick Start & Deployment

1. **Install & Run Unit Tests (`48 tests`):**
   ```bash
   pip install -r requirements.txt
   python -m pytest tests/ -v
   ```
2. **Run Unified Web App Locally:**
   ```bash
   python server.py          # http://localhost:5000
   ```
3. **Run Streamlit Dashboard:**
   ```bash
   streamlit run app.py      # http://localhost:8501
   ```
4. **Run Locally via Docker:**
   ```bash
   docker compose up --build
   ```
5. **Deploy Merged Container to Vercel:**
   ```bash
   vercel deploy --project orthoscan-dip --prod --yes
   ```
