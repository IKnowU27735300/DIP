# Review 1 — Project Proposal & Dataset Plan

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Project Title:** AI-Based Intelligent Image Processing and Analysis System  
**Scheduled Review Date:** 13 November 2026 | **Assessment Weightage:** 5 Marks  
**Primary Dataset (Locked):** Bone Fracture Dataset - Tibia and Fibula (`2,000 fracture` + `127 normal` PNG X-Rays)  

---

## 1. Problem Statement

Orthopedic X-ray imaging of the lower limb (tibia and fibula) frequently suffers from clinical acquisition constraints:
1. Quantum X-ray mottle and soft-tissue scatter that obscure fine hairline cortical bone fractures.
2. Wide dynamic range variation and uneven radiographic exposure between dense cortical bone and dark air backgrounds.
3. Heterogeneous image formats across classes (`fracture` images at `224x224`/`700x700` RGB vs. `normal` clinical X-rays up to `4248x4909` Grayscale).

Standard off-the-shelf image enhancement techniques (such as global histogram equalization) fail in this domain because they dramatically over-brighten dark air backgrounds, amplify quantum noise, and wash out subtle fracture lines. This project designs, develops, and evaluates an **AI-Based Intelligent Image Processing and Analysis System**—a unified, explainable digital image processing software suite engineered to ingest, standardize, restore, analyze in spatial and frequency domains, segment, extract multi-scale trabecular features, and quantitatively assess **Tibia & Fibula Bone Fracture Radiographs**.

---

## 2. Project Objectives

1. **Robust Acquisition & Ingestion:** Develop an ingestion pipeline with strict validation, format checking (PNG, TIFF, JPEG), channel detection, aspect-ratio preservation, and statistical metadata extraction.
2. **Spatial Contrast Enhancement & Noise Reduction:** Implement and contrast Global Histogram Equalization against Contrast Limited Adaptive Histogram Equalization (CLAHE), combined with edge-preserving spatial denoising filters (Gaussian, Median, Bilateral, and Non-Local Means).
3. **Frequency-Domain Spectral Analysis:** Perform 2D Discrete Fourier Transforms (2D-FFT), visualize centered magnitude spectra ($\log(1 + |F(u,v)|)$), and implement tunable low-pass and high-pass filtering (Ideal, Butterworth, Gaussian) with inverse spatial reconstruction.
4. **Morphological Processing & Segmentation:** Develop boundary detection and region extraction workflows integrating Sobel, Canny edge detection, mathematical morphology (erosion, dilation, opening, closing), and marker-controlled Watershed segmentation.
5. **Multi-Disciplinary Feature Extraction:** Formulate and extract statistical intensity moments (first to fourth order), Gray-Level Co-occurrence Matrix (GLCM) texture descriptors (Haralick features), and shape/Hu invariant moments.
6. **Intelligent Analytics & Quality Assessment:** Deploy a supervised classification baseline (Random Forest / SVM) grounded in Tibia & Fibula radiograph features with class-balanced weighting and zero data leakage, accompanied by objective no-reference (Tenengrad, Entropy) and full-reference (PSNR, SSIM) metrics.
7. **Unified Academic Interface:** Deliver a production-grade Streamlit application featuring side-by-side diagnostic visualizers, real-time parameter controls, and exportable reports.

---

## 3. Dataset Justification & Provenance

- **Selected Dataset:** Bone Fracture Dataset - Tibia and Fibula
- **Source / Owner:** Faculty-Assigned Clinical Orthopedic X-Ray Archive (`Bone Facture Dataset - Tiba and Fibula.zip`)
- **Composition:** `2,127` PNG radiographs (`2,000 fracture` RGB PNGs + `127 normal` high-res Grayscale PNGs)
- **Domain Suitability:** Contains clinical lower-limb bone radiographs exhibiting real-world exposure variations, heterogeneous resolutions, and cortical bone structures ideal for classical DIP enhancement, edge detection, and GLCM texture characterization.
- **Data Governance:**
  - Raw source files remain read-only under `data/raw/bone_fracture_tibia_fibula/` and are excluded from Git.
  - Evaluation pairs are generated via reproducible synthetic degradations (fixed seed `42`) to enable ground-truth PSNR/SSIM benchmarking without fabricating paired data.
  - All dataset specifications and limitations are documented in `docs/DATASET_CARD.md`.

---

## 4. Literature & Theoretical Background

1. **Zuiderveld, K. (1994):** *Contrast Limited Adaptive Histogram Equalization (CLAHE)*. Graphic Gems IV. Established local histogram clipping to prevent noise saturation in medical imaging.
2. **Tomasi, C., & Manduchi, R. (1998):** *Bilateral Filtering for Gray and Color Images*. IEEE ICCV. Proved that combining geometric domain closeness and photometric range similarity achieves edge-preserving smoothing.
3. **Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973):** *Textural Features for Image Classification*. IEEE Trans. SMC. Formulated spatial co-occurrence matrices for capturing angular and distance-dependent texture.
4. **Gonzalez, R. C., & Woods, R. E. (2018):** *Digital Image Processing (4th Ed.)*. Pearson. Foundation for 2D Fourier filtering, Butterworth/Gaussian transfers, and morphological operators.

---

## 5. Scope & Non-Goals

- **In Scope:**
  - Classical, transparent, explainable DIP algorithms implemented with OpenCV, NumPy, SciPy, and Scikit-Image.
  - Comprehensive spatial and frequency domain operations.
  - Interactive parameter exploration via Streamlit.
  - Objective evaluation metrics (PSNR, SSIM, Tenengrad focus, runtime efficiency).
- **Explicit Non-Goals:**
  - Massive deep generative networks (e.g., GANs, Diffusion) that require heavy GPU training, obscure mathematical interpretability, or risk hallucinations in orthopedic X-ray imaging.
  - Treating classification as a large disconnected project; machine learning is strictly scoped to supporting quality/degradation analytics on extracted DIP features.

---

## 6. Seven-Week Implementation Plan

| Week | Date Interval | Primary Focus & Deliverables | Milestone / Gate |
| :--- | :--- | :--- | :--- |
| **Week 1** | 07 Nov – 13 Nov | Requirements freezing, Tibia & Fibula dataset card, repository blueprint, acquisition module, unit tests, explorer. | **Review 1 (13 Nov)** |
| **Week 2** | 14 Nov – 20 Nov | Preprocessing, color spaces, Global HE, CLAHE, spatial filtering (Bilateral/NLM), unit tests. | Core Spatial DIP |
| **Week 3** | 21 Nov – 27 Nov | 2D-FFT frequency analysis, Butterworth/Gaussian filters, IDFT reconstruction, interim report. | **Review 2 (27 Nov)** |
| **Week 4** | 28 Nov – 04 Dec | Thresholding (Otsu), Canny/Sobel edges, mathematical morphology, Watershed segmentation. | Segmentation Gate |
| **Week 5** | 05 Dec – 11 Dec | Statistical moments, GLCM texture, Hu moments, intelligent fracture/quality classifier, unified beta. | **Review 3 (11 Dec)** |
| **Week 6** | 12 Dec – 18 Dec | Unseen Tibia & Fibula image evaluation, PSNR/SSIM benchmarks, runtime profiling, final report draft. | **Review 4 (18 Dec)** |
| **Week 7** | 19 Dec – 22 Dec | Buffer, Docker & environment verification, viva practice, final packaging. Submission by 22 Dec. | Final Submission |

---

## 7. Risk Register & Mitigation Strategy

| Risk ID | Potential Risk | Impact | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **R-01** | Missing or unextracted dataset archive on review machine | Medium | Provide automated extraction & verification script (`scripts/verify_dataset.py`) and synthetic test fixtures. |
| **R-02** | Noise amplification during contrast enhancement | High | Implement CLAHE with tunable clip limits ($1.0 - 5.0$) and tile grid sizes ($8 \times 8$) alongside pre/post smoothing. |
| **R-03** | Ringing artifacts (Gibbs phenomenon) in frequency domain | Medium | Implement smooth Gaussian and Butterworth transfer functions rather than hard-cutoff Ideal filters. |
| **R-04** | Data leakage between training and testing sets | Critical | Strictly split datasets at the original parent image level (`seed=42`) *prior* to any degradation or patch extraction. |
| **R-05** | UI performance lag with large image resolutions | Medium | Implement image dimension validation, downsampling preview options, and caching via `@st.cache_data`. |

---

## 8. Current Implementation Status & Evidence (Week 1)

1. **Git Repository & Blueprint:** Initialized with modular structure (`src/`, `tests/`, `outputs/`, `docs/`, `reports/`).
2. **Ingestion & Validation Module:** `src/acquisition.py` fully implemented with file validation, corruption handling, and metadata calculation.
3. **Automated Test Suite:** 8 unit tests in `tests/test_acquisition.py` executed cleanly with `pytest` (100% pass rate).
4. **Dataset Verification Utility:** `scripts/verify_dataset.py` operational.
5. **Interactive Streamlit Interface:** `app.py` created with Overview, Dataset Explorer, and Image Acquisition modules.
