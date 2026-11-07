# Review 1 — Project Proposal & Dataset Plan

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Project Title:** AI-Based Intelligent Image Processing and Analysis System  
**Scheduled Review Date:** 13 November 2026 | **Assessment Weightage:** 5 Marks  
**Primary Dataset (Locked):** QBI Image Enhancement (`kmader/qbi-image-enhancement`)  

---

## 1. Problem Statement

Microscopic and biological imaging systems frequently suffer from physical optical constraints:
1. Low illumination levels and photon starvation leading to severe Poisson-Gaussian mixed noise.
2. Uneven field illumination, tissue autofluorescence, and narrow dynamic range in subcellular regions of interest.
3. Blurring caused by optical diffraction and focal drift during time-lapse or high-throughput acquisition.

Standard off-the-shelf image enhancement techniques (such as global histogram equalization) fail in this domain because they dramatically amplify background sensor noise and wash out subtle cell membrane boundaries. This project designs, develops, and evaluates an **AI-Based Intelligent Image Processing and Analysis System**—a unified, explainable digital image processing software suite engineered to ingest, restore, analyze in spatial and frequency domains, segment, extract multi-scale features, and quantitatively assess the image quality of Quantitative Bio-Imaging (QBI) datasets.

---

## 2. Project Objectives

1. **Robust Acquisition & Ingestion:** Develop an ingestion pipeline with strict validation, format checking (PNG, TIFF, JPEG), channel detection, aspect-ratio preservation, and statistical metadata extraction.
2. **Spatial Contrast Enhancement & Noise Reduction:** Implement and contrast Global Histogram Equalization against Contrast Limited Adaptive Histogram Equalization (CLAHE), combined with edge-preserving spatial denoising filters (Gaussian, Median, Bilateral, and Non-Local Means).
3. **Frequency-Domain Spectral Analysis:** Perform 2D Discrete Fourier Transforms (2D-FFT), visualize centered magnitude spectra ($\log(1 + |F(u,v)|)$), and implement tunable low-pass and high-pass filtering (Ideal, Butterworth, Gaussian) with inverse spatial reconstruction.
4. **Morphological Processing & Segmentation:** Develop boundary detection and region extraction workflows integrating Sobel, Canny edge detection, mathematical morphology (erosion, dilation, opening, closing), and marker-controlled Watershed segmentation.
5. **Multi-Disciplinary Feature Extraction:** Formulate and extract statistical intensity moments (first to fourth order), Gray-Level Co-occurrence Matrix (GLCM) texture descriptors (Haralick features), and shape/Hu invariant moments.
6. **Intelligent Analytics & Quality Assessment:** Deploy a supervised image quality/degradation classifier (Random Forest / SVM) grounded in QBI features with zero data leakage, accompanied by objective no-reference (Tenengrad, Entropy) and full-reference (PSNR, SSIM) metrics.
7. **Unified Academic Interface:** Deliver a production-grade Streamlit application featuring side-by-side diagnostic visualizers, real-time parameter controls, and exportable reports.

---

## 3. Dataset Justification & Provenance

- **Selected Dataset:** QBI Image Enhancement
- **Source / Owner:** Kevin Mader (`kmader`), Kaggle
- **URL:** [https://www.kaggle.com/datasets/kmader/qbi-image-enhancement](https://www.kaggle.com/datasets/kmader/qbi-image-enhancement)
- **Domain Suitability:** The dataset contains microscopy imagery specifically gathered for quantitative bio-imaging enhancement, exhibiting real-world optical noise, varying dynamic range, and rich cellular textures.
- **Data Governance:**
  - Raw source files remain read-only under `data/raw/qbi_image_enhancement/` and are excluded from Git.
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
  - Massive deep generative networks (e.g., GANs, Diffusion) that require heavy GPU training, obscure mathematical interpretability, or risk hallucinations in bio-imaging.
  - Treating classification as a large disconnected project; machine learning is strictly scoped to supporting quality/degradation analytics on extracted DIP features.

---

## 6. Seven-Week Implementation Plan

| Week | Date Interval | Primary Focus & Deliverables | Milestone / Gate |
| :--- | :--- | :--- | :--- |
| **Week 1** | 07 Nov – 13 Nov | Requirements freezing, QBI dataset card, repository blueprint, acquisition module, unit tests, Streamlit explorer. | **Review 1 (13 Nov)** |
| **Week 2** | 14 Nov – 20 Nov | Preprocessing, color spaces, Global HE, CLAHE, spatial filtering (Bilateral/NLM), unit tests. | Core Spatial DIP |
| **Week 3** | 21 Nov – 27 Nov | 2D-FFT frequency analysis, Butterworth/Gaussian filters, IDFT reconstruction, interim report. | **Review 2 (27 Nov)** |
| **Week 4** | 28 Nov – 04 Dec | Thresholding (Otsu), Canny/Sobel edges, mathematical morphology, Watershed segmentation. | Segmentation Gate |
| **Week 5** | 05 Dec – 11 Dec | Statistical moments, GLCM texture, Hu moments, intelligent quality classifier, Streamlit beta. | **Review 3 (11 Dec)** |
| **Week 6** | 12 Dec – 18 Dec | Unseen QBI image evaluation, PSNR/SSIM benchmarks, runtime profiling, final report draft. | **Review 4 (18 Dec)** |
| **Week 7** | 19 Dec – 24 Dec | Buffer, environment verification, viva practice, final packaging. Submission by 23 Dec. | Final Submission |

---

## 7. Risk Register & Mitigation Strategy

| Risk ID | Potential Risk | Impact | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **R-01** | Raw dataset download delay or credential failure | Medium | Provide interactive download script (`scripts/download_qbi_dataset.py`) and synthetic evaluation fallback fixtures. |
| **R-02** | Noise amplification during contrast enhancement | High | Implement CLAHE with tunable clip limits ($1.0 - 5.0$) and tile grid sizes ($8 \times 8$) alongside pre/post smoothing. |
| **R-03** | Ringing artifacts (Gibbs phenomenon) in frequency domain | Medium | Implement smooth Gaussian and Butterworth transfer functions rather than hard-cutoff Ideal filters. |
| **R-04** | Data leakage between training and testing sets | Critical | Strictly split datasets at the original parent image level (`seed=42`) *prior* to any degradation or patch extraction. |
| **R-05** | UI performance lag with large image resolutions | Medium | Implement image dimension validation, downsampling preview options, and caching via `@st.cache_data`. |

---

## 8. Current Implementation Status & Evidence (Week 1)

1. **Git Repository & Blueprint:** Initialized with modular structure (`src/`, `tests/`, `outputs/`, `docs/`, `reports/`).
2. **Ingestion & Validation Module:** `src/acquisition.py` fully implemented with file validation, corruption handling, and metadata calculation.
3. **Automated Test Suite:** 8 unit tests in `tests/test_acquisition.py` executed cleanly with `pytest` (100% pass rate).
4. **Dataset Verification Utility:** `scripts/download_qbi_dataset.py` operational.
5. **Interactive Streamlit Interface:** `app.py` created with Overview, Dataset Explorer, and Image Acquisition modules.
