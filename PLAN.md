# Master Execution Plan: AI-Based Intelligent Image Processing and Analysis System

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Project Title:** AI-Based Intelligent Image Processing and Analysis System  
**Hard Deadline:** 24 December 2026  
**Target Submission-Ready Date:** 23 December 2026  
**Assessment:** 20 marks across four compulsory reviews (5 marks each)  
**Delivery Format:** Unified Web App (Flask + HTML/CSS/JS + Docker) & Streamlit Dashboard  
**Primary Dataset (Locked):** Bone Fracture Dataset - Tibia and Fibula (`2,000 fracture` + `127 normal` PNG X-Rays)  

---

## 1. Project Objectives and Scope

The system is engineered to provide an end-to-end, reproducible, and explainable digital image processing pipeline specifically evaluated on the **Bone Fracture Dataset - Tibia and Fibula**. The pipeline bridges classical spatial and frequency domain image processing with quantitative feature extraction and an intelligent image quality / fracture analytics module.

### Core Modules Mapped to Faculty Requirements:
1. **Module 1: Image Acquisition & Ingestion (`src/acquisition.py`)**
   - Multi-format file ingestion (PNG, JPEG, TIFF/TIF, BMP).
   - Strict input validation: file corruption checks, format verification, channel count detection, dimension limits, bit-depth inspection.
   - Comprehensive metadata extraction (resolution, channels, dynamic range, aspect ratio, memory footprint, color model).
   - Raw Tibia & Fibula X-Ray dataset inventory scanner and integrity checker.

2. **Module 2: Preprocessing & Color Spaces (`src/preprocessing.py`)**
   - Color space conversions: RGB $\leftrightarrow$ Grayscale, RGB $\leftrightarrow$ HSV, RGB $\leftrightarrow$ LAB, RGB $\leftrightarrow$ YCrCb.
   - Aspect-ratio-preserving and target-dimension resizing (interpolation: nearest, bilinear, bicubic, area/Lanczos).
   - Dynamic range scaling, normalization (min-max, z-score), and bit-depth standardizations.

3. **Module 3: Spatial Domain Enhancement & Restoration (`src/enhancement.py`)**
   - Intensity transformations: brightness/contrast adjustment, gamma correction, log transform.
   - Global Histogram Equalization (HE) and Contrast Limited Adaptive Histogram Equalization (CLAHE) with configurable clip limits and grid tile sizes.
   - Spatial smoothing & noise reduction: Gaussian Blur, Median Filtering, Bilateral Filtering, Non-Local Means (NLM) Denoising.
   - Spatial sharpening: Laplacian sharpening, Unsharp Masking (high-boost filtering) with tunable radius and amount.

4. **Module 4: Frequency Domain Analysis & Filtering (`src/frequency_analysis.py`)**
   - 2D Discrete Fourier Transform (DFT / 2D-FFT) and zero-frequency DC component shifting.
   - Visualizations of 2D magnitude spectrum ($\log(1 + |F(u,v)|)$) and phase spectrum.
   - Ideal, Butterworth, and Gaussian Low-Pass Filters (LPF) for frequency-domain smoothing.
   - Ideal, Butterworth, and Gaussian High-Pass Filters (HPF) for edge and detail isolation.
   - Inverse DFT (IDFT) spatial reconstruction with artifact and ringing analysis.
   - Discrete Wavelet Transform (2D-DWT) multi-level decomposition (LL, LH, HL, HH subbands) and subband energy visualization.

5. **Module 5: Image Segmentation & Mathematical Morphology (`src/segmentation.py`)**
   - Global thresholding: Manual, Otsu's optimal thresholding, and adaptive Gaussian/mean thresholding.
   - Gradient edge detection: Sobel operators ($G_x, G_y$, gradient magnitude and direction), Scharr, Laplacian of Gaussian (LoG), and multi-stage Canny edge detector with dual-threshold hysteresis.
   - Mathematical morphology: Structuring element generation (rect, ellipse, cross), erosion, dilation, opening, closing, morphological gradient, top-hat, and black-hat operations.
   - Region-based / boundary segmentation: Watershed transform with distance transform marker extraction and connected component labeling.

6. **Module 6: Feature Extraction & Characterization (`src/feature_extraction.py`)**
   - Color / Intensity statistics: First to fourth order moments (mean, variance/std, skewness, kurtosis), multi-channel histograms, entropy.
   - Texture analysis: Gray-Level Co-occurrence Matrix (GLCM) features (contrast, dissimilarity, homogeneity, energy, correlation, ASM) computed across multiple angles ($0^\circ, 45^\circ, 90^\circ, 135^\circ$) and spatial distances.
   - Shape & contour descriptors: Area, perimeter, circularity, compactness, aspect ratio, eccentricity, Hu Moments (rotation, scale, reflection invariant).
   - Tabular feature extraction engine with CSV/DataFrame export.

7. **Module 7: Intelligent Analytics & Quality Assessment (`src/intelligent_analytics.py`)**
   - Defensible image quality and orthopedic radiograph classification grounded in Tibia & Fibula X-ray properties.
   - Supervised classification / degradation analysis using extracted GLCM, entropy, and spatial frequency features with Scikit-learn (Random Forest / SVM) with class-balanced weighting and zero data leakage.
   - Objective image quality assessment metrics: No-reference metrics (Brisque-inspired spatial sharpness/blur index, Tenengrad focus measure, entropy index, contrast index) and full-reference metrics (PSNR, SSIM, MSE, MAE) on controlled synthetic benchmark pairs.

8. **Module 8: Evaluation, Benchmarking & Experiments (`src/evaluation.py`)**
   - Rigorous quantitative comparison between baseline methods (original, standard HE, Gaussian filter) and proposed enhancement algorithms (CLAHE, Bilateral/NLM, frequency-domain filters).
   - Execution time / computational efficiency profiling per module across image resolutions.
   - Parameter sensitivity analysis and honest documentation of failure modes (e.g., noise amplification in standard HE vs. CLAHE).

9. **Module 9: Streamlit Interactive Web Application (`app.py`)**
   - Clean, professional, academic UI with intuitive side-by-side comparison viewports.
   - Real-time parameter sliders and controls.
   - Interactive histogram, spectrum, and feature visualizations.
   - Image and report export capabilities (download enhanced images, feature CSVs, evaluation summaries).

---

## 2. Compulsory Review Schedule & Milestones (20 Marks)

| Milestone / Gate | Scheduled Review Date | Marks | Scope & Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Review 1** | **13 November 2026** | 5 | **Proposal, Dataset & System Blueprint:** Formal problem statement, Tibia & Fibula dataset provenance/card, requirements traceability, repository blueprint, basic acquisition/preview pipeline, Review 1 slides and proposal document. |
| **Review 2** | **27 November 2026** | 5 | **Core DIP Pipeline:** Ingestion, preprocessing, spatial enhancement (HE, CLAHE, denoising, sharpening), 2D-FFT frequency analysis with interactive filtering, unit tests, interim report draft, Review 2 slides. |
| **Review 3** | **11 December 2026** | 5 | **Analysis, Integration & Analytics:** Segmentation (Otsu, Canny, Watershed, Morphology), feature extraction (GLCM, Hu moments), intelligent quality/fracture analytics module, unified dashboard, Review 3 slides. |
| **Review 4** | **18 December 2026** | 5 | **Final Demonstration & Viva Readiness:** End-to-end evaluation on unseen Tibia & Fibula radiographs, benchmark tables/charts, runtime profiling, limitation analysis, final academic report, technical explanation document, demo script, slides. |
| **Final Release**| **22 December 2026** | -- | **Submission Packaging:** Code frozen, clean environment & Docker reproduction verified, all figures/reports compiled, backup created. |

---

## 3. Strict Operating Rules
1. **Dataset Lock:** Only the faculty-assigned **Bone Fracture Dataset - Tibia and Fibula** (`data/raw/bone_fracture_tibia_fibula/`) will be utilized as the primary dataset. No unauthorized substitutions.
2. **Honesty & Integrity:** All metrics, timings, and results must be directly computed from execution—no fabricated or exaggerated claims.
3. **Data Protection:** Raw dataset remains immutable in `data/raw/` and is strictly excluded from Git commits.
4. **Reproducibility:** All synthetic degradation experiments and classifier splits use fixed random seeds (`seed=42`).
5. **Academic Rigor:** Prefer explainable classical DIP principles; ensure every mathematical formula and parameter choice is clearly documented.
