# Review 3 — Analysis, Feature Extraction & Intelligent Analytics Package

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Scheduled Date:** 11 December 2026 | **Weightage:** 5 Marks (Cumulative: 15 / 20 Marks)  
**Dataset:** Bone Fracture Dataset - Tibia and Fibula (`2,000 fracture` + `127 normal` PNGs)  

---

## Slide 1: Review 3 Scope & Status
- **Delivered Modules:**
  - `src/segmentation.py`: Manual, Otsu, Adaptive Gaussian/Mean thresholding; Sobel, Scharr, LoG, Canny edge detectors; Elliptical/Rect/Cross mathematical morphology; Distance-Transform Watershed segmentation.
  - `src/feature_extraction.py`: 1st–4th order intensity moments, Shannon entropy, symmetric multi-angle GLCM Haralick texture features, contour geometry, and 7 Hu Invariant Moments.
  - `src/intelligent_analytics.py`: Strictly zero-leakage Random Forest & Logistic Regression Quality Degradation Classifiers + Scoped Fracture Screening Baseline.
- **Verification:** **46 / 46 Automated Tests Passing** across all modules.

---

## Slide 2: Segmentation & Morphology Highlights (Week 4)
- **Otsu Optimal Thresholding:** Automatically discovers $T^* = 47.0$ on `fracture/0.png` (`0.79 ms`) and $T^* = 195.0$ on high-res clinical `normal/0.png` (`0.66 ms`).
- **Canny Hysteresis Edge Detection:** Isolates thin 1-pixel cortical bone boundaries (`2.47%` edge density on `fracture/0.png`, `0.42%` on `normal/0.png`).
- **Watershed Segmentation:** Resolves `2` distinct anatomical regions on `normal/0.png` (`max_dist = 214.63 px`, `6.47 ms`).

---

## Slide 3: Multi-Scale Feature Extraction (Week 5 Topic 1)
- Standardized feature vectors (`34` columns saved to `outputs/feature_tables/tibia_fibula_features_sample.csv`).
- **Intensity Moments & Entropy:** Capture exposure asymmetry (`skewness`), outlier bone peaks (`kurtosis`), and information richness.
- **GLCM Haralick Textures:** Quantify local trabecular contrast, homogeneity, energy, and correlation across 4 directions ($\{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$).
- **Hu Invariants:** Mathematically invariant to translation, uniform scaling, rotation, and reflection (`verified under 90° rotation` in `tests/test_features.py`).

---

## Slide 4: Zero-Leakage Intelligent Analytics (Week 5 Topic 2)
- **Parent-Level Split First:** 50 raw X-rays (`25 fracture` + `25 normal`) partitioned 70/30 (`35 train / 15 test`) *prior* to synthetic degradation generation -> **140 Train / 60 Unseen Test samples**.
- **Quality Degradation Classifier Results:**
  - Logistic Regression Baseline: **`91.67%` Accuracy**, **`0.9157` Macro-F1**
  - **Random Forest Classifier (`n=120`):** **`98.33%` Accuracy**, **`0.9833` Macro-F1**
  - Top discriminative features: `grad_laplacian_var (0.1370)`, `glcm_correlation (0.1194)`, `glcm_homogeneity (0.1155)`.
- **Scoped Fracture Screening Caveat (Academic Honesty):** Standardized `224×224` balanced Random Forest (`168 train / 72 test`) achieves `100%` on balanced split, with explicit disclosure that `normal/` source radiographs have higher native gradient energy (`Tenengrad 19366 vs. 3125`) than pre-cropped `fracture/` PNGs.
