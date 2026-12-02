# Review 1 Presentation Slides: AI-Based Intelligent Image Processing and Analysis System

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Date:** 13 November 2026 | **Assessment:** Review 1 (5 Marks)  
**Dataset:** Bone Fracture Dataset - Tibia and Fibula (`2,000 fracture` + `127 normal` X-Rays)  

---

## Slide 1: Title & Overview
- **Project Title:** AI-Based Intelligent Image Processing and Analysis System
- **Candidate:** Anish Inamadar (M.Tech Data Science)
- **Course:** DSC4019 – Digital Image Processing
- **Faculty Guide / Review Panel:** Department of Data Science
- **Core Technology Stack:** Python, OpenCV, NumPy, Matplotlib, Scikit-Image, Scikit-Learn, Streamlit
- **Hard Deadline:** 24 December 2026 (Target Submission: 23 December 2026)

---

## Slide 2: Problem Statement & Motivation
- **Clinical & Scientific Context:** Orthopedic tibia & fibula radiographs suffer from quantum X-ray mottle, uneven radiographic exposure, and cross-class format/resolution mismatch (`224x224` RGB fracture PNGs vs. `4248x4909` Grayscale normal PNGs).
- **Limitation of Standard Methods:** Global histogram stretching amplifies dark air background noise and washes out subtle cortical bone fracture lines.
- **Proposed Solution:** A unified, explainable digital image processing pipeline combining color/dimension standardization, spatial enhancement (CLAHE, Bilateral), 2D-FFT frequency domain filtering, mathematical morphology, bone segmentation, GLCM trabecular features, and an intelligent fracture/quality analytics module.

---

## Slide 3: Primary Dataset Lock & Governance
- **Dataset:** Bone Fracture Dataset - Tibia and Fibula (`2,127` PNGs)
- **Provenance & Structure:** `fracture/` (`2,000` RGB PNGs) and `normal/` (`127` high-res Grayscale PNGs)
- **Domain:** Orthopedic Medical X-Ray Radiographs (Tibia & Fibula)
- **Data Governance Strategy:**
  - Raw images are immutable in `data/raw/bone_fracture_tibia_fibula/` and excluded from Git.
  - Reproducible synthetic degradations (fixed seed `42`) enable objective ground-truth evaluation (PSNR / SSIM) alongside no-reference metrics (Tenengrad focus measure, entropy).
  - Traceability documented in `docs/DATASET_CARD.md`.

---

## Slide 4: System Architecture & Faculty Requirements
- **Module 1 (Acquisition):** Ingestion, format validation (PNG, TIF, JPG), channel detection, aspect ratio, metadata.
- **Module 2 & 3 (Spatial Processing):** Color spaces (RGB $\leftrightarrow$ HSV $\leftrightarrow$ Gray), Global HE vs. CLAHE, Bilateral/NLM denoising, Unsharp Masking.
- **Module 4 (Frequency Analysis):** 2D-FFT magnitude spectrum ($\log(1 + |F(u,v)|)$), Low-Pass/High-Pass filters (Butterworth, Gaussian), IDFT reconstruction.
- **Module 5 (Segmentation & Morphology):** Otsu thresholding, Canny edge detection, morphological opening/closing, Watershed transform.
- **Module 6 & 7 (Features & Analytics):** Statistical intensity moments, GLCM texture features, Hu moments, Random Forest degradation classifier.
- **Module 8 & 9 (Evaluation & UI):** Streamlit dashboard with side-by-side viewports, parameter sliders, CSV/image downloads.

---

## Slide 5: Week-Wise Implementation Roadmap & Milestones
- **Week 1 (07–13 Nov):** Requirements, dataset card, ingestion engine, unit tests, initial app $\rightarrow$ **Review 1 (5 Marks)**
- **Week 2–3 (14–27 Nov):** Spatial enhancement, denoising, sharpening, 2D-FFT filtering $\rightarrow$ **Review 2 (5 Marks)**
- **Week 4–5 (28 Nov–11 Dec):** Segmentation, morphology, GLCM features, quality classifier $\rightarrow$ **Review 3 (5 Marks)**
- **Week 6 (12–18 Dec):** Evaluation on unseen Tibia & Fibula radiographs, PSNR/SSIM tables, final report $\rightarrow$ **Review 4 (5 Marks)**
- **Week 7 (19–22 Dec):** Submission readiness, demo rehearsed, backup compiled (Target: 22 Dec).

---

## Slide 6: Risk Register & Mitigation Strategy
- **Risk 1: Dataset missing or unextracted on review machine** $\rightarrow$ Handled via automated extraction/verification script (`scripts/verify_dataset.py`) and synthetic test fixtures.
- **Risk 2: Contrast over-enhancement / noise saturation** $\rightarrow$ Replaced global HE with CLAHE using configurable clip limits ($1.0 - 5.0$).
- **Risk 3: Frequency ringing (Gibbs phenomenon)** $\rightarrow$ Employ smooth Butterworth and Gaussian filter transfer functions instead of sharp ideal cutoffs.
- **Risk 4: ML data leakage** $\rightarrow$ Strict train/validation/test splitting performed on raw original images prior to feature generation (`seed=42`).

---

## Slide 7: Current Progress & Demonstration (Week 1 Milestone)
- **Delivered Infrastructure:**
  - Automated directory blueprint & Git repository initialized.
  - Image acquisition module (`src/acquisition.py`) with validation, format checks, and corruption handling.
  - Test suite (`tests/test_acquisition.py`): **8 / 8 tests passing**.
  - Interactive Streamlit dashboard (`app.py`) running with Overview, Dataset Explorer, and Live Acquisition tabs.
- **Next Immediate Goal (Week 2):** Implement spatial color space transforms, CLAHE, and Bilateral filtering pipelines.
