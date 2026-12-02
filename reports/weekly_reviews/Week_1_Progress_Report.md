# Week 1 Progress Report: Project Inception, Architecture & Core Ingestion

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Reporting Period:** 07 November 2026 – 13 November 2026  
**Status:** **ON TRACK / AHEAD OF SCHEDULE**  
**Review 1 Scheduled:** 13 November 2026 (5 Marks)  
**Primary Dataset (Locked):** Bone Fracture Dataset - Tibia and Fibula (`2,000 fracture` + `127 normal` PNGs)  

---

## 1. Planned vs. Completed Objectives

| Planned Objective | Status | Implementation Details / Artifacts |
| :--- | :--- | :--- |
| Initialize Git repository, strict `.gitignore`, `.env.example`, and directory blueprint | **COMPLETED** | Established `src/`, `tests/`, `docs/`, `reports/`, `outputs/`, `data/`, `scripts/`. |
| Lock and verify primary dataset provenance (Bone Fracture - Tibia & Fibula) | **COMPLETED** | Created `docs/DATASET_CARD.md`, `scripts/verify_dataset.py`, extracted `2,127` PNGs under `data/raw/bone_fracture_tibia_fibula/`. |
| Formulate Master Execution Plan and Requirements Traceability Matrix | **COMPLETED** | Authored `PLAN.md`, `TASKS.md`, `docs/REQUIREMENTS_TRACEABILITY.md`, `docs/PROJECT_ARCHITECTURE.md`. |
| Implement Image Acquisition & Ingestion Engine (Module 1) | **COMPLETED** | Created `src/acquisition.py`: multi-format loading (PNG, TIF, JPG, BMP), corruption handling, metadata calculation, inventory scanner. |
| Implement Visualization Engine | **COMPLETED** | Created `src/visualization.py`: side-by-side comparison viewports and intensity histogram plots. |
| Implement Preprocessing & Spatial Enhancement (Ahead of schedule) | **COMPLETED** | Created `src/preprocessing.py` and `src/enhancement.py`: color conversions, resizing, Global HE, CLAHE, Bilateral/Gaussian/Median filtering, and Unsharp Masking. |
| Build automated unit test suite | **COMPLETED** | Created `tests/test_acquisition.py`, `tests/test_preprocessing.py`, `tests/test_enhancement.py`. **20 / 20 tests passed**. |
| Deploy Integrated Streamlit Web Application | **COMPLETED** | Built `app.py` with Overview, Dataset Explorer, Image Acquisition, and Spatial Enhancement Laboratory. |
| Prepare Review 1 Deliverable Package | **COMPLETED** | Authored `reports/weekly_reviews/Review_1_Proposal.md`, `reports/weekly_reviews/Review_1_Slides.md`, `docs/DEMO_SCRIPT.md`, `docs/VIVA_QUESTIONS.md`. |

---

## 2. Implemented Features & Verification Evidence

1. **Image Ingestion & Validation (`src/acquisition.py`)**
   - File format checks against supported extensions (`ALLOWED_EXTENSIONS`).
   - File size bounds checking (`MAX_FILE_SIZE_BYTES = 50 MB`).
   - Seamless loading from file paths, in-memory bytes, or Streamlit `UploadedFile`.
   - Comprehensive metadata extraction: dimensions, channels, color space, dynamic range, bit depth, aspect ratio, memory footprint.
   - Graceful handling of corrupt, unreadable, or truncated files via `ImageAcquisitionError`.

2. **Dataset Inventory Scanner (`src/acquisition.py:scan_dataset_inventory`)**
   - Recursively catalogs images in `data/raw/bone_fracture_tibia_fibula/`.
   - Returns class counts (`fracture`: 2,000, `normal`: 127), format distribution, image count, and total volume.

3. **Color Space Transformations (`src/preprocessing.py`)**
   - Seamless conversions between RGB, Grayscale, HSV, LAB, and YCrCb.
   - Aspect-ratio preserving resizing with proportional letterboxing.

4. **Spatial Contrast Enhancement & Denoising (`src/enhancement.py`)**
   - Global Histogram Equalization (with luminance-only channel processing in LAB space to preserve natural chromaticity).
   - Contrast Limited Adaptive Histogram Equalization (CLAHE) with configurable clip limit ($1.0 - 8.0$) and grid sizes ($4\times 4$ to $32\times 32$).
   - Spatial filters: Gaussian, Median, Box, and edge-preserving Bilateral Filter.
   - High-boost Unsharp Masking with noise-suppression thresholding.

5. **Automated Testing & Results**
   - Test command: `python -m pytest tests/ -v`
   - Total tests executed: **20**
   - Passed: **20 (100% Pass Rate)** in 0.39 seconds.

---

## 3. Blockers Encountered & Resolutions

| Blocker / Technical Challenge | Root Cause | Resolution |
| :--- | :--- | :--- |
| Gamma correction test failure | Inverse gamma exponent ($1/\gamma$) was used, causing $\gamma < 1.0$ to darken rather than brighten pixels. | Standardized the mathematical definition to $s = 255 \cdot (r / 255)^\gamma$ (Gonzalez & Woods convention). Verified with automated unit test. |
| Raw dataset archive extraction & max dimension check | Clinical `normal` radiographs reached `4248x4909` px, exceeding the default `4096 px` ceiling. | Created `scripts/verify_dataset.py` to flatten/extract the archive safely and increased `MAX_IMAGE_DIMENSION` to `8192` px in `config.py`. |

---

## 4. Next-Week Tasks (Week 2: 14 Nov – 20 Nov 2026)
- [ ] Connect raw Tibia & Fibula X-ray batches to automated spatial enhancement pipeline.
- [ ] Implement Frequency Domain Analysis (Module 4): 2D-FFT, centered magnitude spectrum visualization, Ideal/Butterworth/Gaussian Low-Pass and High-Pass filters, and IDFT reconstruction (`src/frequency_analysis.py`).
- [ ] Implement Wavelet decomposition demonstration (2D-DWT).
- [ ] Compile Review 2 Interim Report draft (`reports/interim_report/INTERIM_REPORT.md`).
- [ ] Prepare Review 2 presentation slides ahead of the 27 Nov 2026 milestone.
