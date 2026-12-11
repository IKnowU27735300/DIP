# Final Academic Project Report
## AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Program:** M.Tech Data Science  
**Candidate:** Anish Inamadar  
**Target Submission Date:** 22 December 2026  
**Primary Dataset:** Bone Fracture Dataset - Tibia and Fibula (`2,000 fracture` + `127 normal` PNG Radiographs)  

---

## Abstract
Orthopedic X-ray imaging of the lower limb (tibia and fibula) presents real-world digital image processing challenges including wide radiographic exposure disparities, quantum X-ray noise, uneven illumination, severe class imbalance (`2,000 : 127`), and heterogeneous file dimensions/channels (`224×224` RGB vs. `4248×4909` Grayscale). This project presents **OrthoScan AI**, an explainable, end-to-end Digital Image Processing (DIP) and Intelligent Quality Analytics system grounded entirely in classical signal processing and interpretable computer vision algorithms. Evaluated across all core modules (`FR-01` through `FR-10`), the system achieves **`33.98 dB` PSNR (`0.910` SSIM)** denoising via edge-preserving Bilateral filtering, **`0.9603` SSIM** ringing-free spectral smoothing via Gaussian Low-Pass filtering, **`98.33%` accuracy (`0.9833` Macro F1)** in zero-leakage radiograph quality diagnosis, sub-5ms CPU latency per core stage, and **`46 / 46` passing automated unit tests**, delivered via unified Streamlit, HTML/CSS/JS Web, and Docker deployments.

---

## 1. Introduction & Problem Statement
Clinical bone fracture X-rays cannot be processed reliably using naive black-box stretching or single-threshold heuristics:
1. Stretching dark X-ray air backgrounds globally amplifies detector mottle.
2. Blind linear blurring suppresses hairline fracture cracks.
3. Mixing pre-cropped `224×224` RGB images with raw `4248×4909` 1-channel Grayscale hospital plates introduces severe resolution/channel biases if not standardized in Stage 1.

**OrthoScan AI** resolves these issues through a transparent, 9-module modular pipeline integrated into interactive dual web interfaces.

---

## 2. Dataset Audit & Governance (`docs/DATASET_CARD.md`)
Auditing all `2,127` PNGs (`349.52 MB`) inside `data/raw/bone_fracture_tibia_fibula/` uncovered:
- **`fracture/` (`2,000` PNGs):** 3-channel RGB PNGs (`1,660` at `224×224` px, `340` at `700×700` px).
- **`normal/` (`127` PNGs):** 1-channel Grayscale (`L`) clinical radiographs spanning `1352×803` px up to `4248×4909` px.
- **Engineering Adjustments:** Raised `MAX_IMAGE_DIMENSION` to `8192 px` in `config.py`, implemented class-aware recursive inventory scanning (`src/acquisition.py`), and enforced aspect-ratio preserving color/dimension standardization (`src/preprocessing.py`, `standardize_for_analytics`).

---

## 3. System Architecture & Implemented Modules
1. **Image Acquisition (`src/acquisition.py`):** Validation (`.png/.jpg/.tif/.bmp`, 50MB ceiling, `8192 px` limit), corruption trapping (`ImageAcquisitionError`), BGR-to-RGB normalization, metadata extraction.
2. **Preprocessing (`src/preprocessing.py`):** Bidirectional conversions (`RGB`, `GRAY`, `HSV`, `LAB`, `YCrCb`), 2D constituent channel decomposition (`decompose_channels`), proportional aspect-ratio resizing, Min-Max & Z-Score normalization.
3. **Spatial Enhancement (`src/enhancement.py`):** Linear Contrast/Brightness, Power-Law Gamma LUT ($s = 255(r/255)^\gamma$), Global HE vs. CLAHE on CIE LAB $L^*$, Gaussian/Median/Box/Bilateral/NLM denoising, Unsharp Masking & Laplacian sharpening.
4. **Frequency & Wavelet Analysis (`src/frequency_analysis.py`):** Centered 2D-FFT magnitude/phase spectra, Ideal/Butterworth/Gaussian LPF & HPF, IDFT reconstruction, Gibbs ringing comparator, and pure-NumPy 2D Haar DWT (`LL, LH, HL, HH`).
5. **Segmentation & Morphology (`src/segmentation.py`):** Manual, Otsu optimal, Adaptive Gaussian/Mean binarization; Canny, Sobel, Scharr, LoG edge detectors; Ellipse/Rect/Cross morphological ops (Erosion, Dilation, Opening, Closing, Gradient, Top-Hat, Black-Hat); Distance-Transform Marker-Controlled Watershed.
6. **Feature Extraction (`src/feature_extraction.py`):** 1st–4th order intensity moments, Shannon entropy, symmetric multi-angle GLCM Haralick features, contour metrics, and 7 log-transformed Hu Invariant Moments.
7. **Intelligent Analytics (`src/intelligent_analytics.py`):** Zero-leakage parent-split Quality Degradation Classifier (`Random Forest` vs. `Logistic Regression`) + Scoped Fracture Screening Baseline.
8. **Quantitative Evaluation (`src/evaluation.py`):** Full-Reference (`PSNR, SSIM, MSE, MAE`), No-Reference (`Tenengrad Focus, Spatial Frequency, Entropy, RMS Contrast`), and 11-Stage Latency Profiler.
9. **Dual Interfaces & Docker (`app.py`, `server.py`, `frontend/`, `Dockerfile`):** Full interactive Streamlit dashboard (`8501`) and unified Flask + HTML/CSS/JS Web App (`5000`) ready for containerized deployment.

---

## 4. Quantitative Evaluation & Experimental Findings (`seed=42`)

### 4.1 Spatial Enhancement & Denoising
- **Low-Contrast `fracture/0.png` (`224×224`):** CLAHE (`clip=2.5, 8×8`) achieved **`23.43 dB` PSNR (`0.814` SSIM, Entropy `5.666`)**, outperforming Global HE (`11.45 dB` PSNR, `0.692` SSIM) and Gamma $\gamma=0.6$ (`15.23 dB` PSNR).
- **Noisy `normal/0.png` (`407×512`, $\sigma=20$):** Edge-preserving Bilateral filtering (`d=9, 75/75`) achieved **`33.98 dB` PSNR (`0.910` SSIM)** in `8.58 ms`, outperforming Median (`32.89 dB`), Gaussian (`32.82 dB`), and NLM (`30.24 dB`).
- **Sharpening Raw `fracture/0.png`:** Unsharp Masking elevated Tenengrad Focus from `3721.15` to **`7183.20`** (`0.87 ms`); Laplacian sharpening ($\alpha=0.4$) reached **`10364.53`** (`0.34 ms`).

### 4.2 Frequency Domain & Wavelets
- **IDFT Fidelity (`fracture/0.png`):** `MAE = 0.204 px`, `SSIM = 0.99814` (`3.73 ms`).
- **Gibbs Ringing ($D_0=25$):** Gaussian LPF (`PSNR = 32.34 dB`, `SSIM = 0.9603`) eliminated spatial ripples observed under Ideal LPF (`PSNR = 30.46 dB`, `SSIM = 0.8911`).
- **2D Haar DWT:** Concentrates `99.49%` (`fracture/0.png`) and `99.99%` (`normal/0.png`) signal energy into smooth `LL` approximation bands while compactly isolating edges in `LH+HL+HH`.

### 4.3 Intelligent Quality Classifier & Scoped Fracture Baseline
- **Quality Degradation (`140 Train / 60 Held-Out Test`):**
  - Logistic Regression Baseline: `91.67%` Accuracy, `0.9157` Macro-F1.
  - Random Forest (`n=120`): **`98.33%` Accuracy**, **`0.9833` Macro-F1** (driven by `grad_laplacian_var`, `glcm_correlation`, `glcm_homogeneity`).
- **Fracture Screening Baseline (`168 Train / 72 Balanced Test`):** `100.0%` held-out accuracy (`36/36` per class). *Disclosure:* Mean Tenengrad gradient differs substantially across source folders (`3125.5` for fracture vs. `19366.5` for clinical normal) due to native capture resolution and crop provenance, demonstrating why acquisition standardization matters clinically.

---

## 5. Limitations & Future Work
1. **Cross-Source Radiograph Shift:** Merging diverse clinical X-ray sources (`fracture` vs. `normal`) requires scanner calibration metadata to avoid classifier reliance on sharpness cues.
2. **Single-Frame Photon Starvation:** Classical spatial/frequency filtering cannot recover structures completely lost below noise floors.
3. **Future Scope:** Integrating multi-scale radiomic ROI cropping (tibia/fibula shaft detection) with hybrid CNN + GLCM ensembles on multi-center hospital datasets.

---

## 6. Conclusion
All 10 Faculty Requirements (`FR-01`–`FR-10`), 46 unit tests (`tests/`), dual interactive frontends, Docker packaging, and empirical benchmarks are complete and verified for final submission ahead of **22 December 2026**.
