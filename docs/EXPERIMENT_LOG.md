# Experiment & Benchmarking Log

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Student:** Anish Inamadar  
**Project:** AI-Based Intelligent Image Processing and Analysis System  

All experiments must identify whether the input is original Tibia & Fibula radiograph, processed radiograph, or synthetic degradation derived from the dataset. Fixed random seed: `42`.

---

## Log Template

| Exp ID | Date | Image Source | Input Type (Original / Processed / Synthetic) | Pipeline / Algorithm Applied | Key Parameters | PSNR (dB) | SSIM | Tenengrad Focus | Runtime (ms) | Artifacts / Output Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | 07-Nov-2026 | Tibia & Fibula (`2,127` PNGs) | Raw Dataset Audit | Ingestion & Inventory Validation | `MAX_IMAGE_DIMENSION=8192` | N/A | N/A | Validated | 2.1 ms | `tests/test_acquisition.py` |
| **EXP-002** | 03-Dec-2026 | `fracture/0.png` (`224×224`) | Synthetic Low-Contrast (`seed=42`) | Global HE vs. CLAHE in LAB Space | Clip Limit = 2.5, Grid = 8x8 | 23.43 dB (CLAHE) / 11.45 dB (HE) | 0.814 (CLAHE) / 0.692 (HE) | 2181.74 | 1.10 ms | `src/enhancement.py` |
| **EXP-003** | 03-Dec-2026 | `normal/0.png` (`407×512`) | Synthetic Gaussian Noise ($\sigma=20$, `seed=42`) | Gaussian vs. Median vs. Bilateral vs. NLM | $d=9, \sigma_c=75, \sigma_s=75$ | 33.98 dB (Bilateral) | 0.910 (Bilateral) | 412.73 | 8.58 ms | `src/enhancement.py` |
| **EXP-003B**| 03-Dec-2026 | `fracture/0.png` (`224×224`) | Raw Original Radiograph | Unsharp Mask vs. Laplacian Sharpening | `amount=1.8`, `alpha=0.4` | N/A (No-Ref) | N/A (No-Ref) | 7183.20 / 10364.53 | 0.87 / 0.34 ms | `src/enhancement.py` |
| **EXP-004** | 08-Dec-2026 | `fracture/0.png` (`224×224`) | Raw Radiograph | All-Pass 2D-FFT & IDFT Reconstruction | Full Spectrum ($H=1$) | MAE `0.204` px | 0.9981 | IDFT Roundtrip | 3.73 ms | `tests/test_frequency.py` |
| **EXP-005** | 08-Dec-2026 | `fracture/0.png` (`224×224`) | Low-Pass Ringing Benchmark | Ideal vs. Butterworth vs. Gaussian LPF | Cutoff $D_0=25$, Order $n=2$ | 30.46 / 31.48 / **32.34 dB** | 0.8911 / 0.9483 / **0.9603** | Zero Ringing in GLPF | 4.2 ms | `src/frequency_analysis.py` |
| **EXP-006** | 08-Dec-2026 | `fracture/0.png` & `normal/0.png` | Multi-Res Subbands | 2D Haar Wavelet Decomposition (DWT) | Level 1 (`LL, LH, HL, HH`) | Conservative | 1.0 (Energy) | LL `99.49%` / `99.99%` | 0.66 / 3.04 ms | `src/frequency_analysis.py` |
| **EXP-007** | 09-Dec-2026 | `fracture/0.png` & `normal/0.png` | Raw Radiographs | Otsu Thresholding + Canny Edge Detection | Otsu auto $T^*$, Canny $(50, 150)$ | N/A | N/A | $T^*=47.0 / 195.0$, Edges `2.47% / 0.42%` | 0.79 / 0.66 ms | `src/segmentation.py` |
| **EXP-008** | 09-Dec-2026 | `normal/0.png` (`407×512`) | Raw Radiograph | Elliptical Opening + Distance-Transform Watershed | `kernel=3×3`, `dist_ratio=0.35` | N/A | N/A | `2` Regions (`max_dist=214.6 px`) | 6.47 ms | `tests/test_segmentation.py` |
| **EXP-009** | 11-Dec-2026 | 40 Standardized X-Rays (`224×224`) | Standardized `20 frac + 20 norm` | Intensity Moments + GLCM Texture + Hu Invariants | 32-level GLCM, 4 angles | N/A | N/A | GLCM Contrast `1.30 / 8.05`, Entropy `5.41 / 5.04` | 3.91 ms | `outputs/feature_tables/tibia_fibula_features_sample.csv` |
| **EXP-010** | 11-Dec-2026 | 50 Parent X-Rays (`seed=42`) | Zero-Leakage 70/30 Split (`140 Train / 60 Test`) | Logistic Regression vs. Random Forest (Quality) | `n_estimators=120`, balanced | Acc **98.33%** vs. 91.67% | Macro-F1 **0.9833** | Top: `grad_laplacian_var (0.1370)` | < 5 ms inf | `outputs/models/quality_classifier.pkl` |
| **EXP-011** | 11-Dec-2026 | 240 Balanced X-Rays (`seed=42`) | Balanced Split (`168 Train / 72 Test`) | Scoped Fracture Screening Random Forest | `n_estimators=150`, standardized `224×224` | Acc 100.0% *(domain caveat)* | Macro-F1 1.000 | Disclosed sharpness domain gap | < 5 ms inf | `outputs/models/fracture_baseline.pkl` |

---

## Planned Experiment Series
- **Series 1 (Week 2):** Spatial Contrast Enhancement Benchmarks (Original vs. Global HE vs. CLAHE).
- **Series 2 (Week 3):** Spatial Denoising under Controlled Gaussian & Poisson Noise (Gaussian vs. Median vs. Bilateral vs. NLM).
- **Series 3 (Week 3):** Frequency Domain Filter Attenuation & Ringing Analysis (Ideal vs. Butterworth vs. Gaussian Low-Pass).
- **Series 4 (Week 4):** Edge Detection & Morphological Boundary Precision (Sobel vs. Canny vs. Morphological Gradient).
- **Series 5 (Week 5):** Degradation Severity Classification using GLCM + Intensity Moments.
- **Series 6 (Week 6):** Unseen Image Evaluation and Cross-Resolution Runtime Profiling.
