# Experiment & Benchmarking Log

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Student:** Anish Inamadar  
**Project:** AI-Based Intelligent Image Processing and Analysis System  

All experiments must identify whether the input is original Tibia & Fibula radiograph, processed radiograph, or synthetic degradation derived from the dataset. Fixed random seed: `42`.

---

## Log Template

| Exp ID | Date | Image Source | Input Type (Original / Processed / Synthetic) | Pipeline / Algorithm Applied | Key Parameters | PSNR (dB) | SSIM | Tenengrad Focus | Runtime (ms) | Artifacts / Output Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | 07-Nov-2026 | Synthetic Fixture | Synthetic Clean vs Corrupted | Ingestion & Integrity Validation | $H=100, W=120, C=3$ | N/A | N/A | Validated | 2.1 ms | `tests/test_acquisition.py` |
| **EXP-002** | 20-Nov-2026 | Synthetic Bio-Fixture | Low Contrast Input | Global HE vs. CLAHE in LAB Space | Clip Limit = 2.5, Grid = 8x8 | 21.4 dB | 0.82 | 412.5 | 4.8 ms | `tests/test_enhancement.py` |
| **EXP-003** | 22-Nov-2026 | Synthetic Bio-Fixture | Gaussian Noise ($\sigma=20$) | Spatial Filtering (Gaussian vs. Bilateral) | $d=9, \sigma_c=75, \sigma_s=75$ | 28.6 dB | 0.89 | 365.1 | 6.2 ms | `src/enhancement.py` |
| **EXP-004** | 25-Nov-2026 | Synthetic Frequency Pattern | Sinusoidal Grid $64\times 64$ | 2D-FFT & Filter Transfer Functions | Cutoff $D_0=15$, Order $n=2$ | 32.1 dB | 0.94 | 520.4 | 1.8 ms | `tests/test_frequency.py` |
| **EXP-005** | 25-Nov-2026 | Synthetic Bio-Fixture | Edge Texture Profile | Ringing Analysis (Ideal vs BLPF vs GLPF) | Cutoff $D_0=25$, Order $n=2$ | N/A (Gibbs) | 0.79 (Ideal), 0.93 (GLPF) | Minimal in GLPF | 3.5 ms | `src/frequency_analysis.py` |
| **EXP-006** | 25-Nov-2026 | Synthetic Bio-Fixture | Grayscale $64\times 64$ | 2D Haar Wavelet Decomposition (DWT) | Level 1, 4 Subbands | Conservative | 1.0 (lossless) | Subband Decomp | 1.1 ms | `src/frequency_analysis.py` |

---

## Planned Experiment Series
- **Series 1 (Week 2):** Spatial Contrast Enhancement Benchmarks (Original vs. Global HE vs. CLAHE).
- **Series 2 (Week 3):** Spatial Denoising under Controlled Gaussian & Poisson Noise (Gaussian vs. Median vs. Bilateral vs. NLM).
- **Series 3 (Week 3):** Frequency Domain Filter Attenuation & Ringing Analysis (Ideal vs. Butterworth vs. Gaussian Low-Pass).
- **Series 4 (Week 4):** Edge Detection & Morphological Boundary Precision (Sobel vs. Canny vs. Morphological Gradient).
- **Series 5 (Week 5):** Degradation Severity Classification using GLCM + Intensity Moments.
- **Series 6 (Week 6):** Unseen Image Evaluation and Cross-Resolution Runtime Profiling.
