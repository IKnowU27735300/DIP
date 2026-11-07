# Experiment & Benchmarking Log

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Student:** Anish Inamadar  
**Project:** AI-Based Intelligent Image Processing and Analysis System  

All experiments must identify whether the input is original QBI, processed QBI, or synthetic degradation derived from QBI. Fixed random seed: `42`.

---

## Log Template

| Exp ID | Date | Image Source | Input Type (Original / Processed / Synthetic) | Pipeline / Algorithm Applied | Key Parameters | PSNR (dB) | SSIM | Tenengrad Focus | Runtime (ms) | Artifacts / Output Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | 07-Nov-2026 | Synthetic Fixture | Synthetic Clean vs Corrupted | Ingestion & Integrity Validation | $H=100, W=120, C=3$ | N/A | N/A | Validated | 2.1 ms | `tests/test_acquisition.py` |

---

## Planned Experiment Series
- **Series 1 (Week 2):** Spatial Contrast Enhancement Benchmarks (Original vs. Global HE vs. CLAHE).
- **Series 2 (Week 3):** Spatial Denoising under Controlled Gaussian & Poisson Noise (Gaussian vs. Median vs. Bilateral vs. NLM).
- **Series 3 (Week 3):** Frequency Domain Filter Attenuation & Ringing Analysis (Ideal vs. Butterworth vs. Gaussian Low-Pass).
- **Series 4 (Week 4):** Edge Detection & Morphological Boundary Precision (Sobel vs. Canny vs. Morphological Gradient).
- **Series 5 (Week 5):** Degradation Severity Classification using GLCM + Intensity Moments.
- **Series 6 (Week 6):** Unseen Image Evaluation and Cross-Resolution Runtime Profiling.
