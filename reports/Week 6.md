# Weekly Progress Report — Week 6 (13 Dec – 19 Dec 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Review 4 (Final Evaluation, Academic Report & Viva Readiness) — 5 Marks  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Comprehensive Quantitative Benchmarking & Performance Profiling (`src/evaluation.py`)
2. **Topic 2:** Complete Dual-UI Integration (`app.py`, `server.py`, `frontend/`) & Honest Limitation Analysis

---

## 💬 How to Explain Week 6 to Your Professor (30-Second Talk Track)

> *"Good morning, Professor. In Week 6, I completed full **Quantitative Evaluation, Pipeline Latency Profiling, and System Integration** (`src/evaluation.py`):  
> **First (Topic 1):** I implemented Full-Reference metrics (**PSNR, SSIM, MSE, MAE**) for controlled benchmark pairs and No-Reference quality metrics (**Tenengrad focus, Spatial Frequency, Shannon Entropy, RMS Contrast**) for raw clinical radiographs. We profiled all **11 DIP stages** on `fracture/0.png` (`224×224`), proving real-time CPU execution: CLAHE runs in **`0.79 ms`**, Bilateral filtering in **`3.39 ms`**, 2D-FFT + IDFT in **`4.59 ms`**, Canny in **`0.54 ms`**, Watershed in **`1.81 ms`**, and full GLCM+Hu extraction in **`3.91 ms`**.  
> **Second (Topic 2):** I consolidated all 9 interactive modules into Streamlit (`app.py`) and all 8 tabs into our HTML/JS Web + Docker system (`server.py`, `frontend/`), backed by our final academic report and honest limitation analysis.  
> Every module is verified with **46 passing automated unit tests**."*

---

## 📊 Final Quantitative Benchmark Summary (`fracture/0.png` & `normal/0.png`)

| Stage / Experiment | Quantitative Metrics | Latency (`224×224`) | Key Academic Finding |
| :--- | :--- | :---: | :--- |
| **CLAHE (`clip=2.5, 8×8`) vs. Global HE** | PSNR **23.43 dB** vs. 11.45 dB; SSIM **0.814** vs. 0.692 | **0.79 ms** | Prevents dark-air background noise blowout |
| **Bilateral (`d=9`) Denoising ($\sigma=20$)** | PSNR **33.98 dB**, SSIM **0.910** | **3.39 ms** | Outperforms Gaussian (`32.82 dB`) & Median (`32.89 dB`) |
| **2D-FFT Gaussian LPF vs. Ideal LPF** | PSNR **32.34 dB**, SSIM **0.9603** vs. 0.8911 | **4.59 ms** | Smooth Gaussian conjugate eliminates Gibbs ringing |
| **2D Haar Wavelet (DWT)** | LL Energy **99.49%**, Detail **0.51%** | **0.48 ms** | Compact directional bone-edge localization |
| **Otsu & Canny / Morphology / Watershed** | $T^*=47.0 / 195.0$, `2` regions on `normal/0.png` | **0.22–1.81 ms** | Unsupervised segmentation without tuning |
| **GLCM + Moments + Hu Features** | Contrast `1.30 vs 8.05`; 32 numeric descriptors | **3.91 ms** | Compact, interpretable shape & texture signatures |
| **Random Forest Quality Classifier** | **98.33% Accuracy** (`0.9833` Macro F1) | Inference < 5 ms | Beats Logistic Baseline (`91.67%`) with zero leakage |

---

## 🔍 Honest Limitation & Error Disclosures
1. **Cross-Class Source & Imbalance Caveat (`2,000 fracture` vs. `127 normal`):** `normal/` plates originate from high-res `2320×2920+` Grayscale captures whereas `fracture/` plates come as `224×224`/`700×700` RGB images, introducing sharp edge-gradient domain cues beyond pathology alone.
2. **Global Histogram Equalization Failure Mode:** Confirmed empirically (`11.45 dB` PSNR) on orthopedic radiographs due to large dark background spikes near intensity `0`.
3. **Ideal Frequency Filter Ringing:** Confirmed Gibbs spatial ripples (`SSIM = 0.8911`) compared to ringing-free Gaussian (`0.9603`).

---

## 📁 Evidence Files
- Code: `src/evaluation.py`, `outputs/evaluation_results/final_benchmarks.json`
- Tests: `tests/test_evaluation.py` (**46 / 46 cumulative tests passing**)
- Review 4 & Final Report: `reports/weekly_reviews/Review_4_Final.md`, `reports/final_report/FINAL_PROJECT_REPORT.md`
