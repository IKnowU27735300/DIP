# Weekly Progress Report — Week 3 (22 Nov – 28 Nov 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Review 2 (Core DIP Implementation: Spatial & Frequency Domains — `Weeks 01–03 Active`)  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** 2D-FFT Frequency Domain Analysis, Low-/High-Pass Filtering & Gibbs Ringing Analysis (`src/frequency_analysis.py`)
2. **Topic 2:** Multi-Resolution Wavelet Analysis (2D Discrete Haar Wavelet Transform DWT & Energy Compaction) (`src/frequency_analysis.py`)

---

## 💬 How to Explain Week 3 to Your Professor (30-Second Talk Track)

> *"Good morning, Professor. In Week 3, I completed our **Frequency Domain & Wavelet Engine** on the **Tibia & Fibula X-Ray Dataset** for Review 2:  
> **First (Topic 1):** I built the centered **2D-FFT**, **Ideal/Butterworth/Gaussian** Low- and High-Pass filters, and **IDFT reconstruction** (`MAE = 0.20 px`, `SSIM = 0.9981` in `3.73 ms`). At $D_0=25$, **Ideal LPF** caused Gibbs ringing (`MSE = 58.52`, `SSIM = 0.8911`), whereas **Gaussian LPF** achieved zero ringing (`MSE = 37.91`, `PSNR = 32.34 dB`, `SSIM = 0.9603`).  
> **Second (Topic 2):** I implemented a pure-NumPy **2D Haar DWT** decomposing radiographs into `LL`, `LH`, `HL`, and `HH` subbands. On `fracture/0.png`, `99.49%` energy sits in `LL` while the `0.51%` detail bands isolate bone fracture orientations (`0.66 ms`).  
> All **29 unit tests** pass across both dashboards."*

---

## 📊 Verified Empirical Evidence on Tibia & Fibula Radiographs
- **All-Pass IDFT (`fracture/0.png`):** `MAE = 0.204 px`, `SSIM = 0.99814` (`3.73 ms`).
- **Gibbs Ringing (`fracture/0.png`, $D_0=25, n=2$):** Ideal (`MSE=58.52, PSNR=30.46 dB, SSIM=0.8911`) vs. Butterworth (`MSE=46.29, PSNR=31.48 dB, SSIM=0.9483`) vs. Gaussian (`MSE=37.91, PSNR=32.34 dB, SSIM=0.9603`).
- **2D Haar DWT:** `fracture/0.png` (`224×224`) -> `LL=99.49%`, `Details=0.51%` (`0.66 ms`); `normal/0.png` (`407×512`) -> `LL=99.99%`, `Details=0.01%` (`3.04 ms`).
- **Unit Tests:** `29 / 29` passing (`pytest tests/test_acquisition.py tests/test_preprocessing.py tests/test_enhancement.py tests/test_frequency.py -v`).
