# Weekly Progress Report — Week 2 (15 Nov – 21 Nov 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Core Spatial Enhancement & Filtering Engine (`Weeks 01–02 Active`)  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Spatial Contrast Enhancement (Global Histogram Equalization vs. CLAHE in CIE LAB Color Space & Point Transforms) (`src/enhancement.py`)
2. **Topic 2:** Spatial Noise Reduction (Bilateral, NLM, Gaussian, Median) & Bone-Edge Sharpening (`src/enhancement.py`)

---

## 💬 How to Explain Week 2 to Your Professor (30-Second Talk Track)

> *"Good morning, Professor. In Week 2, I completed our **Spatial Domain Processing Engine** on the **Tibia & Fibula Bone Fracture X-Ray Dataset**, focusing on two core challenges:  
> **First (Topic 1):** I compared **Global Histogram Equalization** against **CLAHE (Contrast Limited Adaptive Histogram Equalization)**. On low-contrast `fracture/0.png` X-rays, Global HE dropped PSNR down to `11.45 dB` (`SSIM = 0.692`) because it stretched the large dark air background and amplified background noise. **CLAHE (`clip=2.5`, `8x8` tiles)** fixed this completely by clipping local peaks and equalizing only the Luminance ($L^*$) channel in CIE LAB space, lifting recovery to **`23.43 dB` PSNR (`SSIM = 0.814`)** and raising entropy to **`5.666` bits** in `1.1 ms`.  
> **Second (Topic 2):** I implemented **Gaussian, Median, Box, Edge-Preserving Bilateral, and Non-Local Means (NLM)** denoising filters, along with **Unsharp Masking** and **Laplacian sharpening**. On clinical `normal/0.png` X-rays corrupted with $\sigma=20$ Gaussian noise, the **Bilateral filter** achieved the highest restoration (**`33.98 dB` PSNR, `0.910` SSIM**) because it smooths noise inside soft tissue while stopping at sharp cortical bone edges. Meanwhile, Unsharp Masking and Laplacian sharpening nearly doubled/tripled Tenengrad bone edge focus (`3721 -> 7183` / `10364`).  
> Both modules are live in our Streamlit and HTML/JS web dashboards, with all **22 unit tests** passing."*

---

## 🔍 Topic 1: Spatial Contrast Enhancement (Global HE vs. CLAHE)

### What It Means in Simple Words:
Orthopedic radiographs have huge dark air regions surrounding bright bone structures. Stretching contrast globally makes dark air noisy and washes out fine fracture cracks.

### What We Built (`src/enhancement.py`):
1. **Point Transformations:**
   - **Linear Brightness/Contrast (`adjust_brightness_contrast`):** $g(x, y) = \alpha \cdot f(x, y) + \beta$.
   - **Power-Law Gamma LUT (`apply_gamma_correction`):** $s = 255 \cdot (r / 255)^\gamma$ ($\gamma < 1.0$ brightens faint trabecular details).
2. **Global Histogram Equalization (`equalize_histogram`):**
   - Stretches the cumulative distribution function globally. Tested on low-contrast `fracture/0.png`, it blew up the background gradient (`Tenengrad = 12030.60`) and degraded SSIM (`0.692`).
3. **CLAHE in CIE LAB Space (`apply_clahe`):**
   - Splits the X-ray into $8 \times 8$ contextual tiles, clips histogram peaks at `clip_limit=2.5`, and equalizes *only* the lightness ($L^*$) channel so color-encoded fracture images suffer zero false color shifts.

---

## 🔍 Topic 2: Spatial Denoising (Bilateral / NLM) & Sharpening

### What It Means in Simple Words:
Medical X-rays suffer from quantum mottle graininess. A normal blur (Gaussian) removes graininess *but* blurs hairline bone fractures. An edge-preserving filter removes noise inside flat tissue while keeping the fracture line sharp.

### What We Built (`src/enhancement.py`):
1. **Gaussian, Median & Box Filters (`apply_spatial_filter`):** Baseline spatial smoothing and impulse-noise rejection.
2. **Edge-Preserving Bilateral Filter (`filter_type="bilateral"`):**
   - Combines spatial distance weight $\exp(-(\Delta x^2 + \Delta y^2) / 2\sigma_d^2)$ with photometric intensity similarity $\exp(-\|I(x)-I(y)\|^2 / 2\sigma_r^2)$.
   - Across cortical bone borders where intensity jumps sharply, intensity weight drops near zero—leaving the fracture edge unblurred!
3. **Non-Local Means Denoising (`filter_type="nlm"`):** Searches similar $7 \times 7$ patches across a $21 \times 21$ window to preserve subtle bone texture.
4. **High-Boost Unsharp Masking (`apply_unsharp_mask`) & Laplacian (`apply_laplacian_sharpening`):** Boosts high-frequency bone boundaries using a noise-thresholded unsharp mask or 2nd-order Laplacian derivative.

---

## 📊 Real Benchmark Results on Tibia & Fibula Radiographs (`seed=42`)

### A. Contrast Enhancement on Synthetic Low-Contrast `fracture/0.png` (`224×224` px)
| Method | PSNR (dB) | SSIM | Tenengrad Focus | Shannon Entropy | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Low-Contrast Input | 21.65 dB | 0.788 | 750.72 | 4.839 bits | Baseline |
| Power-Law Gamma ($\gamma=0.6$) | 15.23 dB | 0.733 | 764.32 | 4.820 bits | 0.77 ms |
| Global Histogram Equalization | 11.45 dB | 0.692 | 12030.60 | 4.780 bits | 0.14 ms |
| **CLAHE (`clip=2.5`, `8x8` tiles)** | **23.43 dB** | **0.814** | **2181.74** | **5.666 bits** | **1.10 ms** |

### B. Spatial Denoising on `normal/0.png` (Proportionally Resized `407×512`, Gaussian Noise $\sigma=20$)
| Method | PSNR (dB) | SSIM | Tenengrad Focus | Runtime |
| :--- | :---: | :---: | :---: | :---: |
| Noisy X-Ray Input ($\sigma=20$) | 23.23 dB | 0.226 | 8023.64 | Baseline |
| Gaussian Blur (`k=5, sigma=1.5`) | 32.82 dB | 0.848 | 722.58 | 1.09 ms |
| Median Filter (`k=5`) | 32.89 dB | 0.778 | 979.18 | 1.11 ms |
| **Bilateral Filter (`d=9, 75/75`)** | **33.98 dB** | **0.910** | **412.73** | **8.58 ms** |
| Non-Local Means (`h=12`) | 30.24 dB | 0.757 | 1965.76 | 200.93 ms |

### C. Edge Sharpening on Raw `fracture/0.png` (No-Reference Focus)
| Method | Tenengrad Focus Index | Shannon Entropy | Runtime |
| :--- | :---: | :---: | :---: |
| Original `fracture/0.png` | 3721.15 | 5.796 bits | Baseline |
| Unsharp Masking (`amt=1.8, thresh=3`) | **7183.20** (+93%) | 5.775 bits | 0.87 ms |
| Laplacian Sharpening (`alpha=0.4, k=3`) | **10364.53** (+178%) | 5.873 bits | 0.34 ms |

---

## 🎓 Viva Questions for Week 2 & Simple Answers

### Q1: *"Why did Global HE perform worse than CLAHE on Tibia & Fibula X-rays?"*
> **Answer:** *"In `fracture/0.png`, large dark air regions around the leg create a huge histogram spike near zero. Global HE stretches that dark background across the gray scale (`PSNR = 11.45 dB`), making background noise loud and harsh. CLAHE clips local tile histograms at `clip_limit=2.5` and restricts equalization locally, improving structural fidelity (`SSIM = 0.814`, `PSNR = 23.43 dB`) while keeping backgrounds dark."*

### Q2: *"Why did the Bilateral filter achieve the highest SSIM (`0.910`) on noisy bone radiographs?"*
> **Answer:** *"Gaussian blur smooths strictly by pixel distance, blurring cortical bone borders. Bilateral filtering multiplies spatial closeness by intensity similarity—across a sharp bone boundary, the intensity difference is large so averaging drops toward zero, preserving clean bone edges (`33.98 dB` PSNR, `0.910` SSIM) while removing mottle inside soft tissue."*

---

## 📁 Evidence Files
- Code: `src/enhancement.py`, `src/preprocessing.py`, `app.py`, `server.py`, `frontend/`
- Tests: `tests/test_acquisition.py`, `tests/test_preprocessing.py`, `tests/test_enhancement.py` (**22 / 22 passing**)
