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

> *"Good morning, Professor. In Week 3, I completed our **Frequency Domain Analysis** and **Wavelet Decomposition** engine (`src/frequency_analysis.py`) on the **Tibia & Fibula Bone Fracture X-Ray Dataset** for Review 2:  
> **First (Topic 1):** I implemented the centered **2D-FFT**, **Ideal, Butterworth, and Gaussian** Low-/High-Pass filters, and **Inverse DFT (IDFT)** spatial reconstruction, which achieves nearly lossless fidelity (`MAE = 0.20 px`, `SSIM = 0.9981` in `3.73 ms` on `fracture/0.png`). When comparing Low-Pass filters at cutoff $D_0 = 25$ px, the **Ideal filter** caused Gibbs ringing ripples (`MSE = 58.52`, `SSIM = 0.8911`), whereas the **Gaussian filter** eliminated spatial ringing (`MSE = 37.91`, **`PSNR = 32.34 dB`, `SSIM = 0.9603`**).  
> **Second (Topic 2):** I built a pure-NumPy **2D Discrete Haar Wavelet Transform (DWT)** decomposing radiographs into `LL`, `LH`, `HL`, and `HH` subbands. On `fracture/0.png`, **`99.49%`** of energy sits in the smooth `LL` approximation, while the compact **`0.51%`** detail energy isolates directional horizontal, vertical, and diagonal cortical bone edges (`0.66 ms`).  
> All **29 automated unit tests** pass and both dashboards are live."*

---

## 🔍 Topic 1: 2D-FFT Spectral Analysis & Gibbs Ringing

### What It Means in Simple Words:
Instead of looking at X-ray pixels on a spatial grid $(x, y)$, the 2D Fourier Transform maps the radiograph into frequencies $(u, v)$:
- **Low Frequencies (Center):** Broad bone shaft body, soft tissue gradients, overall background brightness.
- **High Frequencies (Outer Region):** Sharp cortical bone borders, hairline fracture cracks, and fine quantum X-ray noise.

### What We Built:
1. **2D-FFT & Zero-Frequency Centering (`compute_2d_fft`):**
   - Maps spatial intensities via `fft2` and centers DC $(0, 0)$ to $(M/2, N/2)$ via `fftshift`.
   - Computes log-compressed magnitude spectrum $S(u, v) = \log(1 + |F(u, v)|)$ and phase spectrum $\Phi(u, v) \in [-\pi, \pi]$.
2. **Transfer Functions (`create_frequency_filter` & `apply_frequency_filter`):**
   - **Low-Pass Filter (LPF):** Suppresses high-frequency X-ray mottle.
   - **High-Pass Filter (HPF):** $H_{\text{HP}} = 1 - H_{\text{LP}}$, removing smooth soft tissue to highlight cortical bone edges.
3. **Gibbs Ringing Comparison (`analyze_ringing_artifacts`):**
   - **Ideal LPF:** Abrupt box cutoff creates 2D sinc sidelobes and visible ripples around bone edges.
   - **Butterworth LPF ($n=2$):** Smooth sigmoid transition reducing ringing.
   - **Gaussian LPF:** Smooth exponential bell curve—its inverse Fourier transform is also Gaussian with **zero sidelobes** and **zero ringing**.
4. **Spatial Reconstruction (`reconstruct_idft`):** Restores filtered frequency spectra back into spatial images via `ifftshift` + `ifft2`.

---

## 🔍 Topic 2: Multi-Resolution Wavelet Analysis (2D Haar DWT)

### What It Means in Simple Words:
The Fourier Transform tells us *what* frequencies are present globally, but loses *where* a fracture sits in space. The 2D Haar Wavelet Transform splits the radiograph into four spatial-frequency subbands so we retain both direction and location.

### What We Built (`haar_wavelet_decompose_2d`):
- **LL (Approximation):** Low-pass horizontal & vertical smooth anatomical bone shape (`99.49%` energy on `fracture/0.png`, `99.99%` on `normal/0.png`).
- **LH (Horizontal Details):** Isolates horizontal bone structures.
- **HL (Vertical Details):** Isolates vertical tibia/fibula shaft borders.
- **HH (Diagonal Details):** Highlights oblique fracture lines and fine trabecular texture (`0.51%` detail energy on `fracture/0.png` vs `0.01%` on smooth `normal/0.png`).

---

## 📊 Real Benchmark Results on Tibia & Fibula Radiographs

| Experiment / Filter Test | Measured Quantitative Result | Physical Meaning to Show Professor |
| :--- | :---: | :--- |
| **All-Pass IDFT (`fracture/0.png`)** | **MAE `0.204` px, SSIM `0.99814` (`3.73 ms`)** | Near-lossless round-trip spatial reconstruction |
| **Ideal LPF ($D_0=25$, `fracture/0.png`)** | MSE `58.52`, PSNR `30.46 dB`, SSIM `0.8911` | Abrupt cutoff induces Gibbs spatial ringing |
| **Butterworth LPF ($D_0=25, n=2$)** | MSE `46.29`, PSNR `31.48 dB`, SSIM `0.9483` | Controlled roll-off reduces ripple distortion |
| **Gaussian LPF ($D_0=25$)** | **MSE `37.91`, PSNR `32.34 dB`, SSIM `0.9603`** | **Best structural fidelity, zero ringing** |
| **2D Haar DWT (`fracture/0.png`)** | **LL `99.49%`, Details `0.51%` (`0.66 ms`)** | Captures cortical fracture edges in compact detail bands |
| **2D Haar DWT (`normal/0.png`, `407×512`)** | **LL `99.99%`, Details `0.01%` (`3.04 ms`)** | Smooth clinical bone shafts concentrate energy in LL |
| **Cumulative Automated Unit Tests** | **29 / 29 Passed (`0.79 s`)** | Acquisition (8) + Preprocessing (6) + Enhancement (8) + Frequency (7) |

---

## 🎓 Viva Questions for Week 3 & Simple Answers

### Q1: *"What causes ringing artifacts (Gibbs phenomenon) in frequency filtering?"*
> **Answer:** *"Sharp discontinuities in the frequency filter $H(u, v)$ (like an Ideal Low-Pass Filter) transform into a 2D sinc function ($\sin(x)/x$) in the spatial domain. Its oscillating sidelobes ripple around sharp bone edges (`MSE = 58.52`, `SSIM = 0.8911`). A Gaussian LPF stays Gaussian in both frequency and space, eliminating sidelobes and ringing (`MSE = 37.91`, `SSIM = 0.9603`)."*

### Q2: *"Why does the LL subband hold over 99% of the energy in bone X-rays?"*
> **Answer:** *"Clinical radiographs are dominated by smooth intensity transitions (dark background, soft tissue, and solid bone marrow), which are low-frequency components captured by `LL`. High-frequency changes—sharp cortical edges, fracture cracks, and noise—occupy a very small pixel fraction (`0.51%` in `fracture/0.png`), making wavelets highly effective for localized multi-scale edge features."*

---

## 📁 Evidence Files
- Code: `src/frequency_analysis.py`, `src/visualization.py`, `app.py`, `server.py`, `frontend/`
- Tests: `tests/test_frequency.py` (7 passing tests; cumulative **29 / 29 passed**)
- Deliverables: `reports/interim_report/INTERIM_REPORT.md`, `reports/weekly_reviews/Review_2_Core_DIP.md`
