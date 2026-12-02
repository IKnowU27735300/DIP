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

> *"Good morning, Professor. In Week 2, I completed our **Spatial Domain Processing Engine** on the **Tibia & Fibula Bone Fracture X-Ray Dataset**:  
> **First (Topic 1):** I compared **Global HE** against **CLAHE in CIE LAB space**. On low-contrast `fracture/0.png`, Global HE amplified background noise (`11.45 dB` PSNR, `0.692` SSIM), whereas CLAHE lifted fidelity to **`23.43 dB` PSNR (`0.814` SSIM)** in `1.10 ms`.  
> **Second (Topic 2):** I implemented **Gaussian, Median, Box, Bilateral, and Non-Local Means (NLM)** denoising filters alongside **Unsharp Masking** and **Laplacian sharpening**. On noisy `normal/0.png` ($\sigma=20$), the **Bilateral filter** scored best (**`33.98 dB` PSNR, `0.910` SSIM**) because it preserves cortical bone edges.  
> All **22 automated unit tests** pass and both web interfaces are live."*

---

## 📊 Verified Empirical Evidence (`seed=42`)
- **Contrast (`fracture/0.png`):** CLAHE (`23.43 dB`, SSIM `0.814`, Entropy `5.666`) outperformed Global HE (`11.45 dB`, SSIM `0.692`).
- **Denoising (`normal/0.png` resized `407×512`, $\sigma=20$):** Bilateral (`33.98 dB`, SSIM `0.910`, `8.58 ms`) outperformed Gaussian (`32.82 dB`), Median (`32.89 dB`), and NLM (`30.24 dB`).
- **Sharpening (`fracture/0.png`):** Unsharp Masking increased Tenengrad focus `3721.15 -> 7183.20`; Laplacian (`alpha=0.4`) reached `10364.53`.
- **Tests:** `22 / 22` passing (`pytest tests/test_acquisition.py tests/test_preprocessing.py tests/test_enhancement.py -v`).
