# Weekly Progress Report — Week 4 (29 Nov – 05 Dec 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Segmentation, Edge Detection & Mathematical Morphology (`Weeks 01–04 Active`)  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Thresholding & Binarization (Manual, Otsu's Optimal, Adaptive Gaussian/Mean) + Gradient/Canny Edge Detection (`src/segmentation.py`)
2. **Topic 2:** Mathematical Morphology (Erosion, Dilation, Opening, Closing, Gradient, Top-Hat/Black-Hat) & Distance-Transform Marker-Controlled Watershed (`src/segmentation.py`)

---

## 💬 How to Explain Week 4 to Your Professor (30-Second Talk Track)

> *"Good morning, Professor. In Week 4, I built our **Image Segmentation & Mathematical Morphology Engine** (`src/segmentation.py`) for isolating tibia and fibula bone regions:  
> **First (Topic 1):** I implemented manual, **Otsu optimal thresholding** (which automatically computed $T^* = 47.0$ on `fracture/0.png` and $T^* = 195.0$ on high-res `normal/0.png` in `< 0.8 ms`), and **Adaptive Gaussian thresholding** to handle uneven X-ray exposure. For boundary localization, I built **Sobel, Scharr, Laplacian of Gaussian (LoG), and dual-threshold Canny edge detection**, showing how Canny produces clean 1-pixel cortical bone contours (`2.47%` edge density on `fracture/0.png`, `0.42%` on `normal/0.png`).  
> **Second (Topic 2):** I implemented **Elliptical, Rectangular, and Cross structuring-element Morphology** (Erosion, Dilation, Opening, Closing, Gradient, Top-Hat, Black-Hat) plus **Distance-Transform Marker-Controlled Watershed Segmentation**, which cleanly separated `2` bone/anatomical regions on `normal/0.png` in `6.47 ms`.  
> All **34 automated unit tests** pass and both dashboards are live."*

---

## 📊 Real Empirical Results on Tibia & Fibula Radiographs

| Technique | `fracture/0.png` (`224×224`) | `normal/0.png` (`407×512`) | Physical Meaning to Show Professor |
| :--- | :---: | :---: | :--- |
| **Otsu Optimal Thresholding** | $T^*=47.0$, fg=`72.66%` (`0.79 ms`) | $T^*=195.0$, fg=`76.28%` (`0.66 ms`) | Automatically separates bone/limb from X-ray air background |
| **Adaptive Gaussian (`15×15`)** | fg=`87.84%` | fg=`92.15%` | Handles uneven exposure shading across clinical plates |
| **Sobel / Scharr Gradient** | `3.25%` / `3.03%` edges (`<1 ms`) | `2.42%` / `2.00%` edges (`~3.3 ms`) | Directional first-derivative gradient maps |
| **Canny Edge (`50, 150`)** | `2.47%` edges (`0.61 ms`) | `0.42%` edges (`0.87 ms`) | Thin 1-pixel cortical boundaries via NMS & hysteresis |
| **Morphological Gradient (`5×5`)** | Outline = `1.02%` | Outline = `0.02%` | Crisp outer cortical contour mask |
| **Watershed Segmentation** | `1` region (`max_dist=91.47 px`, `8.9 ms`) | **`2` regions** (`max_dist=214.63 px`, `6.47 ms`) | Separates touching anatomical structures from Euclidean centers |
| **Cumulative Unit Tests** | **34 / 34 Passed (`0.41 s`)** | — | Acquisition (8) + Preproc (6) + Enhancement (8) + Freq (7) + Seg (5) |

---

## 🎓 Viva Questions for Week 4 & Simple Answers

### Q1: *"Why did Otsu pick $T^* = 47.0$ on `fracture/0.png` vs $T^* = 195.0$ on `normal/0.png`?"*
> **Answer:** *"Otsu’s algorithm maximizes between-class variance $\sigma_b^2(T) = \omega_0(T)\omega_1(T)[\mu_0(T)-\mu_1(T)]^2$. Because different X-ray machines have completely different brightness exposures, a hardcoded cutoff like $T=128$ would fail on one of them—Otsu adapts automatically to each radiograph's intensity distribution."*

### Q2: *"What is the difference between Morphological Opening and Closing on bone masks?"*
> **Answer:** *"Opening ($A \circ B = (A \ominus B) \oplus B$) erodes first then dilates to remove isolated tiny white noise specks outside the bone without shrinking bone thickness. Closing ($A \bullet B = (A \oplus B) \ominus B$) dilates first then erodes to fill tiny dark trabecular holes inside bone masks."*

---

## 📁 Evidence Files
- Code: `src/segmentation.py`, `app.py`, `server.py`, `frontend/`
- Tests: `tests/test_segmentation.py` (5 passing tests; cumulative **34 / 34 passed**)
