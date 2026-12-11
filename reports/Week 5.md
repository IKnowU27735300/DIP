# Weekly Progress Report — Week 5 (06 Dec – 12 Dec 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Review 3 (Analysis, Feature Extraction & Intelligent Analytics) — 5 Marks  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Multi-Scale Feature Extraction (Statistical Moments, GLCM Haralick Textures, Contour & Hu Invariant Moments) (`src/feature_extraction.py`)
2. **Topic 2:** Zero-Leakage Intelligent Analytics & Screening Baselines (`src/intelligent_analytics.py`)

---

## 💬 How to Explain Week 5 to Your Professor (30-Second Talk Track)

> *"Good morning, Professor. In Week 5, I built our **Feature Extraction and Intelligent Analytics Pipeline** (`src/feature_extraction.py`, `src/intelligent_analytics.py`) on the **Tibia & Fibula X-Ray Dataset** for Review 3:  
> **First (Topic 1):** I implemented our multi-scale **Feature Extraction Engine**, computing 25+ interpretable DIP descriptors per radiograph: (1) **1st–4th Order Statistical Moments & Entropy**; (2) **GLCM Haralick Textures** (contrast, dissimilarity, homogeneity, energy, correlation, ASM across 4 angles); and (3) **Shape & 7 Hu Invariant Moments** invariant to rotation and scaling.  
> **Second (Topic 2):** Using those features, I trained a zero-leakage **Quality Degradation Classifier** (Clean vs. Gaussian Noise vs. Optical Blur vs. Low-Contrast) by splitting at the *parent image level* first (`140` train / `60` test). Our **Random Forest** achieved **`98.33%` accuracy (`0.9833` Macro-F1)** vs. **`91.67%`** for Logistic Regression, driven by Laplacian variance and GLCM correlation/homogeneity. I also built a balanced **Fracture vs. Normal baseline**, while honestly documenting the acquisition-source sharpness domain gap (`Tenengrad 3125 vs. 19366`).  
> All **46 unit tests** pass and live CSV export + ML inference work across both web UIs."*

---

## 📊 Real Empirical Results on Tibia & Fibula Radiographs (`seed=42`)

### A. Feature Extraction Summary (`20 fracture` + `20 normal` Standardized `224×224` Grayscale)
| Class | GLCM Contrast | GLCM Homogeneity | Shannon Entropy | Tenengrad Focus |
| :--- | :---: | :---: | :---: | :---: |
| **`fracture` (n=20)** | `1.3003` | `0.9080` | `5.4133` bits | `3125.53` |
| **`normal` (n=20)** | `8.0531` | `0.8977` | `5.0382` bits | `19366.53` |

### B. Zero-Leakage Quality Degradation Classifier (`140 Train / 60 Held-Out Test`)
| Model | Accuracy | Balanced Accuracy | Macro F1-Score | Top Feature Importances (RF) |
| :--- | :---: | :---: | :---: | :--- |
| Logistic Regression Baseline | `91.67%` | `0.9167` | `0.9157` | Scaled linear baseline |
| **Random Forest Classifier (`n=120`)** | **`98.33%`** | **`0.9833`** | **`0.9833`** | `grad_laplacian_var` (`0.1370`), `glcm_correlation` (`0.1194`), `glcm_homogeneity` (`0.1155`) |

### C. Scoped Fracture Screening Baseline & Honest Domain Caveat (`168 Train / 72 Balanced Test`)
- Standardized all inputs to `224×224` grayscale (`standardize_for_analytics`), trained balanced Random Forest (`150` trees): **`100.0%` held-out accuracy (`36/36 Normal`, `36/36 Fracture`)**.
- **Academic Integrity Disclosure:** Because `normal/` source plates originate as high-res `2320×2920+` clinical Grayscale X-rays whereas `fracture/` plates originate as pre-cropped `224×224` / `700×700` RGB PNGs, `normal` radiographs retain inherently higher edge gradient energy even after resizing. Reporting this acquisition domain shift transparently demonstrates rigorous M.Tech methodology.

---

## 🎓 Viva Questions for Week 5 & Simple Answers

### Q1: *"What are Hu Moments, and why are they considered invariant?"*
> **Answer:** *"Hu Moments are 7 nonlinear combinations of normalized central image moments proven mathematically by Ming-Kuei Hu (1962) to remain constant under 2D translation, uniform scaling, rotation, and reflection—ideal for bone mask geometry regardless of patient leg positioning on the X-ray detector."*

### Q2: *"How did you guarantee zero data leakage in classifier evaluation?"*
> **Answer:** *"We enforced strict parent-radiograph train/test partitioning (`70% / 30%`, `seed=42`) BEFORE applying synthetic degradations or extracting features. No degraded copy of a test parent X-ray ever enters the training split."*

---

## 📁 Evidence Files
- Code: `src/feature_extraction.py`, `src/intelligent_analytics.py`, `outputs/feature_tables/tibia_fibula_features_sample.csv`
- Tests: `tests/test_features.py`, `tests/test_analytics.py` (cumulative **46 / 46 tests passing**)
- Review 3 Package: `reports/weekly_reviews/Review_3_Integration.md`
