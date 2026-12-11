# Weekly Progress Report — Week 5 (06 Dec – 12 Dec 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Review 3 (Analysis, Feature Extraction & Intelligent Analytics) — 5 Marks  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Multi-Scale Feature Extraction (Intensity Moments, GLCM Haralick Textures, Shape & 7 Hu Invariants) (`src/feature_extraction.py`)
2. **Topic 2:** Zero-Leakage Intelligent Quality Classifier (`98.33%`) & Scoped Fracture Baseline (`src/intelligent_analytics.py`)

---

## 💬 30-Second Talk Track for Professor
> *"In Week 5, I built our Feature Extraction & Analytics engine (`src/feature_extraction.py`, `src/intelligent_analytics.py`). We extract 1st–4th order moments, GLCM texture (`contrast`, `homogeneity`, `correlation`, `energy`), and rotation/scale-invariant Hu Moments. Using a strict parent-level train/test split (`seed=42`), our Random Forest Quality Classifier hit **`98.33%` accuracy (`0.9833` F1)** on unseen Tibia & Fibula X-rays vs. **`91.67%`** for Logistic Regression, and we honestly documented acquisition domain differences in our scoped fracture baseline. All **46 unit tests** pass."*

---

## 📊 Key Evidence Summary
- **Quality Degradation Classifier (`140 Train / 60 Test`):** Random Forest **`98.33%`** vs. Logistic Regression **`91.67%`** (Top feature: `grad_laplacian_var = 0.1370`).
- **Feature Table Export:** `outputs/feature_tables/tibia_fibula_features_sample.csv` (`40` standardized radiographs × `34` columns).
- **Tests:** `tests/test_features.py` + `tests/test_analytics.py` passing (`46 / 46` cumulative).
