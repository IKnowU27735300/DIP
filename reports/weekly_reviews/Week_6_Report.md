# Weekly Progress Report — Week 6 (13 Dec – 19 Dec 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Review 4 (Final Evaluation, Academic Report & Viva Readiness) — 5 Marks  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Full-Reference (`PSNR/SSIM`), No-Reference (`Tenengrad/Entropy/SF`) & 11-Stage Latency Profiling (`src/evaluation.py`)
2. **Topic 2:** Unified Web + Streamlit Integration & Honest Limitation Analysis

---

## 📊 Key Evidence Summary
- **All 11 DIP Stages Profiled (`224×224`):** Sub-5ms execution per filter (`CLAHE 0.79 ms`, `Bilateral 3.39 ms`, `2D-FFT 4.59 ms`, `Otsu 0.22 ms`, `Watershed 1.81 ms`, `Features 3.91 ms`).
- **Artifacts Saved:** `outputs/evaluation_results/final_benchmarks.json` & `outputs/feature_tables/tibia_fibula_features_sample.csv`.
- **Unit Tests:** `46 / 46` passing (`python -m pytest tests/ -v`).
