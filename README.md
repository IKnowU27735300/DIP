<div align="center">

# 🦴 OrthoScan AI — Smart X-Ray Cleaning & Image Enhancement App

**Turn dark, grainy, or hard-to-read X-rays into clear, sharp medical images right in your browser.**

[![Live App on Vercel](https://img.shields.io/badge/Live%20Demo-orthoscan--dip.vercel.app-000000?style=for-the-badge&logo=vercel)](https://orthoscan-dip.vercel.app)
[![Tests](https://img.shields.io/badge/Automated%20Tests-48%2F48%20Passing-10b981?style=for-the-badge)](./tests)
[![Course](https://img.shields.io/badge/Course-DSC4019%20Digital%20Image%20Processing-2563eb?style=for-the-badge)](#)

🌐 **Try the Live App:** **[https://orthoscan-dip.vercel.app](https://orthoscan-dip.vercel.app)**  
👤 **Created By:** Anish Inamadar (M.Tech Data Science) • **Target Submission:** 22 December 2026

</div>

---

## ✨ What Does This Project Do?

Hospital and clinic X-ray images often come out **too dark, blurry, noisy, or surrounded by black borders**. **OrthoScan AI** makes it easy for anyone to upload an X-ray (or pick one from the built-in **Tibia & Fibula Bone Fracture** collection), **clean it automatically**, **try different enhancement filters**, and **compare the Before vs. After image side by side** before downloading the improved version.

No coding needed — just upload an image, click a button, drag the comparison slider, and download your enhanced image!

---

## 🛠️ Key Features in Plain Words

| Feature | What It Does for Your Image |
|---|---|
| 🧹 **1. One-Click Image Cleaning** | Automatically crops empty black borders, fixes white/black dust specks, softens grainy noise, and balances overall brightness. Also gives a simple summary of what was cleaned. |
| ✨ **2. 10 Image Enhancement Choices** | Lets you pick the exact fix your image needs — brighten dark shadows, boost bone contrast, sharpen blurry cracks, smooth grain, or invert light/dark areas (**Image Negative**). |
| ↔️ **3. Live Before & After Comparison** | Drag a smooth slider across the image (or switch to **Side-by-Side View**) to clearly see the difference between the original and improved image. |
| 📊 **4. Instant Quality Check & Charts** | Shows a brightness chart (histogram) and clear clarity/quality scores so you know whether the image actually got sharper. |
| 🧠 **5. Smart Quality & Fracture Screening** | Uses trained machine-learning models to rate overall X-ray clarity (`0–100`) and check whether the image looks normal, blurry, noisy, or low-contrast. |
| 💾 **6. Stack & Download** | Clean an image first, send that cleaned image straight into an enhancement filter, and download the final PNG anytime. |

---

## 🎨 The 10 Enhancement Types Included

1. **CLAHE (Smart Local Contrast)** — Brings out hidden bone details in small regions without making the whole picture harsh.
2. **Histogram Equalization** — Spreads out dark and light shades evenly across the full image.
3. **Contrast Stretching** — Pulls dull, washed-out gray tones so bones stand out clearly.
4. **Power-Law Gamma** — Smoothly brightens dark shadows or tones down overly bright spots.
5. **Log Transform** — Reveals faint details hidden inside very dark regions.
6. **Image Negative** — Flips black and white tones (helpful for spotting tiny hairline cracks).
7. **Brightness & Contrast** — Simple manual sliders to make any image lighter, darker, or bolder.
8. **Noise Reduction Filters** — Smooths grainy speckles while keeping bone edges crisp (*Bilateral, Median, Gaussian, Non-Local Means*).
9. **Unsharp / High-Boost Sharpening** — Makes soft or blurry bone outlines look crisper.
10. **Laplacian Sharpening** — Highlights fine edges and fracture lines.

---

## 📁 Dataset & Project Files

- **Bone Fracture Dataset (Tibia & Fibula):** `2,127` real PNG X-rays (`2,000` fracture + `127` normal), stored safely with **Git LFS** (`data/Bone Facture Dataset - Tiba and Fibula.zip`), plus `6` lightweight sample images in `data/samples/` for fast cloud loading.
- **Weekly Progress Reports (PDF):** [`reports/Week 1.pdf`](./reports/Week%201.pdf) through [`reports/Week 7.pdf`](./reports/Week%207.pdf)
- **Final Report:** [`reports/final_report/FINAL_PROJECT_REPORT.md`](./reports/final_report/FINAL_PROJECT_REPORT.md)
- **Notebook & Dataset Sheet:** [`DSC4019_Image_Enhancement.ipynb`](./DSC4019_Image_Enhancement.ipynb) & [`DSC4019_Mini_Project_and_Datasets.xlsx`](./DSC4019_Mini_Project_and_Datasets.xlsx)

---

## 🚀 How to Run It Yourself

### Option A: Open Online (Fastest)
Visit **[https://orthoscan-dip.vercel.app](https://orthoscan-dip.vercel.app)** — the backend and frontend run together inside a Docker container on Vercel.

### Option B: Run Locally on Your Computer
```bash
# 1. Install packages
pip install -r requirements.txt

# 2. Start the main web app
python server.py          # Open http://localhost:5000

# Or open the analytics dashboard
streamlit run app.py      # Open http://localhost:8501
```

### Option C: Run with Docker
```bash
docker compose up --build
```

### Run Automated Checks
```bash
python -m pytest tests/ -v   # 48 / 48 tests passing
```

---

<div align="center">

Made by **Anish Inamadar** • [GitHub](https://github.com/IKnowU27735300) • [LinkedIn](https://www.linkedin.com/in/anish-inamadar-858461303) • [Portfolio](https://resume-nu-red-78.vercel.app/)

</div>
