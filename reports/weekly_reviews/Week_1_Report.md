# Weekly Progress Report — Week 1 (7 Nov – 14 Nov 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Primary Dataset:** **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-Rays)  
**Milestone:** Review 1 (Proposal & Dataset Plan) — 5 Marks  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Image Acquisition, Multi-Format Validation & Metadata Extraction (`src/acquisition.py`)
2. **Topic 2:** Preprocessing, Color Space Conversions (`RGB` $\leftrightarrow$ `Gray`/`HSV`/`LAB`/`YCrCb`) & Aspect-Ratio Resizing (`src/preprocessing.py`)

---

## 💬 How to Explain Week 1 to Your Professor (30-Second Talk Track)

> *"Good morning, Professor. In Week 1, I completed the foundation of our project on the **Tibia & Fibula Bone Fracture X-Ray Dataset** (`2,127` radiographs total: `2,000` fracture and `127` normal):  
> **First (Topic 1):** I built the **Image Acquisition & Ingestion Engine**. While auditing the dataset, I discovered an important challenge: the `fracture` images are `224x224` or `700x700` 3-channel RGB PNGs, whereas the `normal` images are high-resolution 1-channel Grayscale radiographs going all the way up to `4248x4909` pixels! So I configured our validator to support up to `8192 px`, reject corrupted headers gracefully, enforce a `50 MB` limit, and extract dimensions, channel depth, dynamic range, and class-wise inventory automatically.  
> **Second (Topic 2):** I built the **Color Space Standardization & Resizing Engine**. It converts any radiograph between RGB, Grayscale, HSV, LAB, and YCrCb, splits out individual channels so we can inspect them, and performs **aspect-ratio preserving resizing** so tibia and fibula bone shapes never get squished or distorted.  
> Both modules are live in our web frontend and Streamlit dashboard, and all **14 Week-1 unit tests** pass."*

---

## 🔍 Topic 1: Image Acquisition, Class Audit & Metadata Extraction

### What We Built & Discovered:
1. **File Validator (`validate_image_file`):** Validates extensions (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`), blocks empty or >50MB files, and supports high-resolution radiographs up to `8192 px`.
2. **Safe Image Loader (`load_image`):** Decodes images into canonical `uint8` NumPy arrays and raises `ImageAcquisitionError` on corrupted files.
3. **Class-Aware Dataset Scanner (`scan_dataset_inventory`):** Verified `2,000 fracture` RGB PNGs + `127 normal` high-res Grayscale PNGs (`349.52 MB` total, `0` corrupt files).
4. **Metadata Extraction (`extract_metadata`):** Measures width, height, channels, color mode, min/max/mean/std intensity, aspect ratio, and memory size.

---

## 🔍 Topic 2: Color Space Conversions, Channel Decomposition & Proportional Resizing

1. **Multi-Color Space Converter (`convert_color_space`) & Channel Splitter (`decompose_channels`):** Converts between **RGB, Grayscale, HSV, LAB, and YCrCb** and exposes individual 2D channel maps.
2. **Aspect-Ratio Preserving Resizer (`resize_image`):** Scales proportionally via $\text{Scale} = \min(W_{\text{target}}/W_{\text{orig}}, H_{\text{target}}/H_{\text{orig}})$ so tibia/fibula bone anatomy is preserved.
3. **Dynamic Range Normalizer (`normalize_dynamic_range`):** Normalizes X-ray exposure via Min-Max `[0, 255]` scaling or Z-score standardization.

---

## 📊 Key Evidence Summary
- **Week 01 Unit Tests:** **14 / 14 passed** (`pytest tests/test_acquisition.py tests/test_preprocessing.py -v`)
- **Dataset Verified:** `2,127` PNGs (`2,000 fracture`, `127 normal`, `0` unreadable)
- **Evidence Files:** `config.py`, `src/acquisition.py`, `src/preprocessing.py`, `app.py`, `server.py`, `frontend/`, `docs/DATASET_CARD.md`
