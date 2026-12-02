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

### What It Means in Simple Words:
Before analyzing bone fractures, a medical imaging system must safely open X-ray files of any size or channel format without crashing, and measure what is inside them.

### What We Built & Discovered in the Tibia & Fibula Dataset:
1. **File Validator (`validate_image_file`):** Checks extensions (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`), blocks 0-byte or >50MB files, and permits high-res clinical X-rays up to `8192 px`.
2. **Safe Image Loader (`load_image`):** Decodes images into canonical `uint8` NumPy arrays and catches corrupted files cleanly with `ImageAcquisitionError`.
3. **Class-Aware Dataset Scanner (`scan_dataset_inventory`):** Scans `data/raw/bone_fracture_tibia_fibula/` and revealed:
   - **`fracture` class:** `2,000` PNG images (all RGB mode; `1,660` at `224x224` px, `340` at `700x700` px).
   - **`normal` class:** `127` PNG images (all 1-channel Grayscale `L`; clinical high-res up to `4248x4909` px).
   - **Corrupted files:** `0` across all `2,127` images.
4. **Metadata Extraction (`extract_metadata`):** Extracts resolution (`WxH`), channels, color mode, bit depth, min/max intensity, mean, standard deviation, aspect ratio, and memory footprint in KB.

---

## 🔍 Topic 2: Color Space Conversions, Channel Decomposition & Proportional Resizing

### What It Means in Simple Words:
Because our dataset mixes 3-channel RGB fracture X-rays and 1-channel Grayscale normal X-rays of completely different sizes, we must standardize them cleanly before running edge detection or machine learning:
- **Grayscale ($Y = 0.299R + 0.587G + 0.114B$):** Unifies both `fracture` and `normal` classes into a single-channel radiographic luminance map.
- **CIE LAB ($L^*, a^*, b^*$):** Isolates bone brightness ($L^*$) from color axes so later enhancement doesn't introduce false tints.
- **HSV & YCrCb:** Separates brightness/luma from hue and chrominance channels, which we can inspect individually via `decompose_channels()`.

### What We Built:
1. **Multi-Color Space Converter (`convert_color_space`) & Channel Splitter (`decompose_channels`):** Converts between **RGB, Grayscale, HSV, LAB, and YCrCb** and extracts individual 2D channel maps.
2. **Aspect-Ratio Preserving Resizer (`resize_image`):** Computes the exact proportional scaling factor:
   $$\text{Scale} = \min\left(\frac{W_{\text{target}}}{W_{\text{orig}}}, \frac{H_{\text{target}}}{H_{\text{orig}}}\right)$$
   So tall clinical radiographs (e.g., `2320x2920`) scale smoothly without bending or squishing the tibia/fibula shaft.
3. **Dynamic Range Normalizer (`normalize_dynamic_range`):** Normalizes X-ray exposure via Min-Max `[0, 255]` scaling or Z-score standardization.

---

## 📊 Experiments & Key Evidence to Quote

| Metric / Audit Finding | Result | Significance to Show Professor |
| :--- | :--- | :--- |
| **Total Audited Radiographs** | **2,127 PNGs (`349.52 MB`)** | `2,000 fracture` + `127 normal`, `0` unreadable files |
| **Resolution Span Detected** | **`224x224` up to `4248x4909` px** | Justifies increasing `MAX_IMAGE_DIMENSION` to `8192 px` |
| **Channel Heterogeneity** | **RGB (`fracture`) vs. Gray (`normal`)** | Proves why Week 01 color standardization is mandatory |
| **Aspect-Ratio Preservation** | Exact proportional fit | Zero distortion of bone cortical boundaries |
| **Week 01 Passing Tests** | **14 / 14 (100%)** | Verified via `pytest tests/test_acquisition.py tests/test_preprocessing.py` |

---

## 🎓 Viva Questions for Week 1 & Simple Answers

### Q1: *"What technical challenge did you discover when auditing the Tibia & Fibula dataset?"*
> **Answer:** *"Two major challenges: first, a class imbalance of `2,000` fracture vs. `127` normal X-rays (`15.7:1`); second, the `fracture` images are small RGB PNGs (`224x224` or `700x700`), while the `normal` images are huge single-channel Grayscale radiographs up to `4248x4909` pixels. If we didn't standardize color spaces and resize proportionally in Week 1, any Week 5 classifier would accidentally memorize image size/channels instead of real fractures!"*

### Q2: *"Why is preserving the aspect ratio critical in bone X-ray imaging?"*
> **Answer:** *"Bone geometry, cortical thickness, and fracture angle are key diagnostic features. If resizing forcibly squeezes a tall `2320x2920` X-ray into a `224x224` square without aspect-ratio care, bone proportions deform artificially, distorting edge gradients and contour features."*

---

## 📁 Evidence Files
- Code: `config.py`, `src/acquisition.py`, `src/preprocessing.py`, `src/visualization.py`, `app.py`, `server.py`, `frontend/`
- Tests: `tests/test_acquisition.py`, `tests/test_preprocessing.py` (`14/14` passing)
- Dataset Card: `docs/DATASET_CARD.md`
