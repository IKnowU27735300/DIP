# System Architecture & Technical Specifications

**Course:** DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science  
**Student:** Anish Inamadar  
**Project Title:** AI-Based Intelligent Image Processing and Analysis System  

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph S1["1. Data Acquisition & Validation"]
        A1["Raw Tibia & Fibula X-Rays (data/raw/bone_fracture_tibia_fibula/)"] --> B1["Image Ingestion Engine (src/acquisition.py)"]
        A2["Interactive User Upload (app.py)"] --> B1
        B1 --> C1{"File Validation"}
        C1 -->|"Invalid / Corrupt"| E1["ImageAcquisitionError"]
        C1 -->|"Valid"| D1["Canonical RGB / Grayscale Array + Metadata"]
    end

    subgraph S2["2. Spatial Domain Processing"]
        D1 --> M2["Color Spaces & Preprocessing (src/preprocessing.py)"]
        M2 --> M3["Contrast Enhancement & Denoising (src/enhancement.py)"]
        M3 --> F1["Global HE / CLAHE"]
        M3 --> F2["Spatial Filtering (Gaussian, Median, Bilateral, NLM)"]
        M3 --> F3["Sharpening (Laplacian, Unsharp Masking)"]
    end

    subgraph S3["3. Frequency Domain Analysis"]
        D1 --> M4["2D-DFT / FFT Engine (src/frequency_analysis.py)"]
        M4 --> G1["Magnitude & Phase Spectrum Visualization"]
        M4 --> G2["Low-Pass Filtering (Ideal, Butterworth, Gaussian)"]
        M4 --> G3["High-Pass Filtering (Ideal, Butterworth, Gaussian)"]
        G2 --> G4["IDFT Spatial Reconstruction"]
        G3 --> G4
    end

    subgraph S4["4. Segmentation & Morphology"]
        F1 & F2 --> M5["Segmentation Engine (src/segmentation.py)"]
        M5 --> H1["Thresholding (Otsu, Adaptive)"]
        M5 --> H2["Edge Detection (Sobel, Canny)"]
        M5 --> H3["Morphological Ops (Erosion, Dilation, Open, Close)"]
        M5 --> H4["Watershed / Marker-Controlled Regions"]
    end

    subgraph S5["5. Features & Intelligent Analytics"]
        M5 & D1 --> M6["Feature Extraction (src/feature_extraction.py)"]
        M6 --> I1["Color/Intensity Moments (Mean, Std, Skew, Kurtosis)"]
        M6 --> I2["GLCM Texture (Contrast, Energy, Homogeneity)"]
        M6 --> I3["Shape & Hu Invariant Moments"]
        I1 & I2 & I3 --> M7["Intelligent Analytics (src/intelligent_analytics.py)"]
        M7 --> J1["Degradation Quality Classifier (Random Forest / SVM)"]
        M7 --> J2["No-Reference Quality Index (Sharpness, Entropy)"]
    end

    subgraph S6["6. Integrated Interface & Benchmarking"]
        M7 & F1 & G4 --> M8["Streamlit Dashboard (app.py)"]
        M8 --> K1["Side-by-Side Visualizers & Histograms"]
        M8 --> K2["Evaluation Benchmarking (PSNR, SSIM, Runtime)"]
        K2 --> L1["Exported Reports, Tables & Metrics (outputs/)"]
    end
```

---

## 2. Module Specifications & Inter-Module Data Contracts

### 2.1 Ingestion Contract
- **Input:** File path, raw bytes, or file buffer.
- **Output:** Canonical NumPy array `np.ndarray` (dtype `uint8`, shape `(H, W, 3)` for RGB or `(H, W)` for Grayscale) and a structured `dict` of metadata attributes.
- **Failure Handling:** Explicit `ImageAcquisitionError` without program abort.

### 2.2 Spatial Processing Contract
- **Input:** Canonical NumPy `uint8` image array and parameter dictionary.
- **Output:** Enhanced `uint8` image array, transformation diagnostics, and optional execution time in milliseconds.

### 2.3 Frequency Processing Contract
- **Input:** 2D Grayscale array `(H, W)` (normalized or uint8).
- **Output:** Shifted complex 2D-FFT array `F(u, v)`, log-magnitude spectrum `(H, W)` for visualization, filtered spectrum, and reconstructed spatial domain image.

### 2.4 Segmentation & Feature Extraction Contract
- **Input:** Image array and segmentation parameters.
- **Output:** Binary/integer mask `(H, W)`, boundary overlay, and tabular feature dictionary/DataFrame.

### 2.5 Analytics Contract
- **Input:** Extracted tabular feature vectors.
- **Output:** Predicted quality/degradation label, class probabilities, and quantitative quality index.
