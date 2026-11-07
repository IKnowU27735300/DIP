"""
AI-Based Intelligent Image Processing and Analysis System
Course: DSC4019 - Digital Image Processing Mini Project | M.Tech Data Science
Student: Anish Inamadar
Institution: Faculty of Data Science

Single Integrated Streamlit Application.
"""

import sys
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    RAW_DATA_DIR,
    DATASET_METADATA,
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
)
from src.acquisition import (
    load_image,
    extract_metadata,
    scan_dataset_inventory,
    ImageAcquisitionError,
)
from src.visualization import (
    create_side_by_side_comparison,
    plot_intensity_histogram,
)

# Page configuration
st.set_page_config(
    page_title="AI-Based Intelligent DIP System | DSC4019",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Academic Presentation
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 12px;
        border-left: 4px solid #1E3A8A;
    }
    .review-badge {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("🔬 DIP System Navigation")
st.sidebar.markdown(f"**Student:** Anish Inamadar  \n**Course:** DSC4019 – Mini Project  \n**Dataset:** QBI Image Enhancement")

menu_choice = st.sidebar.radio(
    "Select System Module:",
    [
        "1. Project Overview & Blueprint",
        "2. QBI Dataset Explorer",
        "3. Image Acquisition & Ingestion",
        "4. Spatial Preprocessing & Enhancement (W2-W3)",
        "5. Frequency Domain Analysis (W3)",
        "6. Segmentation & Morphology (W4)",
        "7. Feature Extraction & Analytics (W5)",
        "8. Evaluation & Review Gates"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("""
**Compulsory Review Deadlines:**
- 🗓️ **Review 1:** 13 Nov 2026 (Proposal & Dataset)
- 🗓️ **Review 2:** 27 Nov 2026 (Core DIP Pipeline)
- 🗓️ **Review 3:** 11 Dec 2026 (Integration & Analytics)
- 🗓️ **Review 4:** 18 Dec 2026 (Final Demo / Viva)
- 🎯 **Target Submission:** 23 Dec 2026
""")

# ==============================================================================
# TAB 1: PROJECT OVERVIEW & BLUEPRINT
# ==============================================================================
if menu_choice == "1. Project Overview & Blueprint":
    st.markdown('<div class="main-title">AI-Based Intelligent Image Processing and Analysis System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">DSC4019 – Digital Image Processing Mini Project | M.Tech Data Science</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Reviews", "4 Reviews", "5 Marks Each (20 Total)")
    with col2:
        st.metric("Hard Deadline", "24 Dec 2026", "Target: 23 Dec 2026")
    with col3:
        st.metric("Locked Dataset", "QBI Enhancement", "kmader / Kaggle")
    with col4:
        st.metric("Application Mode", "Modular Streamlit", "Full DIP Pipeline")

    st.divider()
    st.subheader("System Architecture & Faculty Requirements Mapping")

    arch_df = pd.DataFrame([
        {"Module": "Image Acquisition", "Faculty Requirement": "Upload, format validation, dimensions, channels, metadata", "Status": "✅ Completed (Week 1)"},
        {"Module": "Preprocessing & Enhancement", "Faculty Requirement": "RGB/HSV/Gray, resizing, histogram equalization, CLAHE, denoising, sharpening", "Status": "⏳ Scheduled (Week 2)"},
        {"Module": "Frequency Analysis", "Faculty Requirement": "DFT/FFT magnitude spectrum, low/high-pass filters, wavelet demo", "Status": "⏳ Scheduled (Week 3)"},
        {"Module": "Segmentation & Morphology", "Faculty Requirement": "Thresholding, Sobel/Canny edges, morphology, region-based method", "Status": "⏳ Scheduled (Week 4)"},
        {"Module": "Feature Extraction", "Faculty Requirement": "Shape descriptors, color statistics, GLCM texture features", "Status": "⏳ Scheduled (Week 5)"},
        {"Module": "Intelligent Analytics", "Faculty Requirement": "Scoped quality/degradation classifier, baseline comparison", "Status": "⏳ Scheduled (Week 5)"},
        {"Module": "Evaluation & Reporting", "Faculty Requirement": "PSNR/SSIM on pairs, no-reference metrics, runtime efficiency", "Status": "⏳ Scheduled (Week 6)"},
    ])
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    st.markdown("""
    ### Key Academic Principles
    1. **Strict Dataset Lock:** Grounded exclusively in the Quantitative Bio-Imaging (QBI) dataset.
    2. **Academic Explainability:** Prioritizes classical DIP foundations (spatial kernels, Fourier domain transfers, morphological structuring elements).
    3. **Data Protection & Reproducibility:** Fixed random seeds (`seed=42`), zero test-set leakage, transparent disclosure of synthetic degradation benchmarks.
    """)

# ==============================================================================
# TAB 2: QBI DATASET EXPLORER
# ==============================================================================
elif menu_choice == "2. QBI Dataset Explorer":
    st.header("🔬 Quantitative Bio-Imaging (QBI) Dataset Explorer")
    st.markdown(f"**Official Repository:** [{DATASET_METADATA['url']}]({DATASET_METADATA['url']}) | **Author:** {DATASET_METADATA['owner']}")

    inventory = scan_dataset_inventory(RAW_DATA_DIR)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Status", inventory["status"])
    with c2:
        st.metric("Discovered Images", inventory["total_images"])
    with c3:
        st.metric("Storage Volume", f"{inventory.get('total_size_mb', 0)} MB")
    with c4:
        st.metric("Local Target Path", "data/raw/qbi_image_enhancement")

    if inventory["status"] == "EMPTY" or inventory["status"] == "NOT_FOUND":
        st.warning("⚠️ The local dataset folder `data/raw/qbi_image_enhancement/` is currently waiting for downloaded image files.")
        st.info("""
        **Download Instructions:**
        1. Open the Kaggle dataset page: [https://www.kaggle.com/datasets/kmader/qbi-image-enhancement](https://www.kaggle.com/datasets/kmader/qbi-image-enhancement)
        2. Download and unzip the archive into:
           `s:\\CODE\\DIP\\data\\raw\\qbi_image_enhancement\\`
        3. Or execute via terminal: `python scripts/download_qbi_dataset.py`
        """)
    else:
        st.success(f"✅ Verified {inventory['total_images']} raw images ready for processing.")
        if inventory["formats"]:
            st.write("**Format Distribution:**", inventory["formats"])
        if inventory["files"]:
            files_df = pd.DataFrame(inventory["files"])
            st.dataframe(files_df.head(20), use_container_width=True)

# ==============================================================================
# TAB 3: IMAGE ACQUISITION & INGESTION
# ==============================================================================
elif menu_choice == "3. Image Acquisition & Ingestion":
    st.header("📥 Module 1: Image Acquisition & Metadata Validation")
    st.markdown("Upload any bio-imaging sample or test image (PNG, JPG, TIFF, BMP) to inspect dimensions, channels, and spectral properties.")

    col_up, col_info = st.columns([1, 1])

    with col_up:
        uploaded_file = st.file_uploader(
            "Select an image file:",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            help="Files are validated for integrity, channel count, and dimension limits."
        )
        as_gray_toggle = st.checkbox("Convert to Grayscale upon ingestion", value=False)

    if uploaded_file is not None:
        try:
            image_array, meta = load_image(uploaded_file, as_gray=as_gray_toggle)

            st.success(f"Successfully loaded and validated: `{meta['filename']}`")

            # Metadata Display Grid
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Dimensions (WxH)", f"{meta['width']} × {meta['height']} px")
            with m2:
                st.metric("Channels", f"{meta['channels']} ({meta['color_mode']})")
            with m3:
                st.metric("Dynamic Range", f"[{meta['min_intensity']:.0f}, {meta['max_intensity']:.0f}]")
            with m4:
                st.metric("Memory Footprint", f"{meta['memory_size_kb']} KB")

            # Visual Viewports
            v1, v2 = st.columns([1, 1])
            with v1:
                st.subheader("Image Visualizer")
                if image_array.ndim == 2:
                    st.image(image_array, caption="Grayscale Viewport", use_container_width=True, clamp=True)
                else:
                    st.image(image_array, caption="RGB Color Viewport", use_container_width=True)

            with v2:
                st.subheader("Intensity Distribution")
                fig_hist = plot_intensity_histogram(image_array, title=f"Histogram: {meta['filename']}")
                st.pyplot(fig_hist)
                plt.close(fig_hist)

            # Detailed Metadata Expandable Table
            with st.expander("🔍 Complete Metadata Attribute Breakdown", expanded=False):
                meta_df = pd.DataFrame(list(meta.items()), columns=["Attribute", "Value"])
                st.dataframe(meta_df, use_container_width=True, hide_index=True)

        except ImageAcquisitionError as e:
            st.error(f"Validation Error: {e}")
        except Exception as e:
            st.error(f"Unexpected processing error: {e}")
    else:
        st.info("👆 Please select an image above to trigger validation, metadata extraction, and histogram generation.")

# ==============================================================================
# TAB 4+: PLACEHOLDERS FOR SEQUENTIAL ROADMAP
# ==============================================================================
elif menu_choice == "4. Spatial Preprocessing & Enhancement (W2-W3)":
    st.header("Module 2 & 3: Preprocessing, Histogram Equalization & Spatial Filtering")
    st.info("Scheduled for Week 2 (14–20 Nov 2026) & Week 3 (21–27 Nov 2026).")
    st.markdown("""
    **Upcoming Modules:**
    - Color Space Conversions ($RGB \\leftrightarrow HSV$, Grayscale, $LAB$)
    - Global Histogram Equalization vs. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - Spatial Denoising: Gaussian, Median, Bilateral, and Non-Local Means (NLM)
    - Spatial Sharpening: Laplacian and Unsharp Masking
    """)

elif menu_choice == "5. Frequency Domain Analysis (W3)":
    st.header("Module 4: 2D-FFT and Frequency Domain Filtering")
    st.info("Scheduled for Week 3 (21–27 Nov 2026) for Review 2.")
    st.markdown("""
    **Upcoming Modules:**
    - 2D Discrete Fourier Transform (DFT) and $\\log(1 + |F(u,v)|)$ Magnitude Spectrum
    - Ideal, Butterworth, and Gaussian Low-Pass Filters (LPF)
    - Ideal, Butterworth, and Gaussian High-Pass Filters (HPF)
    - Inverse DFT (IDFT) spatial image reconstruction
    - 2D Discrete Wavelet Transform (DWT) subband analysis
    """)

elif menu_choice == "6. Segmentation & Morphology (W4)":
    st.header("Module 5: Segmentation and Mathematical Morphology")
    st.info("Scheduled for Week 4 (28 Nov–04 Dec 2026).")
    st.markdown("""
    **Upcoming Modules:**
    - Global & Otsu's optimal thresholding
    - Sobel Gradient, Scharr, and Canny Edge Detection
    - Mathematical Morphology: Erosion, Dilation, Opening, Closing, Morphological Gradient
    - Watershed region segmentation with distance transform markers
    """)

elif menu_choice == "7. Feature Extraction & Analytics (W5)":
    st.header("Module 6 & 7: Feature Extraction & Intelligent Analytics")
    st.info("Scheduled for Week 5 (05–11 Dec 2026) for Review 3.")
    st.markdown("""
    **Upcoming Modules:**
    - First to fourth order intensity moments (mean, variance, skewness, kurtosis, entropy)
    - Gray-Level Co-occurrence Matrix (GLCM) texture descriptors (contrast, energy, homogeneity)
    - Shape descriptors and Hu Invariant Moments
    - Scoped bio-imaging degradation classifier with Scikit-learn
    """)

elif menu_choice == "8. Evaluation & Review Gates":
    st.header("Module 8: Evaluation Benchmarks and Review Packages")
    st.info("Review 1 Scheduled: 13 Nov 2026 | Hard Deadline: 24 Dec 2026")
    
    st.subheader("Compulsory Review Package Deliverables")
    colA, colB = st.columns(2)
    with colA:
        st.markdown("""
        **Review 1 (13 Nov 2026 - 5 Marks):**
        - Formal Proposal Document
        - QBI Dataset Card (`docs/DATASET_CARD.md`)
        - Repository Blueprint & Traceability Matrix
        - Acquisition & Explorer Working Demo
        - Presentation Slides (`reports/weekly_reviews/Review_1_Slides.md`)
        """)
        st.markdown("""
        **Review 2 (27 Nov 2026 - 5 Marks):**
        - Core DIP Implementation (Spatial & Frequency)
        - Unit Tests & Interim Report Draft
        - Comparative Denoising & Equalization Output
        """)
    with colB:
        st.markdown("""
        **Review 3 (11 Dec 2026 - 5 Marks):**
        - Integrated Streamlit Pipeline
        - Segmentation & Feature Extraction Tables
        - Intelligent Analytics Quality Module
        """)
        st.markdown("""
        **Review 4 (18 Dec 2026 - 5 Marks):**
        - Final Demonstration & Viva Readiness
        - Evaluation on Unseen Images (PSNR/SSIM/Sharpness)
        - Final Academic Report & Technical Explanation
        """)
