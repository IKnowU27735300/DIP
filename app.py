"""
AI-Based Intelligent Image Processing and Analysis System
Course: DSC4019 - Digital Image Processing Mini Project | M.Tech Data Science
Student: Anish Inamadar
Institution: Faculty of Data Science

Single Integrated Streamlit Application — Week 01 Active Pipeline.
Dataset: Bone Fracture Dataset - Tibia and Fibula (2,127 X-Ray Radiographs)
Subsequent milestones (Weeks 02-05) unlock sequentially upon prompt.
"""

import sys
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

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
from src.preprocessing import (
    convert_color_space,
    resize_image,
    normalize_dynamic_range,
    decompose_channels,
)
from src.visualization import (
    create_side_by_side_comparison,
    plot_intensity_histogram,
    plot_histogram_comparison,
)

# Page configuration
st.set_page_config(
    page_title="OrthoScan AI — Bone Fracture DIP System | DSC4019",
    page_icon="🦴",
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
    .locked-badge {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation (Week 01 Scope Only)
st.sidebar.title("🦴 OrthoScan AI Navigation")
st.sidebar.markdown("**Student:** Anish Inamadar  \n**Course:** DSC4019 – Mini Project  \n**Dataset:** Tibia & Fibula X-Rays  \n**Active Milestone:** **Week 01**")

menu_choice = st.sidebar.radio(
    "Select System Module:",
    [
        "1. Project Overview & Blueprint",
        "2. Topic 1: Tibia & Fibula Dataset Explorer",
        "3. Topic 1: Image Ingestion & Validation",
        "4. Topic 2: Color Space Conversions & Preprocessing",
        "5. 🔒 Upcoming Weeks (Locked)"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("""
**Project Governance & Submission:**
- 🎯 **Target Submission:** **22 Dec 2026**
- 📌 **Active Scope:** Week 01 (Topics 1 & 2)
- 🔒 **Subsequent Weeks:** Locked until *"complete next week"* command.
""")

# ==============================================================================
# TAB 1: PROJECT OVERVIEW & BLUEPRINT
# ==============================================================================
if menu_choice == "1. Project Overview & Blueprint":
    st.markdown('<div class="main-title">AI-Based Intelligent Image Processing and Analysis System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">DSC4019 – Digital Image Processing Mini Project | Tibia & Fibula Bone Fracture X-Ray Pipeline</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Reviews", "4 Reviews", "5 Marks Each (20 Total)")
    with col2:
        st.metric("Final Submission", "22 Dec 2026", "Hard Target")
    with col3:
        st.metric("Locked Dataset", "Tibia & Fibula", "2,127 X-Ray PNGs")
    with col4:
        st.metric("Active Sprint", "Week 01", "Acquisition & Preprocessing")

    st.divider()
    st.subheader("System Architecture & Weekly Progress Tracker")

    arch_df = pd.DataFrame([
        {"Sprint": "Week 01", "Module": "Image Acquisition & Preprocessing", "Faculty Requirements Covered": "Multi-format validation (.png, .tif, .jpg, .bmp), corruption checks, 50MB limit, metadata extraction, RGB<->Gray/HSV/LAB/YCrCb, proportional resizing, dynamic range normalization", "Status": "✅ Active & Completed"},
        {"Sprint": "Week 02", "Module": "Spatial Filtering & Contrast Enhancement", "Faculty Requirements Covered": "Global HE, CLAHE, Gaussian/Median/Bilateral denoising, Unsharp masking", "Status": "🔒 Locked (Awaiting 'complete next week')"},
        {"Sprint": "Week 03", "Module": "Frequency Analysis & Wavelets", "Faculty Requirements Covered": "2D-FFT magnitude/phase, Ideal/Butterworth/Gaussian filters, Gibbs ringing, 2D Haar DWT", "Status": "🔒 Locked"},
        {"Sprint": "Week 04", "Module": "Segmentation & Morphology", "Faculty Requirements Covered": "Otsu & adaptive thresholding, Sobel & Canny edge detection, morphology (open/close)", "Status": "🔒 Locked"},
        {"Sprint": "Week 05", "Module": "Feature Extraction & Viva Review Defense", "Faculty Requirements Covered": "GLCM texture, color moments, shape descriptors, fracture/quality classifier baseline, final viva prep", "Status": "🔒 Locked"},
    ])
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    st.markdown(r"""
    ### Week 01 Scope & Dataset Findings (Tibia & Fibula X-Rays)
    1. **Topic 1: Image Acquisition, Multi-Format Validation & Metadata Extraction**
       - Ingestion across standard and medical raster formats (PNG, TIFF, JPEG, BMP) with dimensions supported up to `8192 px`.
       - File integrity checking, corrupted header interception, and 50MB size guardrails.
       - **Dataset Audit Discovery:**
         - `fracture` class: **2,000 PNGs** (pre-standardized 3-channel RGB at `224x224` and `700x700` px).
         - `normal` class: **127 PNGs** (raw clinical 1-channel Grayscale radiographs ranging up to `4248x4909` px).
    2. **Topic 2: Preprocessing, Color Space Transformations & Proportional Resizing**
       - Standardizing heterogeneous radiograph channels via **RGB $\leftrightarrow$ Grayscale** ($Y = 0.299R + 0.587G + 0.114B$), **HSV**, **CIE LAB**, and **YCrCb**.
       - Aspect-ratio preserving proportional resizing so bone cortical boundaries and fracture lines are never geometrically distorted.
       - Dynamic range scaling (Min-Max $[0, 255]$ and zero-mean Z-score) to normalize exposure differences across X-ray machines.
    """)

# ==============================================================================
# TAB 2: TOPIC 1 — TIBIA & FIBULA DATASET EXPLORER
# ==============================================================================
elif menu_choice == "2. Topic 1: Tibia & Fibula Dataset Explorer":
    st.header("🦴 Topic 1: Bone Fracture Dataset Explorer (Tibia & Fibula)")
    st.markdown(f"**Dataset:** {DATASET_METADATA['name']} | **Domain:** {DATASET_METADATA['domain']}")

    inventory = scan_dataset_inventory(RAW_DATA_DIR)
    classes_map = inventory.get("classes", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Inventory Status", inventory["status"])
    with c2:
        st.metric("Total X-Rays", inventory["total_images"])
    with c3:
        st.metric("Fracture / Normal", f"{classes_map.get('fracture', 0)} / {classes_map.get('normal', 0)}")
    with c4:
        st.metric("Storage Volume", f"{inventory.get('total_size_mb', 0)} MB")

    if inventory["status"] == "EMPTY" or inventory["status"] == "NOT_FOUND":
        st.warning("⚠️ The local dataset folder `data/raw/bone_fracture_tibia_fibula/` is waiting for extracted X-ray files.")
        st.info("Run `python scripts/verify_dataset.py` to verify or extract the dataset archive.")
    else:
        st.success(f"✅ Verified {inventory['total_images']} orthopedic radiographs across classes: {classes_map}")

        with st.expander("📊 Class & Format Summary Table", expanded=False):
            summary_rows = [
                {"Class Folder": cls_name, "Image Count": cnt, "Percentage": f"{(cnt / max(1, inventory['total_images'])) * 100:.1f}%"}
                for cls_name, cnt in classes_map.items()
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🩻 Open & Inspect Tibia / Fibula Radiographs")

        class_options = ["All"] + sorted(list(classes_map.keys()))
        selected_cls = st.radio("Filter by Radiograph Class:", class_options, horizontal=True)

        filtered_files = [
            f for f in inventory["files"]
            if selected_cls == "All" or f.get("class") == selected_cls
        ]

        selected_rel_path = st.selectbox(
            f"Select an X-ray radiograph ({len(filtered_files)} available):",
            options=[f["relative_path"] for f in filtered_files]
        )

        if selected_rel_path:
            selected_path = RAW_DATA_DIR / selected_rel_path
            try:
                img_data, img_meta = load_image(selected_path)

                c_img, c_hist = st.columns([1, 1])
                with c_img:
                    st.markdown(f"**Radiograph Preview:** `{selected_rel_path}`")
                    if img_data.ndim == 2:
                        st.image(img_data, caption=f"Grayscale X-Ray ({img_meta['width']}x{img_meta['height']} px)", use_container_width=True, clamp=True)
                    else:
                        st.image(img_data, caption=f"RGB-Encoded X-Ray ({img_meta['width']}x{img_meta['height']} px)", use_container_width=True)

                with c_hist:
                    st.markdown("**Intensity Histogram:**")
                    fig_h = plot_intensity_histogram(img_data, title=f"Histogram: {selected_rel_path}")
                    st.pyplot(fig_h)
                    plt.close(fig_h)

                # Show metadata attributes
                st.markdown("**Radiograph Metadata Breakdown:**")
                meta_table = pd.DataFrame(list(img_meta.items()), columns=["Attribute", "Value"])
                st.dataframe(meta_table, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Failed to open radiograph: {e}")

# ==============================================================================
# TAB 3: TOPIC 1 — IMAGE INGESTION & VALIDATION
# ==============================================================================
elif menu_choice == "3. Topic 1: Image Ingestion & Validation":
    st.header("📥 Topic 1: Image Ingestion, Integrity Validation & Metadata")
    st.markdown("Upload any orthopedic X-ray or test image (PNG, JPG, TIFF, BMP) to inspect dimensions, channels, dynamic range, and bit depth.")

    col_up, col_info = st.columns([1, 1])

    with col_up:
        uploaded_file = st.file_uploader(
            "Select an X-ray or test image file:",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            help="Files are validated for integrity, channel count, and dimension limits (up to 8192 px)."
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
                st.subheader("Radiograph Visualizer")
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
        st.info("👆 Please select an X-ray image above to trigger validation, metadata extraction, and histogram generation.")

# ==============================================================================
# TAB 4: TOPIC 2 — COLOR SPACE CONVERSIONS & PREPROCESSING
# ==============================================================================
elif menu_choice == "4. Topic 2: Color Space Conversions & Preprocessing":
    st.header("🎨 Topic 2: Color Space Transformations, Resizing & Normalization")
    st.markdown("Standardize Tibia & Fibula radiographs across color models (RGB, Grayscale, HSV, CIE LAB, YCrCb), inspect constituent channel slices, test proportional resizing, and normalize X-ray intensity spans.")

    source_mode = st.radio("Choose Image Source:", ["Pick from Tibia & Fibula Dataset", "Upload Custom X-Ray"], horizontal=True)

    input_img = None
    img_name = ""

    if source_mode == "Pick from Tibia & Fibula Dataset":
        inventory = scan_dataset_inventory(RAW_DATA_DIR)
        if inventory["files"]:
            cls_choice = st.radio("Dataset Class:", sorted(list(inventory.get("classes", {}).keys())), horizontal=True, key="prep_cls")
            cls_files = [f["relative_path"] for f in inventory["files"] if f.get("class") == cls_choice]
            sel_rel = st.selectbox("Select Radiograph:", cls_files, key="prep_file")
            input_img, _ = load_image(RAW_DATA_DIR / sel_rel)
            img_name = sel_rel
        else:
            st.warning("No dataset files found.")
    else:
        uploaded_prep_file = st.file_uploader("Upload Image:", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
        if uploaded_prep_file:
            input_img, _ = load_image(uploaded_prep_file)
            img_name = uploaded_prep_file.name

    if input_img is not None:
        prep_tab1, prep_tab2, prep_tab3 = st.tabs([
            "1. Color Space Transformations & Channel Decomposition",
            "2. Proportional Aspect-Ratio Resizing",
            "3. Dynamic Range Normalization"
        ])

        # ----------------------------------------------------------------------
        # SUB-TAB 1: COLOR SPACES & CHANNEL DECOMPOSITION
        # ----------------------------------------------------------------------
        with prep_tab1:
            st.subheader("Color Space Conversions")
            c_space = st.selectbox(
                "Target Color Representation:",
                ["Grayscale (Luminance Y)", "HSV (Hue, Saturation, Value)", "CIE LAB (L*, a*, b*)", "YCrCb (Luma, Chroma)"]
            )

            space_code = "GRAY"
            if "HSV" in c_space:
                space_code = "HSV"
            elif "LAB" in c_space:
                space_code = "LAB"
            elif "YCrCb" in c_space:
                space_code = "YCRCB"

            converted = convert_color_space(input_img, space_code)
            channels = decompose_channels(input_img, space_code)

            c_before, c_after = st.columns(2)
            with c_before:
                st.markdown(f"**Original Input (`{img_name}`):**")
                st.image(input_img, use_container_width=True)

            with c_after:
                st.markdown(f"**Converted ({space_code}):**")
                if converted.ndim == 2:
                    st.image(converted, caption="Grayscale Luminance Output", use_container_width=True, clamp=True)
                else:
                    st.image(converted, caption=f"{space_code} Representation", use_container_width=True)

            # Mathematical Formula Callout
            if space_code == "GRAY":
                st.latex(r"Y = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B")
                st.caption("ITU-R BT.601 luminance standard collapses 3-channel fracture PNGs into unified 1-channel radiograph intensity maps.")
            elif space_code == "HSV":
                st.latex(r"V = \max(R, G, B), \quad S = \frac{V - \min(R, G, B)}{V}, \quad H \in [0^\circ, 360^\circ]")
                st.caption("Separates chromatic tint (if any annotation overlay exists) from radiographic brightness V.")
            elif space_code == "LAB":
                st.latex(r"L^* = 116 f(Y/Y_n) - 16, \quad a^* = 500 [f(X/X_n) - f(Y/Y_n)], \quad b^* = 200 [f(Y/Y_n) - f(Z/Z_n)]")
                st.caption("Perceptually uniform space isolating Lightness L* for bone-density contrast adjustment.")
            elif space_code == "YCRCB":
                st.latex(r"Y = 0.299R + 0.587G + 0.114B, \quad C_r = (R - Y) \cdot 0.713 + 128, \quad C_b = (B - Y) \cdot 0.564 + 128")
                st.caption("Separates Luma (Y) from Chrominance differences (Cr, Cb).")

            st.divider()
            st.subheader("Constituent Channel Decomposition")
            st.markdown("Inspect individual spectral/perceptual channels as standalone 2D intensity maps:")

            ch_cols = st.columns(len(channels))
            for i, (ch_name, ch_arr) in enumerate(channels.items()):
                with ch_cols[i]:
                    st.markdown(f"**{ch_name}**")
                    st.image(ch_arr, caption=f"Range: [{ch_arr.min()}, {ch_arr.max()}]", use_container_width=True, clamp=True)

        # ----------------------------------------------------------------------
        # SUB-TAB 2: PROPORTIONAL RESIZING
        # ----------------------------------------------------------------------
        with prep_tab2:
            st.subheader("Aspect-Ratio Preserving Resizing")
            r_col1, r_col2 = st.columns(2)

            with r_col1:
                orig_h, orig_w = input_img.shape[:2]
                st.markdown(f"**Current Dimensions:** `{orig_w} × {orig_h} px` (Aspect Ratio: `{orig_w/orig_h:.2f}`)")

                scale_preset = st.select_slider("Proportional Scale Factor:", options=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0], value=0.5)
                interp_choice = st.selectbox("Interpolation Algorithm:", ["Bilinear (Smooth)", "Bicubic (High Quality)", "Nearest Neighbor (Fast)"])

                interp_key = "bilinear"
                if "Bicubic" in interp_choice:
                    interp_key = "bicubic"
                elif "Nearest" in interp_choice:
                    interp_key = "nearest"

                target_w = max(16, int(round(orig_w * scale_preset)))
                target_h = max(16, int(round(orig_h * scale_preset)))

                resized_img = resize_image(input_img, (target_w, target_h), preserve_aspect_ratio=True, interpolation=interp_key)
                st.success(f"Resized to: `{resized_img.shape[1]} × {resized_img.shape[0]} px`")

            with r_col2:
                st.markdown("**Resized Output:**")
                st.image(resized_img, caption=f"{resized_img.shape[1]}x{resized_img.shape[0]} ({interp_key})", use_container_width=True)

        # ----------------------------------------------------------------------
        # SUB-TAB 3: DYNAMIC RANGE NORMALIZATION
        # ----------------------------------------------------------------------
        with prep_tab3:
            st.subheader("Pixel Dynamic Range Normalization")
            norm_method = st.radio("Normalization Technique:", ["Min-Max Normalization [0, 255]", "Z-Score Normalization (Standardization)"])

            n_key = "minmax" if "Min-Max" in norm_method else "zscore"
            normalized = normalize_dynamic_range(input_img, method=n_key)

            ncol1, ncol2 = st.columns(2)
            with ncol1:
                st.markdown("**Original Dynamic Range:**")
                st.metric("Min Intensity", f"{input_img.min()}")
                st.metric("Max Intensity", f"{input_img.max()}")
                st.metric("Mean ± Std", f"{input_img.mean():.2f} ± {input_img.std():.2f}")

            with ncol2:
                st.markdown("**Normalized Statistics:**")
                st.metric("Min Intensity", f"{normalized.min():.2f}")
                st.metric("Max Intensity", f"{normalized.max():.2f}")
                st.metric("Mean ± Std", f"{normalized.mean():.2f} ± {normalized.std():.2f}")

    else:
        st.info("👆 Please pick or upload an X-ray image to start Topic 2 preprocessing.")

# ==============================================================================
# TAB 5: LOCKED UPCOMING WEEKS
# ==============================================================================
elif menu_choice == "5. 🔒 Upcoming Weeks (Locked)":
    st.header("🔒 Project Governance & Upcoming Milestone Roadmap")
    st.info("To maintain disciplined engineering and review gates, upcoming modules are scheduled and locked.")

    st.markdown("""
    > 💬 **How to unlock Week 02:**  
    > Simply say: **"complete next week"** or **"next"** when you are ready to implement Week 02 topics!
    """)

    st.divider()

    st.markdown(r"""
    ### 📅 Weekly Implementation Schedule (Bone Fracture Dataset - Tibia & Fibula)

    - **Week 01: Image Acquisition & Preprocessing**  
      `Status:` <span class="review-badge">Active & Completed</span>  
      *Topic 1:* Multi-format ingestion (.png, .tif, .jpg, .bmp), corruption checks, 50MB ceiling, metadata extraction, Tibia & Fibula X-ray inventory scanner (`2,000 fracture` + `127 normal`).  
      *Topic 2:* Color space standardization (RGB $\leftrightarrow$ Gray, HSV, LAB, YCrCb), channel decomposition, proportional aspect-ratio resizing, dynamic range normalization.

    - **Week 02: Spatial Filtering & Contrast Enhancement**  
      `Status:` <span class="locked-badge">Locked</span> *(Unlocks on 'complete next week')*  
      *Topic 1:* Spatial noise reduction (Gaussian, Median, Bilateral edge-preserving filter) & Unsharp Masking for bone trabecular sharpness.  
      *Topic 2:* Global Histogram Equalization (HE) and Contrast Limited Adaptive Histogram Equalization (CLAHE) for cortical bone visibility.

    - **Week 03: Frequency Domain Analysis & Wavelets**  
      `Status:` <span class="locked-badge">Locked</span>  
      *Topic 1:* 2D Discrete Fourier Transform (2D-FFT), Ideal/Butterworth/Gaussian low-pass and high-pass filtering.  
      *Topic 2:* Gibbs ringing artifact benchmarking & 2D Haar Discrete Wavelet Transform (DWT).

    - **Week 04: Image Segmentation & Morphology**  
      `Status:` <span class="locked-badge">Locked</span>  
      *Topic 1:* Global Otsu optimal thresholding, Adaptive Gaussian local thresholding, Sobel & Canny bone boundary/fracture edge detection.  
      *Topic 2:* Mathematical morphology (Erosion, Dilation, Opening & Closing) for tibia/fibula bone mask isolation.

    - **Week 05: Feature Extraction, Intelligent Analytics & Viva Defense**  
      `Status:` <span class="locked-badge">Locked</span>  
      *Topic 1:* Morphometric contour features, intensity moment statistics, Gray-Level Co-occurrence Matrix (GLCM) trabecular texture.  
      *Topic 2:* Scoped Fracture vs. Normal / Quality baseline classifier (handling class imbalance), evaluation metrics, and final viva review pack.
    """, unsafe_allow_html=True)
