"""
AI-Based Intelligent Image Processing and Analysis System
Course: DSC4019 - Digital Image Processing Mini Project | M.Tech Data Science
Student: Anish Inamadar
Institution: Faculty of Data Science

Single Integrated Streamlit Application — Full DIP Pipeline (Weeks 01–07 Complete).
Dataset: Bone Fracture Dataset - Tibia and Fibula (2,127 X-Ray Radiographs)
Final Submission Target: 22 December 2026
"""

import sys
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from skimage.metrics import peak_signal_noise_ratio as compute_psnr, structural_similarity as compute_ssim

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
from src.enhancement import (
    adjust_brightness_contrast,
    apply_gamma_correction,
    equalize_histogram,
    apply_clahe,
    apply_spatial_filter,
    apply_unsharp_mask,
    apply_laplacian_sharpening,
)
from src.visualization import (
    create_side_by_side_comparison,
    plot_intensity_histogram,
    plot_histogram_comparison,
    plot_frequency_spectrum,
    plot_frequency_filtering_pipeline,
    plot_wavelet_subbands,
)
from src.frequency_analysis import (
    compute_2d_fft,
    create_frequency_filter,
    apply_frequency_filter,
    reconstruct_idft,
    analyze_ringing_artifacts,
    haar_wavelet_decompose_2d,
)
from src.segmentation import (
    apply_thresholding,
    detect_edges,
    apply_morphology,
    apply_watershed_segmentation,
)
from src.feature_extraction import (
    extract_statistical_features,
    extract_glcm_texture_features,
    extract_shape_descriptors,
    compile_feature_vector,
)
from src.evaluation import (
    compute_full_reference_metrics,
    compute_no_reference_metrics,
    benchmark_pipeline_efficiency,
)
from src.intelligent_analytics import (
    compute_quality_index,
    predict_with_model_bundle,
    load_or_train_quality_bundle,
    load_or_train_fracture_bundle,
)

# Page configuration
st.set_page_config(
    page_title="OrthoScan AI — Complete DIP System | DSC4019",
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


def _tenengrad_focus(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return round(float(np.mean(gx**2 + gy**2)), 2)


def _shannon_entropy(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / max(1.0, hist.sum())
    p = p[p > 0]
    return round(float(-np.sum(p * np.log2(p))), 3)


def _pick_xray_source(key_prefix: str):
    source_mode = st.radio(
        "Choose Image Source:",
        ["Pick from Tibia & Fibula Dataset", "Upload Custom X-Ray"],
        horizontal=True,
        key=f"{key_prefix}_src"
    )
    if source_mode == "Pick from Tibia & Fibula Dataset":
        inventory = scan_dataset_inventory(RAW_DATA_DIR)
        if inventory["files"]:
            cls_choice = st.radio(
                "Dataset Class:",
                sorted(list(inventory.get("classes", {}).keys())),
                horizontal=True,
                key=f"{key_prefix}_cls"
            )
            cls_files = [f["relative_path"] for f in inventory["files"] if f.get("class") == cls_choice]
            sel_rel = st.selectbox("Select Radiograph:", cls_files, key=f"{key_prefix}_file")
            img, meta = load_image(RAW_DATA_DIR / sel_rel)
            return img, sel_rel, meta
        st.warning("No dataset files found.")
        return None, "", None
    uploaded_file = st.file_uploader(
        "Upload Image:",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        key=f"{key_prefix}_up"
    )
    if uploaded_file:
        img, meta = load_image(uploaded_file)
        return img, uploaded_file.name, meta
    return None, "", None


# Sidebar Navigation (Complete System)
st.sidebar.title("🦴 OrthoScan AI Navigation")
st.sidebar.markdown("**Student:** Anish Inamadar  \n**Course:** DSC4019 – Mini Project  \n**Dataset:** Tibia & Fibula X-Rays  \n**Status:** **Complete (Weeks 01–07)**")

menu_choice = st.sidebar.radio(
    "Select System Module:",
    [
        "1. Project Overview & Blueprint",
        "2. (W1) Tibia & Fibula Dataset Explorer",
        "3. (W1) Image Ingestion & Validation",
        "4. (W1) Color Space Conversions & Preprocessing",
        "5. (W2) Spatial Contrast Enhancement & Filtering",
        "6. (W3) Frequency Domain & Wavelet Lab",
        "7. (W4) Segmentation & Morphology Lab",
        "8. (W5) Feature Extraction & Intelligent Analytics",
        "9. (W6–W7) Quantitative Evaluation & Submission Readiness"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("""
**Project Governance & Submission:**
- 🎯 **Target Submission:** **22 Dec 2026**
- ✅ **Project Status:** **100% Complete (46/46 Tests Passing)**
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
        st.metric("Pipeline Status", "100% Complete", "46 / 46 Tests Passing")

    st.divider()
    st.subheader("System Architecture & Faculty Requirements Tracker")

    arch_df = pd.DataFrame([
        {"Sprint": "Week 01", "Module": "Image Acquisition & Preprocessing", "Faculty Requirements Covered": "Multi-format validation (.png, .tif, .jpg, .bmp), corruption checks, 50MB limit, metadata extraction, RGB<->Gray/HSV/LAB/YCrCb, proportional resizing, normalization", "Status": "✅ Completed"},
        {"Sprint": "Week 02", "Module": "Spatial Filtering & Contrast Enhancement", "Faculty Requirements Covered": "Linear Brightness/Contrast, Gamma LUT, Global HE vs. CLAHE in LAB space, Gaussian/Median/Box/Bilateral/NLM denoising, Unsharp Masking & Laplacian sharpening", "Status": "✅ Completed"},
        {"Sprint": "Week 03", "Module": "Frequency Analysis & Wavelets", "Faculty Requirements Covered": "2D-FFT magnitude/phase, Ideal/Butterworth/Gaussian LPF & HPF, IDFT reconstruction, Gibbs ringing benchmark, 2D Haar DWT subbands", "Status": "✅ Completed"},
        {"Sprint": "Week 04", "Module": "Segmentation & Morphology", "Faculty Requirements Covered": "Manual/Otsu/Adaptive thresholding, Sobel/Scharr/LoG/Canny edge detection, Morphological Open/Close/Gradient/Top-Hat, Distance-Transform Watershed", "Status": "✅ Completed"},
        {"Sprint": "Week 05", "Module": "Feature Extraction & Intelligent Analytics", "Faculty Requirements Covered": "Intensity moments, GLCM Haralick texture, Contour & Hu Invariant Moments, Quality Classifier (98.33% RF vs 91.67% LR) & Fracture Baseline", "Status": "✅ Completed"},
        {"Sprint": "Week 06–07", "Module": "Evaluation, Benchmarking & Final Viva Pack", "Faculty Requirements Covered": "Full-Reference PSNR/SSIM, No-Reference Tenengrad/Spatial Freq/Entropy, 11-Stage Latency Profiler, Final Report & Explanation Doc", "Status": "✅ Completed"},
    ])
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    st.markdown(r"""
    ### Completed Full Pipeline Summary
    1. **Acquisition & Preprocessing (W1):** Audited `2,127` Tibia & Fibula radiographs (`2,000 fracture`, `127 normal` up to `4248×4909` px) + color/aspect standardization.
    2. **Spatial Enhancement & Filtering (W2):** Global HE vs. CLAHE ($L^*$ in LAB), Bilateral (`33.98 dB`, `0.910 SSIM`), NLM, Gaussian/Median, Unsharp & Laplacian.
    3. **Frequency & Wavelets (W3):** 2D-FFT spectral filtering, Gibbs ringing benchmark (Gaussian `0.9603` vs. Ideal `0.8911`), and 2D Haar DWT.
    4. **Segmentation & Morphology (W4):** Otsu, Adaptive Gaussian, Canny/Sobel/Scharr/LoG, Morphology, and Distance-Transform Watershed.
    5. **Features & Intelligent Analytics (W5):** Statistical moments, GLCM Haralick texture, 7 Hu invariants, leak-free Quality Degradation Random Forest (**`98.33%`**) & scoped Fracture screening baseline.
    6. **Quantitative Evaluation & Submission Package (W6–W7):** PSNR, SSIM, Tenengrad focus, runtime profiling, complete reports & Docker containerization.
    """)

# ==============================================================================
# TAB 2: WEEK 01 — TIBIA & FIBULA DATASET EXPLORER
# ==============================================================================
elif menu_choice == "2. (W1) Tibia & Fibula Dataset Explorer":
    st.header("🦴 Week 01 Topic 1: Bone Fracture Dataset Explorer (Tibia & Fibula)")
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

    if inventory["status"] in {"EMPTY", "NOT_FOUND"}:
        st.warning("⚠️ The local dataset folder `data/raw/bone_fracture_tibia_fibula/` is waiting for extracted X-ray files.")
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

                st.markdown("**Radiograph Metadata Breakdown:**")
                st.dataframe(pd.DataFrame(list(img_meta.items()), columns=["Attribute", "Value"]), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Failed to open radiograph: {e}")

# ==============================================================================
# TAB 3: WEEK 01 — IMAGE INGESTION & VALIDATION
# ==============================================================================
elif menu_choice == "3. (W1) Image Ingestion & Validation":
    st.header("📥 Week 01 Topic 1: Image Ingestion, Integrity Validation & Metadata")
    st.markdown("Upload any orthopedic X-ray or test image (PNG, JPG, TIFF, BMP) to inspect dimensions, channels, dynamic range, and bit depth.")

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
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Dimensions (WxH)", f"{meta['width']} × {meta['height']} px")
            m2.metric("Channels", f"{meta['channels']} ({meta['color_mode']})")
            m3.metric("Dynamic Range", f"[{meta['min_intensity']:.0f}, {meta['max_intensity']:.0f}]")
            m4.metric("Memory Footprint", f"{meta['memory_size_kb']} KB")

            v1, v2 = st.columns([1, 1])
            with v1:
                st.subheader("Radiograph Visualizer")
                st.image(image_array, use_container_width=True, clamp=(image_array.ndim == 2))
            with v2:
                st.subheader("Intensity Distribution")
                fig_hist = plot_intensity_histogram(image_array, title=f"Histogram: {meta['filename']}")
                st.pyplot(fig_hist)
                plt.close(fig_hist)

            with st.expander("🔍 Complete Metadata Attribute Breakdown", expanded=False):
                st.dataframe(pd.DataFrame(list(meta.items()), columns=["Attribute", "Value"]), use_container_width=True, hide_index=True)
        except ImageAcquisitionError as e:
            st.error(f"Validation Error: {e}")
        except Exception as e:
            st.error(f"Unexpected processing error: {e}")
    else:
        st.info("👆 Please select an X-ray image above to trigger validation, metadata extraction, and histogram generation.")

# ==============================================================================
# TAB 4: WEEK 01 — COLOR SPACE CONVERSIONS & PREPROCESSING
# ==============================================================================
elif menu_choice == "4. (W1) Color Space Conversions & Preprocessing":
    st.header("🎨 Week 01 Topic 2: Color Space Transformations, Resizing & Normalization")
    input_img, img_name, _ = _pick_xray_source("w1_prep")

    if input_img is not None:
        prep_tab1, prep_tab2, prep_tab3 = st.tabs([
            "1. Color Space Transformations & Channel Decomposition",
            "2. Proportional Aspect-Ratio Resizing",
            "3. Dynamic Range Normalization"
        ])

        with prep_tab1:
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
                st.image(converted, caption=f"{space_code} Representation", use_container_width=True, clamp=(converted.ndim == 2))

            st.divider()
            st.subheader("Constituent Channel Decomposition")
            ch_cols = st.columns(len(channels))
            for i, (ch_name, ch_arr) in enumerate(channels.items()):
                with ch_cols[i]:
                    st.markdown(f"**{ch_name}**")
                    st.image(ch_arr, caption=f"Range: [{ch_arr.min()}, {ch_arr.max()}]", use_container_width=True, clamp=True)

        with prep_tab2:
            orig_h, orig_w = input_img.shape[:2]
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.markdown(f"**Current Dimensions:** `{orig_w} × {orig_h} px` (Aspect Ratio: `{orig_w/orig_h:.2f}`)")
                scale_preset = st.select_slider("Proportional Scale Factor:", options=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0], value=0.5)
                interp_choice = st.selectbox("Interpolation Algorithm:", ["Bilinear (Smooth)", "Bicubic (High Quality)", "Nearest Neighbor (Fast)"])
                interp_key = "bicubic" if "Bicubic" in interp_choice else ("nearest" if "Nearest" in interp_choice else "bilinear")
                target_w = max(16, int(round(orig_w * scale_preset)))
                target_h = max(16, int(round(orig_h * scale_preset)))
                resized_img = resize_image(input_img, (target_w, target_h), preserve_aspect_ratio=True, interpolation=interp_key)
                st.success(f"Resized to: `{resized_img.shape[1]} × {resized_img.shape[0]} px`")
            with r_col2:
                st.image(resized_img, caption=f"{resized_img.shape[1]}x{resized_img.shape[0]} ({interp_key})", use_container_width=True)

        with prep_tab3:
            norm_method = st.radio("Normalization Technique:", ["Min-Max Normalization [0, 255]", "Z-Score Normalization (Standardization)"])
            n_key = "minmax" if "Min-Max" in norm_method else "zscore"
            normalized = normalize_dynamic_range(input_img, method=n_key)
            ncol1, ncol2 = st.columns(2)
            with ncol1:
                st.metric("Original Min / Max", f"{input_img.min()} / {input_img.max()}")
                st.metric("Original Mean ± Std", f"{input_img.mean():.2f} ± {input_img.std():.2f}")
            with ncol2:
                st.metric("Normalized Min / Max", f"{normalized.min():.2f} / {normalized.max():.2f}")
                st.metric("Normalized Mean ± Std", f"{normalized.mean():.2f} ± {normalized.std():.2f}")

# ==============================================================================
# TAB 5: WEEK 02 — SPATIAL CONTRAST ENHANCEMENT, DENOISING & SHARPENING
# ==============================================================================
elif menu_choice == "5. (W2) Spatial Contrast Enhancement & Filtering":
    st.header("✨ Week 02 Topics 1 & 2: Spatial Contrast Enhancement, Denoising & Sharpening")
    st.markdown("Compare Global Histogram Equalization against CLAHE in CIE LAB space, test edge-preserving Bilateral/NLM denoising, and isolate fine cortical bone edges with Unsharp Masking & Laplacian sharpening.")

    input_img, img_name, _ = _pick_xray_source("w2_spatial")

    if input_img is not None:
        # Downscale huge 4000px normal images automatically for snappy live slider interaction if > 1024px
        work_img = input_img
        if max(input_img.shape[:2]) > 1024:
            work_img = resize_image(input_img, (1024, 1024), preserve_aspect_ratio=True)
            st.caption(f"ℹ️ High-resolution radiograph `{img_name}` ({input_img.shape[1]}×{input_img.shape[0]} px) proportionally scaled to `{work_img.shape[1]}×{work_img.shape[0]} px` for real-time slider responsiveness.")

        w2_tab1, w2_tab2 = st.tabs([
            "Topic 1: Contrast Enhancement (CLAHE vs. Global HE / Gamma)",
            "Topic 2: Spatial Denoising (Bilateral / NLM / Gaussian / Median) & Sharpening"
        ])

        # ----------------------------------------------------------------------
        # WEEK 02 TOPIC 1: CONTRAST ENHANCEMENT
        # ----------------------------------------------------------------------
        with w2_tab1:
            c_ctrl, c_view = st.columns([1, 2])
            with c_ctrl:
                st.subheader("⚙️ Contrast Controls")
                contrast_op = st.selectbox(
                    "Enhancement Algorithm:",
                    [
                        "CLAHE (Contrast Limited Adaptive HE)",
                        "Global Histogram Equalization (HE)",
                        "Power-Law (Gamma) Correction",
                        "Linear Brightness & Contrast",
                    ]
                )

                if contrast_op.startswith("CLAHE"):
                    clip_val = st.slider("CLAHE Clip Limit:", min_value=1.0, max_value=8.0, value=2.5, step=0.5)
                    grid_sz = st.select_slider("Tile Grid Size:", options=[4, 8, 16, 32], value=8)
                    proc_c = apply_clahe(work_img, clip_limit=clip_val, tile_grid_size=(grid_sz, grid_sz))
                    st.info("CLAHE partitions the X-ray into contextual tiles, clips local peaks to avoid amplifying dark-air quantum noise, and equalizes only the L* channel in LAB space.")
                elif contrast_op.startswith("Global"):
                    proc_c = equalize_histogram(work_img)
                    st.warning("Notice how Global HE over-brightens empty dark air backgrounds in orthopedic X-rays compared to CLAHE.")
                elif contrast_op.startswith("Power-Law"):
                    gamma_val = st.slider("Gamma Exponent (γ):", min_value=0.1, max_value=2.5, value=0.6, step=0.1)
                    proc_c = apply_gamma_correction(work_img, gamma=gamma_val)
                    st.latex(r"s = 255 \cdot \left(\frac{r}{255}\right)^\gamma")
                else:
                    alpha_val = st.slider("Contrast Multiplier (α):", min_value=0.2, max_value=3.0, value=1.2, step=0.1)
                    beta_val = st.slider("Brightness Offset (β):", min_value=-100, max_value=100, value=10, step=5)
                    proc_c = adjust_brightness_contrast(work_img, alpha=alpha_val, beta=beta_val)
                    st.latex(r"g(x, y) = \alpha \cdot f(x, y) + \beta")

                t_before = _tenengrad_focus(work_img)
                t_after = _tenengrad_focus(proc_c)
                e_before = _shannon_entropy(work_img)
                e_after = _shannon_entropy(proc_c)
                st.metric("Tenengrad Edge Focus", f"{t_after}", f"{t_after - t_before:+.2f}")
                st.metric("Shannon Entropy (bits)", f"{e_after}", f"{e_after - e_before:+.3f}")

            with c_view:
                fig_cmp = create_side_by_side_comparison(work_img, proc_c, title_orig=f"Original ({img_name})", title_proc=contrast_op)
                st.pyplot(fig_cmp)
                plt.close(fig_cmp)

                fig_hcmp = plot_histogram_comparison(work_img, proc_c)
                st.pyplot(fig_hcmp)
                plt.close(fig_hcmp)

        # ----------------------------------------------------------------------
        # WEEK 02 TOPIC 2: DENOISING & SHARPENING
        # ----------------------------------------------------------------------
        with w2_tab2:
            d_ctrl, d_view = st.columns([1, 2])
            with d_ctrl:
                st.subheader("⚙️ Filter & Sharpening Controls")
                sim_noise = st.checkbox("Benchmark Mode: Inject Synthetic Gaussian Noise (seed=42)", value=False)
                sigma_noise = 20
                if sim_noise:
                    sigma_noise = st.slider("Noise Std Dev (σ):", min_value=5, max_value=50, value=20, step=5)
                    rng = np.random.RandomState(42)
                    noisy_in = np.clip(work_img.astype(np.float32) + rng.normal(0, sigma_noise, work_img.shape), 0, 255).astype(np.uint8)
                else:
                    noisy_in = work_img

                spatial_mode = st.selectbox(
                    "Spatial Operator:",
                    [
                        "Bilateral Filter (Edge-Preserving Denoising)",
                        "Gaussian Blur Filter",
                        "Median Filter",
                        "Box Averaging Filter",
                        "Non-Local Means (NLM) Denoising",
                        "Unsharp Masking (High-Boost Sharpening)",
                        "Laplacian 2nd-Order Sharpening",
                    ]
                )

                if spatial_mode.startswith("Bilateral"):
                    d_val = st.slider("Neighborhood Diameter (d):", 3, 15, 9, 2)
                    sc = st.slider("Sigma Color (Intensity Range):", 10.0, 150.0, 75.0, 5.0)
                    ss = st.slider("Sigma Space (Coordinate Dist):", 10.0, 150.0, 75.0, 5.0)
                    proc_d = apply_spatial_filter(noisy_in, filter_type="bilateral", d=d_val, sigma_color=sc, sigma_space=ss)
                    st.info("Bilateral filtering weights both spatial closeness and intensity similarity, smoothing quantum mottle while keeping cortical bone edges crisp.")
                elif spatial_mode.startswith("Gaussian"):
                    k_sz = st.select_slider("Kernel Size:", [3, 5, 7, 9, 11], value=5)
                    sig = st.slider("Sigma:", 0.5, 5.0, 1.5, 0.5)
                    proc_d = apply_spatial_filter(noisy_in, filter_type="gaussian", kernel_size=k_sz, sigma=sig)
                elif spatial_mode.startswith("Median"):
                    k_sz = st.select_slider("Kernel Size:", [3, 5, 7, 9, 11], value=5)
                    proc_d = apply_spatial_filter(noisy_in, filter_type="median", kernel_size=k_sz)
                elif spatial_mode.startswith("Box"):
                    k_sz = st.select_slider("Kernel Size:", [3, 5, 7, 9, 11], value=5)
                    proc_d = apply_spatial_filter(noisy_in, filter_type="box", kernel_size=k_sz)
                elif spatial_mode.startswith("Non-Local"):
                    sig_nlm = st.slider("Denoising Strength (sigma):", 0.5, 3.0, 1.5, 0.5)
                    proc_d = apply_spatial_filter(noisy_in, filter_type="nlm", sigma=sig_nlm)
                elif spatial_mode.startswith("Unsharp"):
                    k_sz = st.select_slider("Blur Kernel Size:", [3, 5, 7, 9], value=5)
                    boost = st.slider("Boost Amount (k):", 0.5, 4.0, 1.8, 0.2)
                    thresh = st.slider("Noise Threshold:", 0, 25, 3, 1)
                    proc_d = apply_unsharp_mask(noisy_in, kernel_size=k_sz, amount=boost, threshold=thresh)
                else:
                    lap_alpha = st.slider("Laplacian Alpha (α):", 0.1, 1.5, 0.4, 0.1)
                    proc_d = apply_laplacian_sharpening(noisy_in, alpha=lap_alpha, kernel_size=3)

                if sim_noise:
                    st.markdown("**Synthetic Benchmark Recovery (vs. Clean X-Ray):**")
                    p_noisy = compute_psnr(work_img, noisy_in)
                    p_filt = compute_psnr(work_img, proc_d)
                    ch_axis = 2 if work_img.ndim == 3 else None
                    s_noisy = compute_ssim(work_img, noisy_in, channel_axis=ch_axis)
                    s_filt = compute_ssim(work_img, proc_d, channel_axis=ch_axis)
                    st.metric("PSNR (dB)", f"{p_filt:.2f} dB", f"{p_filt - p_noisy:+.2f} dB vs. noisy")
                    st.metric("SSIM Structure", f"{s_filt:.3f}", f"{s_filt - s_noisy:+.3f} vs. noisy")
                else:
                    t_b = _tenengrad_focus(noisy_in)
                    t_a = _tenengrad_focus(proc_d)
                    st.metric("Tenengrad Focus Index", f"{t_a}", f"{t_a - t_b:+.2f}")

            with d_view:
                title_left = f"Noisy Input (σ={sigma_noise})" if sim_noise else f"Original ({img_name})"
                fig_d = create_side_by_side_comparison(noisy_in, proc_d, title_orig=title_left, title_proc=spatial_mode)
                st.pyplot(fig_d)
                plt.close(fig_d)

# ==============================================================================
# TAB 6: WEEK 03 — FREQUENCY DOMAIN ANALYSIS & WAVELETS LABORATORY
# ==============================================================================
elif menu_choice == "6. (W3) Frequency Domain & Wavelet Lab":
    st.header("🌐 Week 03 Topics 1 & 2: 2D-FFT Spectral Filtering & 2D Haar Wavelets")
    st.markdown("Inspect centered 2D Discrete Fourier Transform spectra, tune Ideal/Butterworth/Gaussian Low-Pass and High-Pass filters, compare Gibbs ringing artifacts, and compute 2D Haar Discrete Wavelet subbands on Tibia & Fibula radiographs.")

    input_img, img_name, _ = _pick_xray_source("w3_freq")

    if input_img is not None:
        gray_img = cv2.cvtColor(input_img, cv2.COLOR_RGB2GRAY) if input_img.ndim == 3 else input_img
        if max(gray_img.shape) > 768:
            gray_img = resize_image(gray_img, (512, 512), preserve_aspect_ratio=True)
            st.caption(f"ℹ️ High-resolution radiograph `{img_name}` proportionally scaled to `{gray_img.shape[1]}×{gray_img.shape[0]} px` for fast 2D-FFT & DWT execution.")

        subtab1, subtab2, subtab3 = st.tabs([
            "Topic 1A: 2D-FFT Spectrum & 5-Stage Filtering Pipeline",
            "Topic 1B: Gibbs Ringing & Filter Comparison",
            "Topic 2: 2D Haar Wavelet Decomposition (DWT)"
        ])

        with subtab1:
            st.subheader("Interactive 2D Frequency Domain Filtering Pipeline")
            f_shift, mag_spec, phase_spec = compute_2d_fft(gray_img)

            fcol1, fcol2, fcol3 = st.columns(3)
            with fcol1:
                filter_family = st.selectbox("Filter Transfer Function:", ["Gaussian", "Butterworth", "Ideal"])
            with fcol2:
                pass_direction = st.selectbox("Filter Pass Type:", ["Low-Pass (Smoothing)", "High-Pass (Bone Edge Isolation)"])
            with fcol3:
                max_dim = min(gray_img.shape) // 2
                cutoff_d0 = st.slider("Cutoff Radius D₀ (px):", min_value=5, max_value=max(30, max_dim), value=30, step=5)

            bw_order = 2
            if filter_family == "Butterworth":
                bw_order = st.slider("Butterworth Order (n):", min_value=1, max_value=8, value=2, step=1)

            ptype = "low" if "Low-Pass" in pass_direction else "high"
            h_filter = create_frequency_filter(
                gray_img.shape,
                filter_type=filter_family.lower(),
                pass_type=ptype,
                cutoff=cutoff_d0,
                order=bw_order
            )

            g_shift, filtered_mag = apply_frequency_filter(f_shift, h_filter)
            reconstructed_img = reconstruct_idft(g_shift)

            fig_pipeline = plot_frequency_filtering_pipeline(
                gray_img,
                mag_spec,
                h_filter,
                filtered_mag,
                reconstructed_img,
                filter_label=f"{filter_family} {ptype.upper()}"
            )
            st.pyplot(fig_pipeline)
            plt.close(fig_pipeline)

            p_val = compute_psnr(gray_img, reconstructed_img)
            s_val = compute_ssim(gray_img, reconstructed_img)
            m1, m2 = st.columns(2)
            m1.metric("PSNR (Filtered vs. Input)", f"{p_val:.2f} dB")
            m2.metric("SSIM Structure Preservation", f"{s_val:.4f}")

            if filter_family == "Gaussian":
                st.latex(r"H_{\text{GLPF}}(u, v) = \exp\left(-\frac{D^2(u, v)}{2D_0^2}\right), \quad H_{\text{GHPF}}(u, v) = 1 - H_{\text{GLPF}}(u, v)")
            elif filter_family == "Butterworth":
                st.latex(r"H_{\text{BLPF}}(u, v) = \frac{1}{1 + \left[\frac{D(u, v)}{D_0}\right]^{2n}}, \quad H_{\text{BHPF}}(u, v) = \frac{1}{1 + \left[\frac{D_0}{D(u, v)}\right]^{2n}}")
            else:
                st.latex(r"H_{\text{ILPF}}(u, v) = \begin{cases} 1 & D(u, v) \le D_0 \\ 0 & D(u, v) > D_0 \end{cases}, \quad H_{\text{IHPF}}(u, v) = 1 - H_{\text{ILPF}}(u, v)")

            with st.expander("🔬 View Centered Magnitude & Phase Spectrum [-π to +π rad]"):
                fig_phase = plot_frequency_spectrum(mag_spec, phase_spectrum=phase_spec)
                st.pyplot(fig_phase)
                plt.close(fig_phase)

        with subtab2:
            st.subheader("Gibbs Phenomenon & Ringing Artifact Analysis")
            st.markdown("An Ideal Low-Pass Filter abruptly truncates frequency components, creating a 2D sinc spatial impulse response whose sidelobes manifest as concentric ringing waves around bone edges. A Gaussian filter guarantees zero spatial ringing.")

            ring_cutoff = st.slider("Comparison Cutoff D₀ (px):", min_value=10, max_value=80, value=25, step=5, key="ring_cutoff")
            ringing_results = analyze_ringing_artifacts(gray_img, cutoff=ring_cutoff, order=2)

            c_id, c_bw, c_ga = st.columns(3)
            for col, fkey, label in [(c_id, "ideal", "1. Ideal LPF"), (c_bw, "butterworth", "2. Butterworth LPF (n=2)"), (c_ga, "gaussian", "3. Gaussian LPF")]:
                with col:
                    rec = ringing_results[fkey]["reconstructed"]
                    st.markdown(f"### {label}")
                    st.image(
                        rec,
                        caption=f"MSE: {ringing_results[fkey]['mse_to_original']} | PSNR: {compute_psnr(gray_img, rec):.2f} dB | SSIM: {compute_ssim(gray_img, rec):.4f}",
                        use_container_width=True
                    )
                    if fkey == "ideal":
                        st.warning(ringing_results[fkey]["ringing_assessment"])
                    elif fkey == "butterworth":
                        st.info(ringing_results[fkey]["ringing_assessment"])
                    else:
                        st.success(ringing_results[fkey]["ringing_assessment"])

        with subtab3:
            st.subheader("2D Discrete Haar Wavelet Transform (DWT)")
            st.markdown("Decomposes radiograph spatial information into four multi-resolution subbands: Approximation (LL), Horizontal Bone Edges (LH), Vertical Bone Shaft Edges (HL), and Diagonal Fracture/Trabecular Details (HH).")

            wavelet_res = haar_wavelet_decompose_2d(gray_img)
            m_approx, m_det = st.columns(2)
            m_approx.metric("Approximation Energy (LL)", f"{wavelet_res['energy_approximation_pct']}%", "Smooth Anatomical Structure")
            m_det.metric("Detail Subbands Energy (LH+HL+HH)", f"{wavelet_res['energy_details_pct']}%", "Sharp Cortical Edges & Fracture Lines")

            fig_wavelet = plot_wavelet_subbands(wavelet_res)
            st.pyplot(fig_wavelet)
            plt.close(fig_wavelet)

# ==============================================================================
# TAB 7: WEEK 04 — SEGMENTATION & MATHEMATICAL MORPHOLOGY LABORATORY
# ==============================================================================
elif menu_choice == "7. (W4) Segmentation & Morphology Lab":
    st.header("✂️ Week 04 Topics 1 & 2: Thresholding, Edge Detection & Morphology")
    st.markdown("Isolate tibia & fibula cortical bone regions using Otsu and Adaptive Gaussian thresholding, extract 1-pixel bone/fracture edges with Canny & Sobel/Scharr, clean binary masks with mathematical morphology, and separate bone shafts via Watershed.")

    input_img, img_name, _ = _pick_xray_source("w4_seg")

    if input_img is not None:
        work_img = input_img
        if max(work_img.shape[:2]) > 1024:
            work_img = resize_image(work_img, (768, 768), preserve_aspect_ratio=True)
            st.caption(f"ℹ️ High-resolution radiograph `{img_name}` proportionally scaled to `{work_img.shape[1]}×{work_img.shape[0]} px` for fast segmentation rendering.")

        s_tab1, s_tab2, s_tab3 = st.tabs([
            "Topic 1A: Thresholding & Binarization",
            "Topic 1B: Gradient & Canny Edge Detection",
            "Topic 2: Mathematical Morphology & Watershed"
        ])

        with s_tab1:
            t_ctrl, t_view = st.columns([1, 2])
            with t_ctrl:
                t_method = st.selectbox(
                    "Thresholding Method:",
                    ["Otsu Optimal Thresholding", "Adaptive Gaussian Thresholding", "Adaptive Mean Thresholding", "Manual Global Thresholding"]
                )
                if t_method.startswith("Otsu"):
                    mask_out, t_info = apply_thresholding(work_img, method="otsu")
                    st.success(f"Optimal Otsu Threshold T* = **{t_info['threshold_value']}**")
                    st.latex(r"\sigma_b^2(T) = \omega_0(T)\omega_1(T)[\mu_0(T) - \mu_1(T)]^2")
                elif t_method.startswith("Adaptive Gaussian"):
                    blk = st.slider("Local Block Size (Odd):", 5, 51, 15, 2)
                    c_val = st.slider("Offset Constant (C):", -10.0, 15.0, 3.0, 0.5)
                    mask_out, t_info = apply_thresholding(work_img, method="adaptive_gaussian", block_size=blk, c_val=c_val)
                elif t_method.startswith("Adaptive Mean"):
                    blk = st.slider("Local Block Size (Odd):", 5, 51, 15, 2)
                    c_val = st.slider("Offset Constant (C):", -10.0, 15.0, 3.0, 0.5)
                    mask_out, t_info = apply_thresholding(work_img, method="adaptive_mean", block_size=blk, c_val=c_val)
                else:
                    cutoff_t = st.slider("Manual Cutoff Threshold (T):", 0, 255, 128, 1)
                    mask_out, t_info = apply_thresholding(work_img, method="manual", threshold=cutoff_t)

                st.metric("Foreground Coverage", f"{t_info['foreground_pct']}%")
                st.metric("Background Coverage", f"{t_info['background_pct']}%")

            with t_view:
                fig_t = create_side_by_side_comparison(work_img, mask_out, title_orig=f"Original ({img_name})", title_proc=t_method)
                st.pyplot(fig_t)
                plt.close(fig_t)

        with s_tab2:
            e_ctrl, e_view = st.columns([1, 2])
            with e_ctrl:
                e_method = st.selectbox("Edge Operator:", ["Canny (Hysteresis)", "Sobel Gradient", "Scharr Gradient", "Laplacian of Gaussian (LoG)"])
                if e_method.startswith("Canny"):
                    tl = st.slider("Lower Threshold (T_low):", 10, 150, 50, 5)
                    th = st.slider("Upper Threshold (T_high):", 50, 250, 150, 5)
                    edge_out, e_info = detect_edges(work_img, method="canny", t_low=tl, t_high=th)
                elif e_method.startswith("Sobel"):
                    ks = st.select_slider("Kernel Aperture:", [3, 5, 7], value=3)
                    edge_out, e_info = detect_edges(work_img, method="sobel", ksize=ks)
                elif e_method.startswith("Scharr"):
                    edge_out, e_info = detect_edges(work_img, method="scharr")
                else:
                    ks = st.select_slider("Kernel Aperture:", [3, 5, 7], value=3, key="log_ks")
                    edge_out, e_info = detect_edges(work_img, method="log", ksize=ks)

                st.metric("Detected Edge Density", f"{e_info['edge_density_pct']}%")

            with e_view:
                fig_e = create_side_by_side_comparison(work_img, edge_out, title_orig=f"Original ({img_name})", title_proc=e_method)
                st.pyplot(fig_e)
                plt.close(fig_e)

        with s_tab3:
            m_ctrl, m_view = st.columns([1, 2])
            with m_ctrl:
                m_mode = st.radio("Select Region/Shape Method:", ["Mathematical Morphology", "Distance-Transform Watershed"])
                if m_mode == "Mathematical Morphology":
                    m_op = st.selectbox("Morphological Operator:", ["opening", "closing", "erosion", "dilation", "gradient", "tophat", "blackhat"])
                    se_shape = st.selectbox("Structuring Element:", ["ellipse", "rect", "cross"])
                    se_k = st.select_slider("Kernel Size:", [3, 5, 7, 9, 11], value=5)
                    iters = st.slider("Iterations:", 1, 5, 1, 1)
                    morph_out, m_info = apply_morphology(work_img, op=m_op, shape=se_shape, kernel_size=se_k, iterations=iters)
                    st.metric("Structuring Element", m_info["structuring_element"])
                    st.metric("Result Coverage", f"{m_info['foreground_pct']}%")
                    right_title = f"Morphology: {m_op} ({se_shape} {se_k}x{se_k})"
                else:
                    dist_r = st.slider("Foreground Distance Ratio:", 0.10, 0.85, 0.35, 0.05)
                    open_k = st.select_slider("Pre-Opening Kernel:", [3, 5, 7], value=3)
                    morph_out, _, ws_info = apply_watershed_segmentation(work_img, min_dist_ratio=dist_r, opening_ksize=open_k)
                    st.metric("Separated Bone/Foreground Regions", ws_info["detected_regions"])
                    st.metric("Max Euclidean Distance", f"{ws_info['max_distance_px']} px")
                    right_title = f"Watershed Boundaries ({ws_info['detected_regions']} regions)"

            with m_view:
                fig_m = create_side_by_side_comparison(work_img, morph_out, title_orig=f"Original ({img_name})", title_proc=right_title)
                st.pyplot(fig_m)
                plt.close(fig_m)

# ==============================================================================
# TAB 8: WEEK 05 — FEATURE EXTRACTION & INTELLIGENT ANALYTICS
# ==============================================================================
elif menu_choice == "8. (W5) Feature Extraction & Intelligent Analytics":
    st.header("🧠 Week 05 Topics 1 & 2: Multi-Scale Features & Intelligent Analytics")
    st.markdown("Extract intensity statistical moments, GLCM Haralick textures, contour & Hu Invariant Moments, and run real-time Quality Degradation + Scoped Fracture Screening inference.")

    input_img, img_name, _ = _pick_xray_source("w5_feat")

    if input_img is not None:
        work_img = input_img if max(input_img.shape[:2]) <= 1024 else resize_image(input_img, (768, 768), preserve_aspect_ratio=True)

        tab_f1, tab_f2 = st.tabs([
            "Topic 1: Moments, GLCM Texture & Hu Invariants",
            "Topic 2: Intelligent Quality & Fracture Screening Analytics"
        ])

        with tab_f1:
            feats = compile_feature_vector(work_img)
            col_s, col_g, col_h = st.columns(3)

            with col_s:
                st.subheader("1. Intensity Moments")
                s_dict = {k: v for k, v in feats.items() if k.startswith("stat_") or k.startswith("grad_")}
                st.dataframe(pd.DataFrame(list(s_dict.items()), columns=["Feature", "Value"]), use_container_width=True, hide_index=True)

            with col_g:
                st.subheader("2. GLCM Haralick Texture")
                g_dict = {k: v for k, v in feats.items() if k.startswith("glcm_")}
                st.dataframe(pd.DataFrame(list(g_dict.items()), columns=["GLCM Property", "Mean Value"]), use_container_width=True, hide_index=True)

            with col_h:
                st.subheader("3. Shape & Hu Invariants")
                h_dict = {k: v for k, v in feats.items() if k.startswith("shape_") or k.startswith("hu_")}
                st.dataframe(pd.DataFrame(list(h_dict.items()), columns=["Descriptor", "Value"]), use_container_width=True, hide_index=True)

            feat_df = pd.DataFrame([{"radiograph": img_name, **feats}])
            st.download_button(
                "📥 Download Extracted Feature Vector (CSV)",
                data=feat_df.to_csv(index=False).encode("utf-8"),
                file_name="xray_features.csv",
                mime="text/csv"
            )

        with tab_f2:
            st.subheader("Live Radiograph Quality & Screening Inference")
            q_idx = compute_quality_index(work_img)
            c_q1, c_q2, c_q3, c_q4 = st.columns(4)
            c_q1.metric("Overall Quality Index", f"{q_idx['quality_score_100']} / 100")
            c_q2.metric("Contrast Score", f"{q_idx['contrast_component']} / 100")
            c_q3.metric("Sharpness Score", f"{q_idx['sharpness_component']} / 100")
            c_q4.metric("Entropy Score", f"{q_idx['entropy_component']} / 100")

            q_bundle = load_or_train_quality_bundle()
            f_bundle = load_or_train_fracture_bundle()

            q_pred = predict_with_model_bundle(q_bundle, work_img)
            f_pred = predict_with_model_bundle(f_bundle, work_img)

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.markdown("### 1. Quality Degradation Classifier (RF)")
                st.success(f"Predicted Condition: **{q_pred['predicted_label']}**")
                st.bar_chart(pd.Series(q_pred["probabilities_pct"], name="Confidence (%)"))
                st.caption(
                    f"Zero-Leakage Held-Out Test Performance (n={q_bundle['test_samples']}): "
                    f"**RF Accuracy = {q_bundle['rf_metrics']['accuracy']*100:.2f}%** vs. "
                    f"Logistic Baseline = {q_bundle['baseline_metrics']['accuracy']*100:.2f}%"
                )

            with p_col2:
                st.markdown("### 2. Scoped Fracture Screening Baseline (RF)")
                st.info(f"Predicted Category: **{f_pred['predicted_label']}**")
                st.bar_chart(pd.Series(f_pred["probabilities_pct"], name="Probability (%)"))
                st.warning(
                    "⚠️ **Academic Honesty Note:** Even after 224×224 grayscale standardization, `fracture/` and `normal/` folders come from different acquisition sources "
                    "(pre-cropped RGB vs. crisp clinical high-res Grayscale), creating residual edge-sharpness domain cues beyond fracture pathology alone."
                )

            st.subheader("Top Random Forest Feature Importances (Quality Classifier)")
            st.dataframe(pd.DataFrame(q_bundle["top_features"]), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 9: WEEKS 06-07 — QUANTITATIVE EVALUATION & FINAL SUBMISSION READINESS
# ==============================================================================
elif menu_choice == "9. (W6–W7) Quantitative Evaluation & Submission Readiness":
    st.header("📏 Weeks 06–07: Evaluation Benchmarking, Latency Profiling & Final Package")
    st.success("✅ **All 4 Compulsory Review Packages & Final Submission Deliverables are 100% Complete (Target: 22 Dec 2026).**")

    input_img, img_name, _ = _pick_xray_source("w6_eval")

    if input_img is not None:
        work_img = input_img if max(input_img.shape[:2]) <= 768 else resize_image(input_img, (512, 512), preserve_aspect_ratio=True)

        ev_col1, ev_col2 = st.columns([1, 1])
        with ev_col1:
            st.subheader("No-Reference Quality Metrics (Raw X-Ray)")
            nr = compute_no_reference_metrics(work_img)
            st.dataframe(pd.DataFrame(list(nr.items()), columns=["Metric", "Value"]), use_container_width=True, hide_index=True)

        with ev_col2:
            st.subheader("Full-Reference Restoration Check (CLAHE vs. Gaussian Noise σ=15)")
            rng = np.random.RandomState(42)
            noisy = np.clip(work_img.astype(np.float32) + rng.normal(0, 15, work_img.shape), 0, 255).astype(np.uint8)
            bilat = apply_spatial_filter(noisy, filter_type="bilateral", d=9, sigma_color=75, sigma_space=75)
            fr_noisy = compute_full_reference_metrics(work_img, noisy)
            fr_bilat = compute_full_reference_metrics(work_img, bilat)
            comp_df = pd.DataFrame([
                {"Variant": "Noisy Input (σ=15)", **fr_noisy},
                {"Variant": "Bilateral Restored", **fr_bilat},
            ])
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("⚡ Live End-to-End Pipeline Runtime Profiler")
        stages = benchmark_pipeline_efficiency(work_img)
        stages_df = pd.DataFrame(stages)
        st.dataframe(stages_df, use_container_width=True, hide_index=True)
        st.bar_chart(stages_df.set_index("Stage")["Latency (ms)"])

    st.divider()
    st.subheader("🎓 Final Submission & Review Checklist (22 Dec 2026)")
    st.markdown("""
    - **Automated Test Suite (`python -m pytest tests/ -v`):** **46 / 46 Passing (100% Pass Rate)** across all 8 test modules.
    - **Reports & Documentation:**
      - `reports/final_report/FINAL_PROJECT_REPORT.md`
      - `docs/EXPLANATION_DOCUMENT.md`, `docs/DEMO_SCRIPT.md`, `docs/VIVA_QUESTIONS.md`, `docs/DATASET_CARD.md`
      - Weekly Progress Reports: `reports/Week 1.md` through `reports/Week 7.md`
    - **Deployment Ready:** Unified `Dockerfile` + `docker-compose.yml` merging `server.py` and `frontend/` on a single port (`5000`).
    """)
