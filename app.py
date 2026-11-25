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
from src.preprocessing import (
    convert_color_space,
    resize_image,
    normalize_dynamic_range,
)
from src.enhancement import (
    adjust_brightness_contrast,
    apply_gamma_correction,
    equalize_histogram,
    apply_clahe,
    apply_spatial_filter,
    apply_unsharp_mask,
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
# TAB 4: SPATIAL PREPROCESSING & ENHANCEMENT LABORATORY
# ==============================================================================
elif menu_choice == "4. Spatial Preprocessing & Enhancement (W2-W3)":
    st.header("✨ Modules 2 & 3: Spatial Preprocessing, Contrast Enhancement & Filtering")
    st.markdown("Test and compare point transformations, histogram equalization, CLAHE, spatial filtering, and sharpening on bio-imaging samples.")

    # Upload or sample image loader
    uploaded_lab_file = st.file_uploader(
        "Upload Image for Spatial Enhancement:",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        key="enhancement_uploader"
    )

    if uploaded_lab_file is not None:
        try:
            raw_img, meta = load_image(uploaded_lab_file)

            # Controls layout: 2 columns
            col_ctrl, col_view = st.columns([1, 2])

            with col_ctrl:
                st.subheader("⚙️ Processing Controls")

                # Operation Selector
                op_mode = st.selectbox(
                    "Select Enhancement Operation:",
                    [
                        "Global Histogram Equalization (HE)",
                        "Contrast Limited Adaptive HE (CLAHE)",
                        "Brightness & Contrast Linear Adjustment",
                        "Power-Law (Gamma) Correction",
                        "Spatial Denoising Filter (Gaussian / Median / Bilateral)",
                        "Unsharp Masking Sharpening",
                        "Color Space Conversion"
                    ]
                )

                processed_img = raw_img.copy()
                op_description = ""

                if op_mode == "Global Histogram Equalization (HE)":
                    op_description = "Stretches global dynamic range by linearizing the Cumulative Distribution Function (CDF). Notice potential noise amplification in uniform backgrounds."
                    processed_img = equalize_histogram(raw_img)

                elif op_mode == "Contrast Limited Adaptive HE (CLAHE)":
                    op_description = "Divides the image into contextual tiles, clips local histograms to prevent noise saturation, and interpolates across tile boundaries."
                    clip_val = st.slider("CLAHE Clip Limit", min_value=1.0, max_value=8.0, value=2.5, step=0.5)
                    grid_sz = st.select_slider("Tile Grid Size", options=[4, 8, 16, 32], value=8)
                    processed_img = apply_clahe(raw_img, clip_limit=clip_val, tile_grid_size=(grid_sz, grid_sz))

                elif op_mode == "Brightness & Contrast Linear Adjustment":
                    op_description = "Applies g(x, y) = alpha * f(x, y) + beta. Alpha scales contrast; beta shifts brightness."
                    alpha_val = st.slider("Contrast Multiplier (Alpha)", min_value=0.2, max_value=3.0, value=1.2, step=0.1)
                    beta_val = st.slider("Brightness Offset (Beta)", min_value=-100, max_value=100, value=10, step=5)
                    processed_img = adjust_brightness_contrast(raw_img, alpha=alpha_val, beta=beta_val)

                elif op_mode == "Power-Law (Gamma) Correction":
                    op_description = "Applies s = 255 * (r / 255)^gamma. Gamma < 1.0 expands dark shadow regions; Gamma > 1.0 compresses highlights."
                    gamma_val = st.slider("Gamma Exponent", min_value=0.1, max_value=3.0, value=0.6, step=0.1)
                    processed_img = apply_gamma_correction(raw_img, gamma=gamma_val)

                elif op_mode == "Spatial Denoising Filter (Gaussian / Median / Bilateral)":
                    ftype = st.selectbox("Filter Algorithm:", ["Gaussian", "Median", "Bilateral", "Box"])
                    k_sz = st.select_slider("Kernel Size (Odd)", options=[3, 5, 7, 9, 11], value=5)
                    if ftype.lower() == "gaussian":
                        sig = st.slider("Gaussian Sigma", min_value=0.5, max_value=5.0, value=1.5, step=0.5)
                        processed_img = apply_spatial_filter(raw_img, filter_type="gaussian", kernel_size=k_sz, sigma=sig)
                    elif ftype.lower() == "median":
                        processed_img = apply_spatial_filter(raw_img, filter_type="median", kernel_size=k_sz)
                    elif ftype.lower() == "bilateral":
                        st.caption("Bilateral filtering combines geometric distance and photometric range similarity for edge preservation.")
                        d_val = st.slider("Neighborhood Diameter (d)", min_value=3, max_value=15, value=9, step=2)
                        s_color = st.slider("Sigma Color (Intensity Distance)", min_value=10.0, max_value=150.0, value=75.0, step=5.0)
                        s_space = st.slider("Sigma Space (Coordinate Distance)", min_value=10.0, max_value=150.0, value=75.0, step=5.0)
                        processed_img = apply_spatial_filter(
                            raw_img, filter_type="bilateral", d=d_val, sigma_color=s_color, sigma_space=s_space
                        )
                    else:
                        processed_img = apply_spatial_filter(raw_img, filter_type="box", kernel_size=k_sz)

                elif op_mode == "Unsharp Masking Sharpening":
                    op_description = "Calculates high-frequency spatial mask [f(x, y) - f_blurred(x, y)] and scales it by a boost factor to sharpen boundaries."
                    k_sz = st.select_slider("Blur Kernel Size", options=[3, 5, 7, 9], value=5)
                    boost = st.slider("Sharpening Boost (Amount)", min_value=0.5, max_value=4.0, value=1.8, step=0.2)
                    thresh = st.slider("Noise Suppression Threshold", min_value=0, max_value=25, value=3, step=1)
                    processed_img = apply_unsharp_mask(raw_img, kernel_size=k_sz, amount=boost, threshold=thresh)

                elif op_mode == "Color Space Conversion":
                    target_space = st.selectbox("Target Color Space:", ["GRAY", "HSV", "LAB", "YCRCB"])
                    converted = convert_color_space(raw_img, target_space)
                    processed_img = converted

                st.info(op_description)

            with col_view:
                st.subheader("🖼️ Comparative Viewport")
                fig_cmp = create_side_by_side_comparison(
                    raw_img,
                    processed_img,
                    title_orig=f"Original ({meta['width']}x{meta['height']})",
                    title_proc=f"Enhanced: {op_mode}"
                )
                st.pyplot(fig_cmp)
                plt.close(fig_cmp)

                st.subheader("📊 Dynamic Range & Histogram Comparison")
                fig_hist_cmp = plot_histogram_comparison(raw_img, processed_img)
                st.pyplot(fig_hist_cmp)
                plt.close(fig_hist_cmp)

        except Exception as e:
            st.error(f"Processing Error: {e}")
    else:
        st.info("👆 Please upload an image above to begin testing spatial enhancement and filtering.")

# ==============================================================================
# TAB 5: FREQUENCY DOMAIN ANALYSIS & FILTERING LABORATORY
# ==============================================================================
elif menu_choice == "5. Frequency Domain Analysis (W3)":
    st.header("🌐 Module 4: 2D-FFT Spectral Analysis & Frequency Domain Filtering")
    st.markdown("Analyze 2D Discrete Fourier Transforms, design frequency-domain filter transfer functions (Ideal, Butterworth, Gaussian), study Gibbs ringing phenomenon, and explore 2D Discrete Wavelet multi-resolution decomposition.")

    uploaded_freq_file = st.file_uploader(
        "Upload Image for Frequency Analysis:",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        key="freq_uploader"
    )

    if uploaded_freq_file is not None:
        try:
            raw_img, meta = load_image(uploaded_freq_file, as_gray=True)

            subtab1, subtab2, subtab3 = st.tabs([
                "1. 2D-FFT Spectrum & Filtering Pipeline",
                "2. Gibbs Ringing & Filter Comparison",
                "3. 2D Haar Wavelet Decomposition (DWT)"
            ])

            # ------------------------------------------------------------------
            # SUBTAB 1: 2D-FFT Spectrum & Filtering Pipeline
            # ------------------------------------------------------------------
            with subtab1:
                st.subheader("Interactive 2D Frequency Domain Filtering Pipeline")
                f_shift, mag_spec, phase_spec = compute_2d_fft(raw_img)

                fcol1, fcol2, fcol3 = st.columns(3)
                with fcol1:
                    filter_family = st.selectbox("Filter Transfer Function:", ["Gaussian", "Butterworth", "Ideal"])
                with fcol2:
                    pass_direction = st.selectbox("Filter Pass Type:", ["Low-Pass (Smoothing)", "High-Pass (Edge Isolation)"])
                with fcol3:
                    max_dim = min(raw_img.shape) // 2
                    cutoff_d0 = st.slider("Cutoff Radius D₀ (px):", min_value=5, max_value=max(30, max_dim), value=30, step=5)

                bw_order = 2
                if filter_family == "Butterworth":
                    bw_order = st.slider("Butterworth Order (n):", min_value=1, max_value=8, value=2, step=1)

                ptype = "low" if "Low-Pass" in pass_direction else "high"
                h_filter = create_frequency_filter(
                    raw_img.shape,
                    filter_type=filter_family.lower(),
                    pass_type=ptype,
                    cutoff=cutoff_d0,
                    order=bw_order
                )

                g_shift, filtered_mag = apply_frequency_filter(f_shift, h_filter)
                reconstructed_img = reconstruct_idft(g_shift)

                # 5-Stage Visualizer
                st.markdown("**Complete 5-Stage Frequency Domain Transformation Pipeline:**")
                fig_pipeline = plot_frequency_filtering_pipeline(
                    raw_img,
                    mag_spec,
                    h_filter,
                    filtered_mag,
                    reconstructed_img,
                    filter_label=f"{filter_family} {ptype.upper()}"
                )
                st.pyplot(fig_pipeline)
                plt.close(fig_pipeline)

                # Mathematical formula callout
                if filter_family == "Gaussian":
                    st.latex(r"H_{\text{GLPF}}(u, v) = \exp\left(-\frac{D^2(u, v)}{2D_0^2}\right), \quad H_{\text{GHPF}}(u, v) = 1 - H_{\text{GLPF}}(u, v)")
                elif filter_family == "Butterworth":
                    st.latex(r"H_{\text{BLPF}}(u, v) = \frac{1}{1 + \left[\frac{D(u, v)}{D_0}\right]^{2n}}, \quad H_{\text{BHPF}}(u, v) = \frac{1}{1 + \left[\frac{D_0}{D(u, v)}\right]^{2n}}")
                else:
                    st.latex(r"H_{\text{ILPF}}(u, v) = \begin{cases} 1 & D(u, v) \le D_0 \\ 0 & D(u, v) > D_0 \end{cases}, \quad H_{\text{IHPF}}(u, v) = 1 - H_{\text{ILPF}}(u, v)")

                with st.expander("🔬 View Phase Spectrum [-π to +π rad]"):
                    fig_phase = plot_frequency_spectrum(mag_spec, phase_spectrum=phase_spec)
                    st.pyplot(fig_phase)
                    plt.close(fig_phase)

            # ------------------------------------------------------------------
            # SUBTAB 2: Gibbs Ringing & Filter Comparison
            # ------------------------------------------------------------------
            with subtab2:
                st.subheader("Gibbs Phenomenon & Ringing Artifact Analysis")
                st.markdown("""
                When an Ideal Low-Pass Filter abruptly truncates frequency components, its spatial impulse response is a 2D sinc function, which exhibits concentric ripple sidelobes (Gibbs ringing).
                A Gaussian filter, in contrast, has a Fourier transform that is also Gaussian, producing **zero spatial ringing**.
                """)

                ring_cutoff = st.slider("Comparison Cutoff D₀ (px):", min_value=10, max_value=80, value=25, step=5, key="ring_cutoff")
                ringing_results = analyze_ringing_artifacts(raw_img, cutoff=ring_cutoff)

                c_id, c_bw, c_ga = st.columns(3)
                with c_id:
                    st.markdown("### 1. Ideal LPF")
                    st.image(ringing_results["ideal"]["reconstructed"], caption=f"MSE: {ringing_results['ideal']['mse_to_original']}", use_container_width=True)
                    st.warning(ringing_results["ideal"]["ringing_assessment"])

                with c_bw:
                    st.markdown("### 2. Butterworth LPF (n=2)")
                    st.image(ringing_results["butterworth"]["reconstructed"], caption=f"MSE: {ringing_results['butterworth']['mse_to_original']}", use_container_width=True)
                    st.info(ringing_results["butterworth"]["ringing_assessment"])

                with c_ga:
                    st.markdown("### 3. Gaussian LPF")
                    st.image(ringing_results["gaussian"]["reconstructed"], caption=f"MSE: {ringing_results['gaussian']['mse_to_original']}", use_container_width=True)
                    st.success(ringing_results["gaussian"]["ringing_assessment"])

            # ------------------------------------------------------------------
            # SUBTAB 3: 2D Haar Wavelet Decomposition (DWT)
            # ------------------------------------------------------------------
            with subtab3:
                st.subheader("2D Discrete Haar Wavelet Transform (DWT)")
                st.markdown("Decomposes spatial image data into four multi-resolution subbands: Approximation (LL), Horizontal Details (LH), Vertical Details (HL), and Diagonal Details (HH).")

                wavelet_res = haar_wavelet_decompose_2d(raw_img)

                m_approx, m_det = st.columns(2)
                with m_approx:
                    st.metric("Approximation Energy (LL)", f"{wavelet_res['energy_approximation_pct']}%", "Majority of Image Information")
                with m_det:
                    st.metric("Detail Subbands Energy (LH+HL+HH)", f"{wavelet_res['energy_details_pct']}%", "High-frequency Edges & Textures")

                fig_wavelet = plot_wavelet_subbands(wavelet_res)
                st.pyplot(fig_wavelet)
                plt.close(fig_wavelet)

        except Exception as e:
            st.error(f"Frequency Analysis Error: {e}")
    else:
        st.info("👆 Please upload an image above to begin frequency domain analysis and wavelet decomposition.")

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
