"""
Flask Backend Server for HTML/CSS/JS Frontend.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar
"""

import os
import io
import base64
import time
from pathlib import Path
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as compute_psnr, structural_similarity as compute_ssim

from config import RAW_DATA_DIR, ALLOWED_EXTENSIONS
from src.acquisition import load_image, extract_metadata, scan_dataset_inventory
from src.preprocessing import (
    convert_color_space,
    resize_image,
    normalize_dynamic_range,
    decompose_channels,
    clean_image_pipeline,
)
from src.enhancement import (
    adjust_brightness_contrast,
    apply_gamma_correction,
    equalize_histogram,
    apply_clahe,
    apply_spatial_filter,
    apply_unsharp_mask,
    apply_laplacian_sharpening,
    apply_negative,
    apply_log_transform,
    apply_contrast_stretching,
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
from src.feature_extraction import compile_feature_vector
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

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)


def array_to_base64_png(img_arr: np.ndarray) -> str:
    """Encodes a uint8 image array to base64 data URI."""
    if img_arr.ndim == 3:
        bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)
    else:
        bgr = img_arr
    success, buffer = cv2.imencode(".png", bgr)
    if not success:
        raise ValueError("Image encoding failed")
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def base64_to_array(b64_str: str) -> np.ndarray:
    """Decodes a base64 data URI or raw string to a canonical RGB/Gray uint8 array."""
    if "," in b64_str:
        b64_str = b64_str.split(",")[1]
    raw = base64.b64decode(b64_str)
    nparr = np.frombuffer(raw, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if img_bgr.ndim == 2:
        return cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    elif img_bgr.shape[2] == 4:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
    else:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


@app.route("/")
def index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.route("/api/dataset/inventory", methods=["GET"])
def get_inventory():
    inv = scan_dataset_inventory(RAW_DATA_DIR)
    cls_filter = request.args.get("class")
    limit = request.args.get("limit", type=int)

    files = inv.get("files", [])
    if cls_filter and cls_filter.lower() != "all":
        files = [f for f in files if f.get("class", "").lower() == cls_filter.lower()]
    if limit and limit > 0:
        files = files[:limit]

    return jsonify({
        "status": inv.get("status"),
        "directory": inv.get("directory"),
        "total_images": inv.get("total_images", 0),
        "non_image_files": inv.get("non_image_files", 0),
        "formats": inv.get("formats", {}),
        "classes": inv.get("classes", {}),
        "total_size_mb": inv.get("total_size_mb", 0),
        "filtered_count": len(files),
        "files": files,
        "message": inv.get("message", ""),
    })


@app.route("/api/dataset/image/<path:filename>", methods=["GET"])
def get_dataset_image(filename):
    base_resolved = RAW_DATA_DIR.resolve()
    p = (base_resolved / filename).resolve()
    if base_resolved not in p.parents or not p.exists() or not p.is_file():
        return jsonify({"error": "File not found"}), 404
    img, meta = load_image(p)
    b64 = array_to_base64_png(img)
    return jsonify({"filename": filename, "image": b64, "metadata": meta})


@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    try:
        img, meta = load_image(f)
        b64 = array_to_base64_png(img)
        return jsonify({"filename": f.filename, "image": b64, "metadata": meta})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ==============================================================================
# WEEK 01 DEDICATED ENDPOINTS (COLOR SPACES, RESIZING, NORMALIZATION)
# ==============================================================================
@app.route("/api/preprocess/colorspace", methods=["POST"])
def api_preprocess_colorspace():
    """Week 01 Topic 2: Color space conversion and channel decomposition."""
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    target_space = data.get("target_space", "GRAY").upper()

    try:
        converted = convert_color_space(img, target_space)
        channels_dict = decompose_channels(img, target_space)
        
        # Prepare display version for main viewport (RGB if Gray, or directly if RGB)
        if target_space in {"GRAY", "GRAYSCALE"} or converted.ndim == 2:
            display_arr = cv2.cvtColor(converted, cv2.COLOR_GRAY2RGB)
            formula_note = "Y = 0.299*R + 0.587*G + 0.114*B (ITU-R BT.601 standard luminance)"
        else:
            display_arr = converted
            formula_note = f"Transformed RGB to {target_space} color space"

        # Encode individual channels
        encoded_channels = {}
        for ch_name, ch_arr in channels_dict.items():
            encoded_channels[ch_name] = array_to_base64_png(ch_arr)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        b64_out = array_to_base64_png(display_arr)
        meta_out = extract_metadata(display_arr)

        return jsonify({
            "processed_image": b64_out,
            "target_space": target_space,
            "formula_note": formula_note,
            "channels": encoded_channels,
            "metadata": meta_out,
            "latency_ms": latency_ms
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/preprocess/resize", methods=["POST"])
def api_preprocess_resize():
    """Week 01 Topic 2: Aspect-ratio preserving or forced resizing."""
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    target_w = int(data.get("target_width", 256))
    target_h = int(data.get("target_height", 256))
    preserve_aspect = bool(data.get("preserve_aspect_ratio", True))
    interp = str(data.get("interpolation", "bilinear")).lower()

    try:
        resized = resize_image(img, (target_w, target_h), preserve_aspect_ratio=preserve_aspect, interpolation=interp)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        b64_out = array_to_base64_png(resized)
        meta_out = extract_metadata(resized)

        return jsonify({
            "processed_image": b64_out,
            "metadata": meta_out,
            "latency_ms": latency_ms,
            "final_dimensions": f"{resized.shape[1]}x{resized.shape[0]} px"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/preprocess/normalize", methods=["POST"])
def api_preprocess_normalize():
    """Week 01 Topic 2: Dynamic range normalization (min-max or z-score)."""
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    method = str(data.get("method", "minmax")).lower()

    try:
        normalized = normalize_dynamic_range(img, method=method)
        if method == "zscore":
            # For visualization, scale z-score to 0-255
            z_scaled = cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            b64_out = array_to_base64_png(z_scaled)
        else:
            b64_out = array_to_base64_png(normalized)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        meta_out = extract_metadata(normalized if method == "minmax" else z_scaled)

        return jsonify({
            "processed_image": b64_out,
            "metadata": meta_out,
            "latency_ms": latency_ms
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400



@app.route("/api/process/spatial", methods=["POST"])
def process_spatial():
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    op = data.get("operation", "clahe")
    params = data.get("params", {})

    if op == "clahe":
        clip = float(params.get("clip_limit", 2.5))
        grid = int(params.get("grid_size", 8))
        res = apply_clahe(img, clip_limit=clip, tile_grid_size=(grid, grid))
    elif op == "he":
        res = equalize_histogram(img)
    elif op == "gamma":
        gamma = float(params.get("gamma", 1.0))
        res = apply_gamma_correction(img, gamma=gamma)
    elif op == "contrast_brightness":
        alpha = float(params.get("alpha", 1.2))
        beta = float(params.get("beta", 10.0))
        res = adjust_brightness_contrast(img, alpha=alpha, beta=beta)
    elif op == "filter":
        ftype = params.get("filter_type", "bilateral").lower()
        k = int(params.get("kernel_size", 5))
        sig = float(params.get("sigma", 1.5))
        d = int(params.get("d", 9))
        sc = float(params.get("sigma_color", 75.0))
        ss = float(params.get("sigma_space", 75.0))
        res = apply_spatial_filter(img, filter_type=ftype, kernel_size=k, sigma=sig, d=d, sigma_color=sc, sigma_space=ss)
    elif op == "unsharp":
        k = int(params.get("kernel_size", 5))
        boost = float(params.get("amount", 1.8))
        thresh = int(params.get("threshold", 3))
        res = apply_unsharp_mask(img, kernel_size=k, amount=boost, threshold=thresh)
    elif op == "laplacian":
        alpha = float(params.get("alpha", 0.4))
        k = int(params.get("kernel_size", 3))
        res = apply_laplacian_sharpening(img, alpha=alpha, kernel_size=k)
    elif op == "negative":
        res = apply_negative(img)
    elif op == "log":
        c_val = params.get("c")
        res = apply_log_transform(img, c=float(c_val) if c_val is not None else None)
    elif op == "contrast_stretch":
        p_low = float(params.get("low_percentile", 2.0))
        p_high = float(params.get("high_percentile", 98.0))
        res = apply_contrast_stretching(img, low_percentile=p_low, high_percentile=p_high)
    elif op == "colorspace":
        space = params.get("target_space", "GRAY").upper()
        res = convert_color_space(img, space)
        if res.ndim == 2:
            res = cv2.cvtColor(res, cv2.COLOR_GRAY2RGB)
    else:
        return jsonify({"error": f"Unknown operation {op}"}), 400

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    b64_out = array_to_base64_png(res)
    meta_out = extract_metadata(res)

    # Compute objective spatial sharpness (Tenengrad), Shannon entropy, and FR quality metrics
    gray_in = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    gray_out = cv2.cvtColor(res, cv2.COLOR_RGB2GRAY) if res.ndim == 3 else res

    def _tenengrad(g):
        gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
        return round(float(np.mean(gx**2 + gy**2)), 2)

    def _entropy(g):
        h = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel()
        p = h / max(1.0, h.sum())
        p = p[p > 0]
        return round(float(-np.sum(p * np.log2(p))), 3)

    meta_out["tenengrad_before"] = _tenengrad(gray_in)
    meta_out["tenengrad_after"] = _tenengrad(gray_out)
    meta_out["entropy_before"] = _entropy(gray_in)
    meta_out["entropy_after"] = _entropy(gray_out)
    if gray_in.shape == gray_out.shape:
        fr_metrics = compute_full_reference_metrics(gray_in, gray_out)
        meta_out["mse_to_input"] = round(float(fr_metrics["mse"]), 2)
        meta_out["psnr_to_input_db"] = (
            "Infinity" if fr_metrics["psnr_db"] == float("inf") else round(float(fr_metrics["psnr_db"]), 2)
        )
        meta_out["ssim_to_input"] = round(float(fr_metrics["ssim"]), 4)

    return jsonify({"processed_image": b64_out, "metadata": meta_out, "latency_ms": latency_ms})


@app.route("/api/process/clean", methods=["POST"])
def process_clean():
    """Executes configurable Image Data Cleaning pipeline on uploaded or dataset image."""
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    params = data.get("params", {})

    try:
        cleaned, report = clean_image_pipeline(
            img,
            standardize_grayscale=bool(params.get("standardize_grayscale", False)),
            trim_dark_borders=bool(params.get("trim_dark_borders", True)),
            border_threshold=int(params.get("border_threshold", 8)),
            clip_outliers=bool(params.get("clip_outliers", True)),
            low_pct=float(params.get("low_pct", 1.0)),
            high_pct=float(params.get("high_pct", 99.0)),
            denoise_method=str(params.get("denoise_method", "bilateral")),
            remove_speckles=bool(params.get("remove_speckles", True)),
            normalize_range=bool(params.get("normalize_range", True)),
        )
        display_arr = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB) if cleaned.ndim == 2 else cleaned
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        b64_out = array_to_base64_png(display_arr)
        meta_out = extract_metadata(display_arr)

        gray_in = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        gray_out = cv2.cvtColor(display_arr, cv2.COLOR_RGB2GRAY)
        nr_in = compute_no_reference_metrics(gray_in)
        nr_out = compute_no_reference_metrics(gray_out)
        meta_out["tenengrad_before"] = round(float(nr_in["tenengrad"]), 2)
        meta_out["tenengrad_after"] = round(float(nr_out["tenengrad"]), 2)
        meta_out["entropy_before"] = round(float(nr_in["entropy"]), 3)
        meta_out["entropy_after"] = round(float(nr_out["entropy"]), 3)
        if gray_in.shape == gray_out.shape:
            fr_metrics = compute_full_reference_metrics(gray_in, gray_out)
            meta_out["psnr_to_input_db"] = (
                "Infinity" if fr_metrics["psnr_db"] == float("inf") else round(float(fr_metrics["psnr_db"]), 2)
            )
            meta_out["ssim_to_input"] = round(float(fr_metrics["ssim"]), 4)

        return jsonify({
            "cleaned_image": b64_out,
            "cleaning_report": report,
            "metadata": meta_out,
            "latency_ms": latency_ms,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/process/frequency", methods=["POST"])
def process_frequency():
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Proportionally cap huge >768px clinical radiographs for snappy real-time FFT spectral display
    if max(gray.shape) > 768:
        gray = resize_image(gray, (512, 512), preserve_aspect_ratio=True)

    sub_op = data.get("operation", "filter")
    params = data.get("params", {})

    f_shift, mag_spec, phase_spec = compute_2d_fft(gray)
    mag_norm = cv2.normalize(mag_spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if sub_op == "wavelet":
        w_dict = haar_wavelet_decompose_2d(gray)
        comp_norm = cv2.normalize(np.abs(w_dict["composite"]), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        subbands = {}
        for sb in ["LL", "LH", "HL", "HH"]:
            sb_arr = np.abs(w_dict[sb]) if sb != "LL" else w_dict[sb]
            sb_norm = cv2.normalize(sb_arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            subbands[sb] = array_to_base64_png(sb_norm)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonify({
            "wavelet_composite": array_to_base64_png(comp_norm),
            "subbands": subbands,
            "energy_approximation_pct": w_dict["energy_approximation_pct"],
            "energy_details_pct": w_dict["energy_details_pct"],
            "metadata": extract_metadata(comp_norm),
            "latency_ms": latency_ms,
        })
    elif sub_op == "ringing":
        cutoff = float(params.get("cutoff", 25.0))
        order = int(params.get("order", 2))
        res_ring = analyze_ringing_artifacts(gray, cutoff=cutoff, order=order)
        out_ring = {}
        for ftype, info in res_ring.items():
            rec = info["reconstructed"]
            out_ring[ftype] = {
                "image": array_to_base64_png(rec),
                "mse": info["mse_to_original"],
                "psnr": round(float(compute_psnr(gray, rec)), 2),
                "ssim": round(float(compute_ssim(gray, rec)), 4),
                "assessment": info["ringing_assessment"],
            }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonify({
            "ringing_results": out_ring,
            "metadata": extract_metadata(res_ring["gaussian"]["reconstructed"]),
            "latency_ms": latency_ms,
        })
    else:
        ftype = params.get("filter_type", "gaussian").lower()
        ptype = params.get("pass_type", "low").lower()
        cutoff = float(params.get("cutoff", 30.0))
        order = int(params.get("order", 2))

        h_mask = create_frequency_filter(gray.shape, filter_type=ftype, pass_type=ptype, cutoff=cutoff, order=order)
        g_shift, g_mag = apply_frequency_filter(f_shift, h_mask)
        recon = reconstruct_idft(g_shift)

        h_disp = (h_mask * 255.0).astype(np.uint8)
        g_mag_disp = cv2.normalize(g_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        meta_out = extract_metadata(recon)
        meta_out["psnr_to_input_db"] = round(float(compute_psnr(gray, recon)), 2)
        meta_out["ssim_to_input"] = round(float(compute_ssim(gray, recon)), 4)

        return jsonify({
            "orig_spatial": array_to_base64_png(gray),
            "input_spectrum": array_to_base64_png(mag_norm),
            "filter_mask": array_to_base64_png(h_disp),
            "output_spectrum": array_to_base64_png(g_mag_disp),
            "reconstructed_image": array_to_base64_png(recon),
            "metadata": meta_out,
            "latency_ms": latency_ms,
        })


@app.route("/api/process/segmentation", methods=["POST"])
def process_segmentation():
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    if max(img.shape[:2]) > 1024:
        img = resize_image(img, (768, 768), preserve_aspect_ratio=True)

    params = data.get("params", {})
    method = data.get("method", "otsu").lower()
    extra_info = {}

    if method in {"otsu", "manual", "adaptive", "adaptive_gaussian", "adaptive_mean"}:
        m_name = "adaptive_gaussian" if method == "adaptive" else method
        thresh = int(params.get("threshold", 128))
        blk = int(params.get("block_size", 15))
        c_v = float(params.get("c_val", 3.0))
        res_img, extra_info = apply_thresholding(img, method=m_name, threshold=thresh, block_size=blk, c_val=c_v)
        thresh_val = f"{m_name.upper()} (T={extra_info['threshold_value']}, fg={extra_info['foreground_pct']}%)"
    elif method in {"canny", "sobel", "scharr", "log"}:
        t1 = int(params.get("t_low", 50))
        t2 = int(params.get("t_high", 150))
        res_img, extra_info = detect_edges(img, method=method, t_low=t1, t_high=t2, ksize=3)
        thresh_val = f"{method.upper()} (edges={extra_info['edge_density_pct']}%)"
    elif method == "morphology":
        op_name = params.get("morph_op", "opening").lower()
        se_shape = params.get("shape", "ellipse").lower()
        k_sz = int(params.get("kernel_size", 5))
        iters = int(params.get("iterations", 1))
        res_img, extra_info = apply_morphology(img, op=op_name, shape=se_shape, kernel_size=k_sz, iterations=iters)
        thresh_val = f"Morphology: {op_name} ({se_shape} {k_sz}x{k_sz})"
    elif method == "watershed":
        dist_r = float(params.get("dist_ratio", 0.35))
        k_sz = int(params.get("kernel_size", 3))
        res_img, _, extra_info = apply_watershed_segmentation(img, min_dist_ratio=dist_r, opening_ksize=k_sz)
        thresh_val = f"Watershed ({extra_info['detected_regions']} regions)"
    else:
        return jsonify({"error": f"Unknown method {method}"}), 400

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    b64_out = array_to_base64_png(res_img)
    meta_out = extract_metadata(res_img)
    meta_out.update({k: v for k, v in extra_info.items() if k not in meta_out})

    return jsonify({
        "segmented_image": b64_out,
        "threshold_info": str(thresh_val),
        "metadata": meta_out,
        "latency_ms": latency_ms,
    })


# ==============================================================================
# WEEK 05-07 ENDPOINTS: FEATURES, INTELLIGENT ANALYTICS & EVALUATION
# ==============================================================================
@app.route("/api/process/features", methods=["POST"])
def process_features():
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    if max(img.shape[:2]) > 1024:
        img = resize_image(img, (768, 768), preserve_aspect_ratio=True)

    feats = compile_feature_vector(img)
    nr = compute_no_reference_metrics(img)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return jsonify({
        "features": feats,
        "no_reference_metrics": nr,
        "latency_ms": latency_ms,
    })


@app.route("/api/process/analytics", methods=["POST"])
def process_analytics():
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])

    q_index = compute_quality_index(img)
    q_bundle = load_or_train_quality_bundle()
    q_pred = predict_with_model_bundle(q_bundle, img)

    f_bundle = load_or_train_fracture_bundle()
    f_pred = predict_with_model_bundle(f_bundle, img)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonify({
        "quality_score": q_index,
        "quality_prediction": q_pred,
        "quality_model_metrics": q_bundle["rf_metrics"],
        "fracture_prediction": f_pred,
        "fracture_model_metrics": f_bundle["metrics"],
        "latency_ms": latency_ms,
    })


@app.route("/api/process/evaluate", methods=["POST"])
def process_evaluate():
    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Image payload missing"}), 400

    t0 = time.perf_counter()
    img = base64_to_array(data["image"])
    if max(img.shape[:2]) > 768:
        img = resize_image(img, (512, 512), preserve_aspect_ratio=True)

    nr = compute_no_reference_metrics(img)
    stages = benchmark_pipeline_efficiency(img)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return jsonify({
        "no_reference_metrics": nr,
        "pipeline_stages": stages,
        "latency_ms": latency_ms,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 60)
    print("Starting DIP Web Server (Flask + HTML/CSS/JS Frontend)")
    print(f"Open your browser at: http://localhost:{port}")
    print("=" * 60)
    app.run(host="0.0.0.0", port=port, debug=False)

