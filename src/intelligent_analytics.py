"""
Intelligent Analytics, Quality Degradation Classifier & Fracture Baseline Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Provides strictly zero-leakage classical ML pipelines built on extracted DIP
features (intensity moments, GLCM Haralick texture, Tenengrad sharpness, Hu moments):
1. Radiograph Degradation Classifier (Clean vs. Gaussian Noise vs. Blur vs. Low-Contrast).
2. Scoped Fracture vs. Normal Screening Baseline (with uniform resolution/color
   standardization prior to feature extraction to prevent channel/size shortcuts).
"""

from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import numpy as np
import cv2
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from config import RANDOM_SEED, RAW_DATA_DIR, OUTPUT_DIR
from src.acquisition import load_image, scan_dataset_inventory
from src.preprocessing import convert_color_space, resize_image
from src.feature_extraction import compile_feature_vector


DEGRADATION_CLASSES = ["Clean", "Gaussian_Noise", "Optical_Blur", "Low_Contrast"]
MODELS_DIR = OUTPUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def standardize_for_analytics(image: np.ndarray, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Standardizes radiographs to a uniform 2D Grayscale (224x224) canvas with
    proportional letterbox padding so downstream ML features do not exploit raw
    resolution or RGB/Gray channel differences between dataset folders.
    """
    gray = convert_color_space(image, "GRAY")
    resized = resize_image(gray, size, preserve_aspect_ratio=True, interpolation="area")
    th, tw = size[1], size[0]
    rh, rw = resized.shape[:2]
    if (rh, rw) == (th, tw):
        return resized
    canvas = np.zeros((th, tw), dtype=np.uint8)
    top = (th - rh) // 2
    left = (tw - rw) // 2
    canvas[top : top + rh, left : left + rw] = resized
    return canvas


def _apply_synthetic_degradation(image: np.ndarray, class_name: str, rng: np.random.RandomState) -> np.ndarray:
    """Applies reproducible controlled degradations for benchmark training/testing."""
    if class_name == "Clean":
        return image.copy()
    elif class_name == "Gaussian_Noise":
        noise = rng.normal(0.0, 22.0, size=image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif class_name == "Optical_Blur":
        return cv2.GaussianBlur(image, (7, 7), sigmaX=2.2, sigmaY=2.2)
    elif class_name == "Low_Contrast":
        return np.clip(image.astype(np.float32) * 0.40 + 35.0, 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"Unknown degradation class: {class_name}")


def generate_degradation_benchmark(
    images: List[np.ndarray],
    seed: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Strictly prevents data leakage by splitting raw parent radiographs FIRST (70% train / 30% test)
    and ONLY THEN generating degraded variants inside each isolated split.

    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    if len(images) < 4:
        raise ValueError("At least 4 parent images are required for leak-free train/test splitting.")

    indices = np.arange(len(images))
    train_idx, test_idx = train_test_split(indices, test_size=0.30, random_state=seed, shuffle=True)

    rng_train = np.random.RandomState(seed)
    rng_test = np.random.RandomState(seed + 1000)

    def _build_split(idx_list, rng):
        rows = []
        labels = []
        f_names: Optional[List[str]] = None
        for idx in idx_list:
            base = standardize_for_analytics(images[idx])
            for cls_id, cls_name in enumerate(DEGRADATION_CLASSES):
                deg = _apply_synthetic_degradation(base, cls_name, rng)
                feats = compile_feature_vector(deg)
                if f_names is None:
                    f_names = list(feats.keys())
                rows.append([feats[k] for k in f_names])
                labels.append(cls_id)
        return np.array(rows, dtype=np.float64), np.array(labels, dtype=np.int64), f_names or []

    X_train, y_train, f_names = _build_split(train_idx, rng_train)
    X_test, y_test, _ = _build_split(test_idx, rng_test)
    return X_train, X_test, y_train, y_test, f_names


def evaluate_classifier(model: Any, X_test: np.ndarray, y_test: np.ndarray, target_names: List[str]) -> Dict[str, Any]:
    """Evaluates a trained Scikit-Learn classifier on unseen held-out test samples."""
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "report": report,
    }


def train_quality_classifier(
    images: List[np.ndarray],
    seed: int = RANDOM_SEED
) -> Dict[str, Any]:
    """
    Trains and compares Logistic Regression baseline vs. Random Forest classifier
    on extracted DIP features for Radiograph Quality / Degradation Diagnosis.
    """
    X_train, X_test, y_train, y_test, feature_names = generate_degradation_benchmark(images, seed=seed)

    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
    ])
    rf = RandomForestClassifier(
        n_estimators=120, max_depth=10, class_weight="balanced", random_state=seed
    )

    baseline.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    eval_base = evaluate_classifier(baseline, X_test, y_test, DEGRADATION_CLASSES)
    eval_rf = evaluate_classifier(rf, X_test, y_test, DEGRADATION_CLASSES)

    # Top feature importances from Random Forest
    importances = sorted(
        zip(feature_names, rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    top_features = [{"feature": k, "importance": round(float(v), 4)} for k, v in importances[:8]]

    return {
        "model": rf,
        "baseline_model": baseline,
        "feature_names": feature_names,
        "classes": DEGRADATION_CLASSES,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "baseline_metrics": eval_base,
        "rf_metrics": eval_rf,
        "top_features": top_features,
    }


def train_fracture_screening_baseline(
    max_per_class: int = 120,
    seed: int = RANDOM_SEED
) -> Dict[str, Any]:
    """
    Trains a scoped, balanced classical DIP feature classifier (Fracture vs. Normal)
    on standardized 224x224 grayscale radiographs from Tibia & Fibula dataset.
    """
    inv = scan_dataset_inventory(RAW_DATA_DIR)
    fracture_files = [f for f in inv.get("files", []) if f.get("class") == "fracture"]
    normal_files = [f for f in inv.get("files", []) if f.get("class") == "normal"]

    if not fracture_files or not normal_files:
        raise ValueError("Both 'fracture' and 'normal' classes are required in RAW_DATA_DIR.")

    rng = np.random.RandomState(seed)
    f_sample = rng.choice(len(fracture_files), size=min(max_per_class, len(fracture_files)), replace=False)
    n_sample = rng.choice(len(normal_files), size=min(max_per_class, len(normal_files)), replace=False)

    records = [fracture_files[i] for i in f_sample] + [normal_files[i] for i in n_sample]
    y_all = np.array([1] * len(f_sample) + [0] * len(n_sample), dtype=np.int64)

    X_rows = []
    f_names: Optional[List[str]] = None
    for rec in records:
        img, _ = load_image(RAW_DATA_DIR / rec["relative_path"], as_gray=True)
        std_img = standardize_for_analytics(img)
        feats = compile_feature_vector(std_img)
        if f_names is None:
            f_names = list(feats.keys())
        X_rows.append([feats[k] for k in f_names])

    X_all = np.array(X_rows, dtype=np.float64)
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.30, stratify=y_all, random_state=seed
    )

    clf = RandomForestClassifier(
        n_estimators=150, max_depth=10, class_weight="balanced", random_state=seed
    )
    clf.fit(X_train, y_train)
    metrics = evaluate_classifier(clf, X_test, y_test, ["Normal", "Fracture"])

    return {
        "model": clf,
        "feature_names": f_names or [],
        "classes": ["Normal", "Fracture"],
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "metrics": metrics,
    }


def compute_quality_index(image: np.ndarray) -> Dict[str, Any]:
    """
    Computes an objective heuristic Radiograph Quality Index [0..100] combined with
    feature diagnostics (contrast spread, sharpness, entropy) for any X-ray.
    """
    feats = compile_feature_vector(image)
    contrast_score = min(100.0, (feats["stat_std"] / 55.0) * 100.0)
    sharp_score = min(100.0, (np.log1p(feats["grad_tenengrad"]) / 9.5) * 100.0)
    entropy_score = min(100.0, (feats["stat_entropy"] / 7.5) * 100.0)
    composite = round(0.40 * contrast_score + 0.40 * sharp_score + 0.20 * entropy_score, 1)

    return {
        "quality_score_100": composite,
        "contrast_component": round(contrast_score, 1),
        "sharpness_component": round(sharp_score, 1),
        "entropy_component": round(entropy_score, 1),
        "features": feats,
    }


def predict_with_model_bundle(bundle: Dict[str, Any], image: np.ndarray) -> Dict[str, Any]:
    """Runs inference on a single unseen radiograph using a trained analytics bundle."""
    std_img = standardize_for_analytics(image)
    feats = compile_feature_vector(std_img)
    f_names = bundle["feature_names"]
    vec = np.array([[feats[k] for k in f_names]], dtype=np.float64)

    model = bundle["model"]
    pred_idx = int(model.predict(vec)[0])
    classes = bundle["classes"]
    probs = model.predict_proba(vec)[0] if hasattr(model, "predict_proba") else None

    prob_dict = {}
    if probs is not None:
        for cname, p in zip(classes, probs):
            prob_dict[cname] = round(float(p) * 100.0, 2)

    return {
        "predicted_label": classes[pred_idx],
        "probabilities_pct": prob_dict,
    }


def save_analytics_bundle(bundle: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_or_train_quality_bundle() -> Dict[str, Any]:
    """Loads cached Quality Degradation Classifier or trains cleanly from X-ray samples."""
    bundle_path = MODELS_DIR / "quality_classifier.pkl"
    if bundle_path.exists():
        return joblib.load(bundle_path)

    inv = scan_dataset_inventory(RAW_DATA_DIR)
    files = inv.get("files", [])
    rng = np.random.RandomState(RANDOM_SEED)
    fracture_f = [f for f in files if f.get("class") == "fracture"]
    normal_f = [f for f in files if f.get("class") == "normal"]

    selected = []
    if fracture_f and normal_f:
        f_idx = rng.choice(len(fracture_f), size=min(25, len(fracture_f)), replace=False)
        n_idx = rng.choice(len(normal_f), size=min(25, len(normal_f)), replace=False)
        selected = [fracture_f[i] for i in f_idx] + [normal_f[i] for i in n_idx]
    else:
        selected = files[:40]

    images = [load_image(RAW_DATA_DIR / item["relative_path"], as_gray=True)[0] for item in selected]
    bundle = train_quality_classifier(images, seed=RANDOM_SEED)
    save_analytics_bundle(bundle, bundle_path)
    return bundle


def load_or_train_fracture_bundle() -> Dict[str, Any]:
    """Loads cached Fracture vs. Normal Screening Baseline or trains from dataset."""
    bundle_path = MODELS_DIR / "fracture_baseline.pkl"
    if bundle_path.exists():
        return joblib.load(bundle_path)
    bundle = train_fracture_screening_baseline(max_per_class=120, seed=RANDOM_SEED)
    save_analytics_bundle(bundle, bundle_path)
    return bundle
