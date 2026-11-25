"""
Visualization and Diagnostic Rendering Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Provides standard side-by-side comparison, color/grayscale histogram plots,
2D-FFT frequency spectrum plots, filter transfer profiles, and wavelet subband layouts.
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import matplotlib.pyplot as plt
import cv2


def create_side_by_side_comparison(
    img_orig: np.ndarray,
    img_proc: np.ndarray,
    title_orig: str = "Original Image",
    title_proc: str = "Processed Image",
    figsize: Tuple[int, int] = (10, 5)
) -> plt.Figure:
    """
    Renders an academic side-by-side comparison figure of original vs processed image.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    if img_orig.ndim == 2:
        axes[0].imshow(img_orig, cmap="gray")
    else:
        axes[0].imshow(img_orig)
    axes[0].set_title(title_orig, fontsize=11, fontweight="bold")
    axes[0].axis("off")

    if img_proc.ndim == 2:
        axes[1].imshow(img_proc, cmap="gray")
    else:
        axes[1].imshow(img_proc)
    axes[1].set_title(title_proc, fontsize=11, fontweight="bold")
    axes[1].axis("off")

    fig.tight_layout()
    return fig


def plot_intensity_histogram(
    image: np.ndarray,
    title: str = "Pixel Intensity Distribution",
    bins: int = 256,
    figsize: Tuple[int, int] = (8, 4)
) -> plt.Figure:
    """
    Plots the intensity histogram for grayscale or individual RGB channels.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        gray = image.squeeze()
        ax.hist(gray.ravel(), bins=bins, range=[0, 256], color="#2b5c8f", alpha=0.85, edgecolor="none")
        ax.set_ylabel("Pixel Frequency")
    elif image.ndim == 3 and image.shape[2] >= 3:
        colors = ("#d9534f", "#5cb85c", "#0275d8")  # Red, Green, Blue
        channel_names = ("Red Channel", "Green Channel", "Blue Channel")
        for i, (col, cname) in enumerate(zip(colors, channel_names)):
            hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
            ax.plot(hist, color=col, label=cname, linewidth=1.5)
        ax.legend(loc="upper right", frameon=True)
        ax.set_ylabel("Pixel Frequency")
    else:
        ax.text(0.5, 0.5, f"Unsupported shape: {image.shape}", ha="center", va="center")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity Value [0 – 255]")
    ax.set_xlim([0, 256])
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig


def plot_histogram_comparison(
    img_orig: np.ndarray,
    img_proc: np.ndarray,
    title_orig: str = "Original Histogram",
    title_proc: str = "Processed Histogram",
    figsize: Tuple[int, int] = (10, 4)
) -> plt.Figure:
    """
    Renders side-by-side histogram plots comparing original vs processed dynamic range.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=False)

    for ax, img, title in zip(axes, [img_orig, img_proc], [title_orig, title_proc]):
        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
            ax.hist(img.ravel(), bins=256, range=[0, 256], color="#2b5c8f", alpha=0.85)
        elif img.ndim == 3 and img.shape[2] >= 3:
            colors = ("#d9534f", "#5cb85c", "#0275d8")
            for i, col in enumerate(colors):
                h = cv2.calcHist([img], [i], None, [256], [0, 256])
                ax.plot(h, color=col, linewidth=1.2)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Intensity [0 - 255]")
        ax.set_ylabel("Count")
        ax.set_xlim([0, 256])
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig


def plot_frequency_spectrum(
    magnitude_spectrum: np.ndarray,
    phase_spectrum: Optional[np.ndarray] = None,
    title: str = "2D-DFT Centered Magnitude Spectrum [log(1 + |F|)]",
    figsize: Tuple[int, int] = (6, 5)
) -> plt.Figure:
    """
    Renders 2D Discrete Fourier Transform centered log-magnitude spectrum.
    """
    if phase_spectrum is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        im0 = axes[0].imshow(magnitude_spectrum, cmap="magma")
        axes[0].set_title(title, fontsize=10, fontweight="bold")
        axes[0].axis("off")
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(phase_spectrum, cmap="twilight")
        axes[1].set_title("Phase Spectrum [-π to +π rad]", fontsize=10, fontweight="bold")
        axes[1].axis("off")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    else:
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(magnitude_spectrum, cmap="magma")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig


def plot_frequency_filtering_pipeline(
    img_orig: np.ndarray,
    spectrum_orig: np.ndarray,
    h_filter: np.ndarray,
    spectrum_filtered: np.ndarray,
    img_recon: np.ndarray,
    filter_label: str = "Filter"
) -> plt.Figure:
    """
    Visualizes the complete 5-stage frequency domain filtering pipeline:
    1. Spatial Original
    2. Input 2D-FFT Centered Spectrum
    3. Filter Transfer Function H(u, v)
    4. Filtered Spectrum G(u, v)
    5. Reconstructed Spatial Image (IDFT)
    """
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    # 1. Original
    if img_orig.ndim == 2:
        axes[0].imshow(img_orig, cmap="gray")
    else:
        axes[0].imshow(img_orig)
    axes[0].set_title("1. Input Spatial f(x,y)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # 2. Input Spectrum
    axes[1].imshow(spectrum_orig, cmap="magma")
    axes[1].set_title("2. Spectrum F(u,v)", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    # 3. Transfer Function H(u, v)
    im2 = axes[2].imshow(h_filter, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"3. {filter_label} H(u,v)", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    # 4. Filtered Spectrum
    axes[3].imshow(spectrum_filtered, cmap="magma")
    axes[3].set_title("4. Output G(u,v)", fontsize=10, fontweight="bold")
    axes[3].axis("off")

    # 5. Reconstructed Spatial
    axes[4].imshow(img_recon, cmap="gray")
    axes[4].set_title("5. IDFT Output g(x,y)", fontsize=10, fontweight="bold")
    axes[4].axis("off")

    fig.tight_layout()
    return fig


def plot_wavelet_subbands(
    wavelet_dict: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = (8, 8)
) -> plt.Figure:
    """
    Plots the 4 multi-resolution subbands (LL, HL, LH, HH) of 2D Haar Wavelet Decomposition.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # LL - Approximation
    axes[0, 0].imshow(wavelet_dict["LL"], cmap="gray")
    axes[0, 0].set_title(f"LL (Approximation) — {wavelet_dict.get('energy_approximation_pct', 0)}% Energy", fontsize=10, fontweight="bold")
    axes[0, 0].axis("off")

    # HL - Vertical details
    axes[0, 1].imshow(np.abs(wavelet_dict["HL"]), cmap="gray")
    axes[0, 1].set_title("HL (Vertical High-Pass)", fontsize=10, fontweight="bold")
    axes[0, 1].axis("off")

    # LH - Horizontal details
    axes[1, 0].imshow(np.abs(wavelet_dict["LH"]), cmap="gray")
    axes[1, 0].set_title("LH (Horizontal High-Pass)", fontsize=10, fontweight="bold")
    axes[1, 0].axis("off")

    # HH - Diagonal details
    axes[1, 1].imshow(np.abs(wavelet_dict["HH"]), cmap="gray")
    axes[1, 1].set_title("HH (Diagonal High-Pass)", fontsize=10, fontweight="bold")
    axes[1, 1].axis("off")

    fig.tight_layout()
    return fig
