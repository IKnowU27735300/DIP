"""
Visualization and Diagnostic Rendering Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Provides standard side-by-side comparison, color/grayscale histogram plots,
and formatted diagnostic views for the Streamlit dashboard and reports.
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

    Args:
        img_orig: Original input image array (RGB or Grayscale).
        img_proc: Processed output image array (RGB or Grayscale).
        title_orig: Subplot title for original.
        title_proc: Subplot title for processed.
        figsize: Matplotlib figure dimensions.

    Returns:
        matplotlib.figure.Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Original
    if img_orig.ndim == 2:
        axes[0].imshow(img_orig, cmap="gray")
    else:
        axes[0].imshow(img_orig)
    axes[0].set_title(title_orig, fontsize=12, fontweight="bold")
    axes[0].axis("off")

    # Processed
    if img_proc.ndim == 2:
        axes[1].imshow(img_proc, cmap="gray")
    else:
        axes[1].imshow(img_proc)
    axes[1].set_title(title_proc, fontsize=12, fontweight="bold")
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

    Args:
        image: NumPy image array (uint8).
        title: Figure title.
        bins: Number of histogram bins (default 256 for 8-bit).
        figsize: Figure dimensions.

    Returns:
        matplotlib.figure.Figure object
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
