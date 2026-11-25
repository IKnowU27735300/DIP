"""
Frequency Domain Analysis, 2D-DFT/FFT, and Wavelet Decomposition Module.
Course: DSC4019 - Digital Image Processing | M.Tech Data Science
Student: Anish Inamadar

Implements 2D Discrete Fourier Transforms (DFT/FFT), DC-component centering,
magnitude/phase spectrum extraction, transfer functions (Ideal, Butterworth, Gaussian),
Inverse DFT spatial reconstruction, ringing/Gibbs analysis, and 2D Haar Discrete
Wavelet Transform (DWT) decomposition.
"""

from typing import Tuple, Dict, Any, Optional, Union
import numpy as np
import cv2


def compute_2d_fft(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the 2D Discrete Fourier Transform (2D-FFT) and zero-frequency shifted spectrum.

    Args:
        image: Input 2D grayscale or 3D color image array (uint8 or float).

    Returns:
        Tuple containing:
        - f_shift: Centered complex 2D-FFT array (complex128)
        - magnitude_spectrum: Log-compressed magnitude spectrum [log(1 + |F(u,v)|)]
        - phase_spectrum: Phase angle spectrum [-pi, pi] in radians
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    # Compute 2D-FFT using NumPy's fast Fourier transform
    f = np.fft.fft2(gray.astype(np.float64))
    f_shift = np.fft.fftshift(f)

    # Compute magnitude: |F(u, v)| = sqrt(Re^2 + Im^2)
    # Logarithmic dynamic range compression: S(u, v) = log(1 + |F(u, v)|)
    magnitude = np.abs(f_shift)
    magnitude_spectrum = np.log1p(magnitude)

    # Compute phase angle: phi(u, v) = arctan2(Im, Re)
    phase_spectrum = np.angle(f_shift)

    return f_shift, magnitude_spectrum, phase_spectrum


def create_distance_matrix(height: int, width: int) -> np.ndarray:
    """
    Generates a 2D matrix where each element D(u, v) represents Euclidean distance
    from the frequency center (P/2, Q/2).

    Args:
        height: Number of rows (M).
        width: Number of columns (N).

    Returns:
        2D float64 array of shape (height, width) with Euclidean distances.
    """
    u = np.arange(height)
    v = np.arange(width)
    center_u = height / 2.0
    center_v = width / 2.0

    v_grid, u_grid = np.meshgrid(v, u)
    d = np.sqrt((u_grid - center_u) ** 2 + (v_grid - center_v) ** 2)
    return d


def create_frequency_filter(
    shape: Tuple[int, int],
    filter_type: str = "gaussian",
    pass_type: str = "low",
    cutoff: float = 30.0,
    order: int = 2
) -> np.ndarray:
    """
    Constructs centered frequency domain transfer functions H(u, v):
    - Ideal: Sharp cutoff box (causes Gibbs ringing artifacts in spatial domain)
    - Butterworth: Smooth transition controlled by order n (tunable ringing tradeoff)
    - Gaussian: Completely smooth transition with zero ringing/sidelobes

    Args:
        shape: Dimensions (height, width) of the frequency domain.
        filter_type: 'ideal', 'butterworth', or 'gaussian'.
        pass_type: 'low' (smoothing) or 'high' (sharpening/edge isolation).
        cutoff: Cutoff frequency radius D_0 (> 0).
        order: Filter order n for Butterworth filter (typically 1 to 4).

    Returns:
        2D float64 filter transfer function H(u, v) in range [0.0, 1.0].
    """
    h, w = shape
    if cutoff <= 0:
        raise ValueError("Cutoff frequency D_0 must be strictly positive.")

    d = create_distance_matrix(h, w)
    d0 = float(cutoff)
    ftype = filter_type.lower().strip()
    ptype = pass_type.lower().strip()

    if ftype == "ideal":
        # H(u, v) = 1 if D(u, v) <= D0 else 0
        h_low = (d <= d0).astype(np.float64)

    elif ftype == "butterworth":
        # H(u, v) = 1 / (1 + (D(u, v) / D0)^(2n))
        with np.errstate(divide="ignore", over="ignore"):
            h_low = 1.0 / (1.0 + (d / d0) ** (2 * order))

    elif ftype == "gaussian":
        # H(u, v) = exp(-D^2(u, v) / (2 * D0^2))
        h_low = np.exp(-(d ** 2) / (2.0 * (d0 ** 2)))

    else:
        raise ValueError(f"Unknown filter type '{filter_type}'. Supported: ideal, butterworth, gaussian.")

    if ptype == "low":
        return h_low
    elif ptype == "high":
        # High-pass filter is complementary: H_hp(u, v) = 1 - H_lp(u, v)
        return 1.0 - h_low
    else:
        raise ValueError(f"Unknown pass type '{pass_type}'. Supported: low, high.")


def apply_frequency_filter(
    f_shift: np.ndarray,
    h_filter: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies the frequency filter transfer function H(u, v) to centered complex spectrum:
    G(u, v) = F(u, v) * H(u, v).

    Args:
        f_shift: Centered complex 2D-FFT array.
        h_filter: 2D real filter transfer function H(u, v).

    Returns:
        Tuple of:
        - g_shift: Filtered centered complex spectrum G(u, v)
        - filtered_magnitude: Log-compressed magnitude of filtered spectrum
    """
    if f_shift.shape != h_filter.shape:
        raise ValueError(f"Spectrum shape {f_shift.shape} does not match filter shape {h_filter.shape}")

    g_shift = f_shift * h_filter
    filtered_magnitude = np.log1p(np.abs(g_shift))
    return g_shift, filtered_magnitude


def reconstruct_idft(g_shift: np.ndarray) -> np.ndarray:
    """
    Reconstructs the spatial domain image using Inverse 2D-DFT (IDFT):
    1. Un-shifts center DC frequency via ifftshift.
    2. Computes inverse 2D-FFT.
    3. Takes real component and clips/scales to uint8 range [0, 255].

    Args:
        g_shift: Filtered centered complex spectrum.

    Returns:
        Reconstructed uint8 grayscale spatial image array.
    """
    # Inverse shift to place DC component back to corner (0, 0)
    g = np.fft.ifftshift(g_shift)
    # Compute inverse 2D-FFT
    img_back = np.fft.ifft2(g)
    # Take real part (imaginary part represents negligible numerical roundoff)
    img_real = np.real(img_back)

    # Normalize/clip to standard [0, 255] uint8 display range
    img_clipped = np.clip(img_real, 0, 255).astype(np.uint8)
    return img_clipped


def analyze_ringing_artifacts(
    image: np.ndarray,
    cutoff: float = 30.0,
    order: int = 2
) -> Dict[str, Any]:
    """
    Conducts comparative analysis of Gibbs phenomenon (ringing artifacts) across
    Ideal, Butterworth, and Gaussian Low-Pass Filters with identical cutoff radius.

    Args:
        image: Input grayscale or RGB image.
        cutoff: Cutoff frequency radius D_0.
        order: Butterworth filter order.

    Returns:
        Dictionary containing reconstructed images, filter masks, and spectral profiles.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    f_shift, mag, _ = compute_2d_fft(gray)
    shape = gray.shape

    results = {}
    for ftype in ["ideal", "butterworth", "gaussian"]:
        h_mask = create_frequency_filter(shape, filter_type=ftype, pass_type="low", cutoff=cutoff, order=order)
        g_shift, g_mag = apply_frequency_filter(f_shift, h_mask)
        recon = reconstruct_idft(g_shift)

        # Quantitative spatial error compared to original
        mse = float(np.mean((gray.astype(np.float64) - recon.astype(np.float64)) ** 2))

        results[ftype] = {
            "reconstructed": recon,
            "filter_mask": h_mask,
            "filtered_spectrum": g_mag,
            "mse_to_original": round(mse, 2),
            "ringing_assessment": (
                "Severe Gibbs ringing ripple artifacts due to sinc-kernel sidelobes"
                if ftype == "ideal"
                else (
                    "Controlled minimal ringing with sharp attenuation"
                    if ftype == "butterworth"
                    else "Zero ringing artifacts due to smooth Gaussian Fourier conjugate"
                )
            ),
        }

    return results


def haar_wavelet_decompose_2d(image: np.ndarray, levels: int = 1) -> Dict[str, np.ndarray]:
    """
    Performs pure NumPy 2D Discrete Haar Wavelet Transform (DWT) decomposition:
    Decomposes an image into 4 multi-resolution subbands:
    - LL: Approximation coefficients (low-pass horizontal & vertical)
    - LH: Horizontal detail coefficients (low-pass horizontal, high-pass vertical)
    - HL: Vertical detail coefficients (high-pass horizontal, low-pass vertical)
    - HH: Diagonal detail coefficients (high-pass horizontal, high-pass vertical)

    Args:
        image: Input 2D grayscale or 3D RGB image array.
        levels: Decomposition level (default: 1).

    Returns:
        Dictionary containing 'LL', 'LH', 'HL', 'HH' subbands and 'composite' 2x2 grid.
    """
    if image.ndim == 3:
        img = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
    else:
        img = image.astype(np.float64)

    h, w = img.shape
    # Crop to even dimensions if odd
    h_even = h if h % 2 == 0 else h - 1
    w_even = w if w % 2 == 0 else w - 1
    img = img[:h_even, :w_even]

    # Step 1: Row-wise 1D Haar Transform
    # L_row = (x[2k] + x[2k+1]) / sqrt(2)
    # H_row = (x[2k] - x[2k+1]) / sqrt(2)
    s2 = np.sqrt(2.0)
    l_row = (img[:, 0::2] + img[:, 1::2]) / s2
    h_row = (img[:, 0::2] - img[:, 1::2]) / s2

    # Step 2: Column-wise 1D Haar Transform on row results
    ll = (l_row[0::2, :] + l_row[1::2, :]) / s2
    lh = (l_row[0::2, :] - l_row[1::2, :]) / s2
    hl = (h_row[0::2, :] + h_row[1::2, :]) / s2
    hh = (h_row[0::2, :] - h_row[1::2, :]) / s2

    # Assemble composite 2x2 multi-resolution grid
    top_row = np.hstack([ll, hl])
    bottom_row = np.hstack([lh, hh])
    composite = np.vstack([top_row, bottom_row])

    # Calculate energy distribution
    total_energy = float(np.sum(img ** 2))
    energy_ll = float(np.sum(ll ** 2)) / total_energy * 100 if total_energy > 0 else 0.0
    energy_details = 100.0 - energy_ll

    return {
        "LL": ll,
        "LH": lh,
        "HL": hl,
        "HH": hh,
        "composite": composite,
        "energy_approximation_pct": round(energy_ll, 2),
        "energy_details_pct": round(energy_details, 2),
    }
