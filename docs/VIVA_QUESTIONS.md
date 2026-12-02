# Comprehensive Viva Preparation Guide & Core Theory

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Student:** Anish Inamadar  
**Topic:** AI-Based Intelligent Image Processing and Analysis System  

---

## 1. Image Acquisition, Representation & Metadata

### Q1: What is the internal memory representation of an image in NumPy and OpenCV?
- **Answer:** In OpenCV/NumPy, an image is represented as a contiguous N-dimensional array (`np.ndarray`). A grayscale image is a 2D array of shape $(H, W)$ where $H$ is the number of rows (height) and $W$ is the number of columns (width). An RGB image is a 3D array of shape $(H, W, C)$ with $C=3$ channels.
- **Critical Detail:** OpenCV natively reads and decodes color images in **BGR** channel order (Blue, Green, Red), whereas Matplotlib and Streamlit expect **RGB** order. Our ingestion module (`src/acquisition.py`) systematically converts loaded BGR arrays to canonical RGB via `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` to prevent color inversion artifacts.

### Q2: What is bit depth, and why does standard 8-bit quantization matter?
- **Answer:** Bit depth indicates the number of bits utilized to represent the intensity of each pixel channel. An 8-bit unsigned integer (`uint8`) allows $2^8 = 256$ discrete intensity levels spanning $[0, 255]$. In high-dynamic-range medical imaging (e.g., 12-bit/16-bit DICOM or TIFF radiographs spanning $[0, 65535]$), standard displays cannot render >8 bits directly. Our module standardizes 16-bit data to 8-bit dynamic range using min-max scaling:
$$I_{8\text{-bit}} = \text{round}\left( \frac{I - I_{\min}}{I_{\max} - I_{\min}} \times 255 \right)$$

---

## 2. Spatial Domain Enhancement & Filtering

### Q3: Why does standard Global Histogram Equalization fail on orthopedic X-ray images, and how does CLAHE resolve this?
- **Answer:** Standard Global Histogram Equalization computes the Cumulative Distribution Function (CDF) across the entire image and stretches the histogram globally:
$$s_k = T(r_k) = (L - 1) \sum_{j=0}^{k} p_r(r_j)$$
In orthopedic X-rays, huge dark air backgrounds create massive peaks near intensity $0$. Equalizing globally forces the dark air background to brighten dramatically, amplifying quantum noise and washing out subtle hairline bone fracture details.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)** solves this by:
  1. Dividing the image into contextual non-overlapping local tiles (e.g., $8 \times 8$).
  2. Calculating local histograms for each tile.
  3. Clipping local histograms at a defined clip limit (e.g., $2.0 - 4.0$) and redistributing the clipped pixels uniformly across all bins before CDF mapping.
  4. Stitching adjacent tiles using bilinear interpolation to eliminate artificial boundary block artifacts.

### Q4: How does a Bilateral Filter differ from a standard Gaussian Blur?
- **Answer:** A Gaussian blur uses purely spatial geometric distance:
$$w_d(i, j, k, l) = \exp\left( -\frac{(i - k)^2 + (j - l)^2}{2\sigma_d^2} \right)$$
It blurs indiscriminately across edges because weights depend only on pixel proximity.
- A **Bilateral Filter** introduces a photometric range component based on intensity similarity:
$$w_r(i, j, k, l) = \exp\left( -\frac{\|I(i, j) - I(k, l)\|^2}{2\sigma_r^2} \right)$$
The combined filter kernel is:
$$I_{\text{filtered}}(i, j) = \frac{1}{W_p} \sum_{(k, l) \in \Omega} I(k, l) \cdot w_d(i, j, k, l) \cdot w_r(i, j, k, l)$$
When the filter encounters a sharp boundary (large intensity difference $\|I(i, j) - I(k, l)\|$), the range weight $w_r$ drops to near zero, preserving crisp edges while smoothing interior noise.

---

## 3. Frequency Domain Analysis

### Q5: What is the 2D Discrete Fourier Transform (2D-DFT), and why is zero-frequency shifting performed?
- **Answer:** The 2D-DFT converts a spatial-domain image $f(x, y)$ of size $M \times N$ into frequency components $F(u, v)$:
$$F(u, v) = \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} f(x, y) e^{-j 2\pi \left( \frac{ux}{M} + \frac{vy}{N} \right)}$$
The zero-frequency component $F(0, 0)$ represents the DC component (average image brightness) and natively resides at the top-left corner $(0, 0)$. We apply `np.fft.fftshift()` to translate $(0, 0)$ to the center $(M/2, N/2)$ of the spectrum.
- **Logarithmic Compression:** Because the DC component is orders of magnitude larger than high-frequency coefficients, we visualize the magnitude spectrum using logarithmic compression:
$$D(u, v) = \log(1 + |F(u, v)|)$$

### Q6: What causes ringing artifacts (Gibbs phenomenon) in frequency domain filtering?
- **Answer:** Ringing artifacts occur when a filter has sharp discontinuities in the frequency domain, such as an **Ideal Low-Pass Filter (ILPF)** with transfer function:
$$H(u, v) = \begin{cases} 1 & \text{if } D(u, v) \le D_0 \\ 0 & \text{if } D(u, v) > D_0 \end{cases}$$
The inverse Fourier transform of a 2D rectangular box function is a 2D sinc function ($\frac{\sin(x)}{x}$), which exhibits concentric spatial ripples (sidelobes). Convolving the image with these sidelobes manifests as visible concentric ringing around edges. Using smooth filters like **Butterworth** (order $n=2$) or **Gaussian Low-Pass Filters (GLPF)** completely eliminates ringing because the Fourier transform of a Gaussian is another Gaussian without sidelobes.

---

## 4. Texture Analysis & Feature Extraction

### Q7: What is the Gray-Level Co-occurrence Matrix (GLCM), and what do its features measure?
- **Answer:** The GLCM $P(i, j | d, \theta)$ tabulates how frequently a pixel with grayscale intensity $i$ occurs at a spatial distance $d$ and direction angle $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ from a pixel with intensity $j$.
- **Haralick Texture Metrics:**
  - **Contrast:** Measures local intensity variations:
    $$\sum_{i,j} |i - j|^2 P(i, j)$$
  - **Homogeneity:** Measures closeness of element distribution to diagonal:
    $$\sum_{i,j} \frac{P(i, j)}{1 + |i - j|}$$
  - **Energy (ASM):** Measures textural uniformity / order:
    $$\sum_{i,j} P(i, j)^2$$
  - **Correlation:** Measures linear dependency of gray levels:
    $$\sum_{i,j} \frac{(i - \mu_i)(j - \mu_j) P(i, j)}{\sigma_i \sigma_j}$$

---

## 5. Evaluation & Quality Assessment

### Q8: What are the mathematical differences and limitations of PSNR vs. SSIM?
- **Answer:**
  - **PSNR (Peak Signal-to-Noise Ratio):** Grounded in Mean Squared Error (MSE):
    $$\text{PSNR} = 10 \log_{10}\left( \frac{L^2}{\text{MSE}} \right), \quad \text{MSE} = \frac{1}{MN}\sum_{x,y} [f(x,y) - \hat{f}(x,y)]^2$$
    *Limitation:* MSE treats every pixel error identically regardless of human perception or structural alignment. A small spatial shift can produce a terrible PSNR despite perfect visual quality.
  - **SSIM (Structural Similarity Index Measure):** Separates luminance $l(x,y)$, contrast $c(x,y)$, and structural correlation $s(x,y)$:
    $$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
    SSIM aligns much better with perceived visual quality in orthopedic radiographs.
  - *Academic Honesty Rule:* Both PSNR and SSIM require an exact clean reference image. For raw clinical X-rays lacking ground-truth clean pairs, we use no-reference metrics (Tenengrad gradient sharpness and Shannon entropy).
