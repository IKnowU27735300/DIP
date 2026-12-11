# Technical Explanation Document & Mathematical Foundations
**Project:** AI-Based Intelligent Image Processing and Analysis System (OrthoScan AI)  
**Course:** DSC4019 – Digital Image Processing | **Student:** Anish Inamadar  

---

## 1. Mathematical Formulations Across All Core Modules

1. **Grayscale Luminance Conversion (Week 1):**
   $$Y = 0.299R + 0.587G + 0.114B$$
   Proportional scaling avoids bone geometry distortion:
   $$s = \min\left(\frac{W_t}{W_0}, \frac{H_t}{H_0}\right)$$

2. **Power-Law Gamma & CLAHE (Week 2):**
   - Power-Law LUT: $s = 255 \cdot (r / 255)^\gamma$
   - Bilateral Filter:
     $$I_{BF}(i,j) = \frac{1}{W_p} \sum_{(k,l)\in\Omega} I(k,l)\exp\left(-\frac{(i-k)^2+(j-l)^2}{2\sigma_d^2}\right)\exp\left(-\frac{\|I(i,j)-I(k,l)\|^2}{2\sigma_r^2}\right)$$
   - Unsharp Masking: $g(x,y) = f(x,y) + k \cdot [f(x,y) - f_{\text{blur}}(x,y)]$

3. **2D-DFT & Filter Transfers (Week 3):**
   - Centered Magnitude: $S(u,v) = \log(1 + |F_{\text{shift}}(u,v)|)$
   - Gaussian LPF: $H(u,v) = \exp(-D^2(u,v)/(2D_0^2))$ | Butterworth: $(1 + [D(u,v)/D_0]^{2n})^{-1}$
   - 2D Haar DWT Subbands: Row + Column 1D Haar sum/difference scaled by $1/\sqrt{2}$.

4. **Otsu Thresholding & Morphology (Week 4):**
   - Otsu maximizes between-class variance: $\sigma_b^2(T) = \omega_0(T)\omega_1(T)[\mu_0(T) - \mu_1(T)]^2$
   - Opening: $A \circ B = (A \ominus B) \oplus B$ | Closing: $A \bullet B = (A \oplus B) \ominus B$

5. **GLCM Haralick Textures & Hu Moments (Week 5):**
   - Contrast: $\sum_{i,j}|i-j|^2 P(i,j)$ | Homogeneity: $\sum_{i,j} \frac{P(i,j)}{1+|i-j|}$ | Energy (ASM): $\sum_{i,j} P(i,j)^2$
   - Hu Moments ($\phi_1 \dots \phi_7$): Scale, translation, rotation invariant central algebraic combinations.

6. **Evaluation Metrics (Week 6):**
   - $\text{PSNR} = 10\log_{10}(255^2 / \text{MSE})$, SSIM, and No-Reference Tenengrad Focus ($\overline{G_x^2 + G_y^2}$).

---

## 2. Reproducibility & Verification Commands
- Dataset verification: `python scripts/verify_dataset.py` (`2,127` PNGs verified)
- Full test suite: `python -m pytest tests/ -v` (**`46 / 46` passing**)
- HTML/JS Web + Docker server: `python server.py` (port `5000`) or `docker compose up --build`
- Streamlit App: `streamlit run app.py` (port `8501`)
