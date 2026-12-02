# Weekly Progress Report — Week 4 (29 Nov – 05 Dec 2026)
**Project Title:** AI-Based Intelligent Image Processing and Analysis System  
**Course:** DSC4019 – Digital Image Processing | M.Tech Data Science  
**Student:** Anish Inamadar  
**Target Project Submission Date:** **22 December 2026**  
**Milestone:** Segmentation, Edge Detection & Mathematical Morphology  

---

## 📌 This Week's 2 Main Topics
1. **Topic 1:** Image Segmentation & Binarization (Global Thresholding, Otsu's Optimal Thresholding, Adaptive Gaussian Binarization) (`src/segmentation.py`)
2. **Topic 2:** Gradient Edge Detection (Sobel, Scharr, Multi-Stage Canny with Hysteresis) & Mathematical Morphology (Erosion, Dilation, Opening, Closing, Watershed) (`src/segmentation.py`)

---

## 💬 How to Explain Week 4 to Your Professor (30-Second Talk Track)

> *"Good morning, Professor. In Week 4, I developed our **Image Segmentation and Morphology Engine** (`src/segmentation.py`), covering two core topics for isolating biological structures:  
> **First (Topic 1):** I implemented **Thresholding & Binarization**. I built manual thresholding, **Otsu’s optimal thresholding** (which automatically finds the threshold that minimizes intra-class variance between cells and background), and **Adaptive Gaussian Thresholding** to handle uneven radiographic X-ray imaging illumination.  
> **Second (Topic 2):** I built **Edge Detection & Mathematical Morphology**. I implemented **Sobel and Scharr gradient operators**, followed by the multi-stage **Canny Edge Detector** with non-maximum suppression and dual-threshold hysteresis. Then, I added **Morphological Operations** (erosion to detach touching cells, dilation to bridge broken membranes, opening to eliminate background noise, and closing to seal internal vacuoles), and concluded with **Distance-Transform Watershed Segmentation** to resolve clumped cortical bone edges.  
> This allows us to separate foreground biological cells from background cleanly."*

---

## 🔍 Topic 1: Image Segmentation & Thresholding (Otsu & Adaptive)

### What It Means in Simple Words:
Segmentation means separating the "objects of interest" (cells, nuclei, bacteria) from the background. Binarization turns a grayscale image into pure black (background) and pure white (foreground).

### What We Built:
1. **Manual Thresholding:**
   - Lets the user pick a fixed cutoff $T \in [0, 255]$: if pixel $> T$, turn white, else black.
2. **Otsu’s Optimal Thresholding (`apply_thresholding`):**
   - You don't have to guess the threshold!
   - Otsu's algorithm scans all 256 possible intensity levels and calculates the **within-class variance** $\sigma_w^2(T)$ and **between-class variance** $\sigma_b^2(T)$:
     $$\sigma_b^2(T) = \omega_0(T) \omega_1(T) [\mu_0(T) - \mu_1(T)]^2$$
   - It automatically selects the exact threshold $T^*$ that maximizes the separation between the foreground and background peaks in the histogram.
3. **Adaptive Gaussian Thresholding:**
   - Under non-uniform radiographic X-ray imaging lighting (e.g., center is bright, corners are dark), a single global threshold fails.
   - Adaptive thresholding calculates a local threshold for every individual pixel based on a Gaussian-weighted neighborhood, handling uneven illumination seamlessly.

---

## 🔍 Topic 2: Gradient Edge Detection & Mathematical Morphology

### What It Means in Simple Words:
- **Edge Detection:** Finds boundaries where pixel brightness changes rapidly.
- **Morphology:** Uses small geometrical shapes (structuring elements like disks or rectangles) to clean up binary masks, disconnect touching objects, and fill holes.

### What We Built:
1. **Gradient Operators (Sobel & Scharr):**
   - Convolves the image with horizontal ($G_x$) and vertical ($G_y$) derivative kernels:
     $$G = \sqrt{G_x^2 + G_y^2}, \quad \theta = \arctan\left(\frac{G_y}{G_x}\right)$$
   - Produces gradient magnitude and orientation maps of cortical bone edges.
2. **Canny Edge Detection (Multi-Stage):**
   - Step 1: Smooth with Gaussian filter to reduce noise.
   - Step 2: Calculate gradient magnitude and angle.
   - Step 3: **Non-Maximum Suppression (NMS)** to thin thick edge boundaries down to 1-pixel width.
   - Step 4: **Dual-Threshold Hysteresis:** Uses two thresholds ($T_{\text{low}}$ and $T_{\text{high}}$) to keep strong edges and only retain weak edges if they are connected to strong edges.
3. **Mathematical Morphology (`apply_morphology`):**
   - **Erosion ($A \ominus B$):** Shrinks white regions; peels off surface noise and separates touching cells.
   - **Dilation ($A \oplus B$):** Expands white regions; bridges small gaps in broken cortical bone fracture boundaries.
   - **Opening ($A \circ B = (A \ominus B) \oplus B$):** Erosion followed by dilation; eliminates small background noise specks while preserving cell sizes.
   - **Closing ($A \bullet B = (A \oplus B) \ominus B$):** Dilation followed by erosion; fills tiny dark holes inside soft tissue / trabecular bone.
4. **Marker-Controlled Watershed Segmentation:**
   - Computes Euclidean distance transform on binary masks to locate cell centers (seeds).
   - Treats the image as a topographic surface where brightness represents elevation, flooding from seeds to cleanly delineate boundaries between touching cells.

---

## 📊 Key Results to Show Your Professor

| Technique | Purpose in Orthopedic X-Ray | Primary Advantage |
| :--- | :--- | :--- |
| **Otsu Thresholding** | Unsupervised foreground/background split | Zero manual parameter tuning required |
| **Adaptive Gaussian** | Correcting uneven X-ray exposure | Accurately segments cortical bone across shaded regions |
| **Canny Edge Detector** | Cell boundary delineation | Thin, continuous 1-pixel edges via hysteresis |
| **Morphological Opening**| Background debris cleaning | Removes optical specks without altering cell shape |
| **Watershed Transform** | Clumped cell separation | Accurately separates touching overlapping cells |

---

## 🎓 Viva Questions for Week 4 & Simple Answers

### Q1: *"How does Otsu's method choose the threshold mathematically?"*
> **Answer:** *"Otsu’s algorithm iterates through all possible threshold values $t \in [0, 255]$ and computes the between-class variance: $\sigma_b^2(t) = \omega_0(t) \omega_1(t) [\mu_0(t) - \mu_1(t)]^2$, where $\omega_0, \omega_1$ are the probabilities of the background and foreground classes, and $\mu_0, \mu_1$ are their mean intensities. The optimal threshold $T^*$ is selected where the between-class variance is maximized, which simultaneously minimizes the within-class variance."*

### Q2: *"What is the difference between Morphological Opening and Closing?"*
> **Answer:** *"Opening is an erosion followed by a dilation ($A \circ B = (A \ominus B) \oplus B$). It removes small bright foreground noise specks and smooths object contours without noticeably changing object area. Closing is a dilation followed by an erosion ($A \bullet B = (A \oplus B) \ominus B$). It fills small dark holes, bridges narrow gaps in cortical bone fracture boundaries, and joins closely spaced components."*

---

## 📁 Evidence Files
- Code: `src/segmentation.py`, `src/visualization.py`, `app.py`
- Tests: `tests/test_segmentation.py`
- UI: Interactive Segmentation Laboratory in Tab 6 of Streamlit
