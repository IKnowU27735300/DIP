# Demonstration Script & Faculty Review Walkthrough (5–7 Minutes)

**Course:** DSC4019 – Digital Image Processing Mini Project  
**Student:** Anish Inamadar  
**Project:** AI-Based Intelligent Image Processing and Analysis System  

---

## 1. Demo Setup Checklist (Pre-Flight)
- [ ] Confirm terminal is open in workspace root: `s:\CODE\DIP`
- [ ] Run test suite to verify system integrity: `python -m pytest tests/ -v`
- [ ] Launch application: `streamlit run app.py`
- [ ] Browser opens at `http://localhost:8501`

---

## 2. Minute-by-Minute Presentation Script

### Minute 0:00 – 1:00 | Introduction & Scope (Tab 1: Overview)
- **Speaker:** "Good morning/afternoon, esteemed faculty members. My name is Anish Inamadar. Today I am presenting our mini-project for DSC4019: the AI-Based Intelligent Image Processing and Analysis System."
- **Action:** Show Tab 1 (*Project Overview & Blueprint*).
- **Key Point:** Highlight the mapped faculty requirements, the 4 review milestone schedule leading up to 22 Dec 2026, and the primary dataset lock to the **Bone Fracture Dataset - Tibia and Fibula** (`2,000 fracture` + `127 normal` X-rays).

### Minute 1:00 – 2:30 | Dataset Governance & Explorer (Tab 2: Bone X-Ray Explorer)
- **Action:** Switch to Tab 2 (*Tibia & Fibula Dataset Explorer*).
- **Key Point:** Show the automated class-aware scanning engine (`src/acquisition.py:scan_dataset_inventory()`). Explain the key audit discovery: `fracture` images are `224x224`/`700x700` RGB PNGs, while `normal` images are high-resolution clinical Grayscale X-rays up to `4248x4909` px. Raw images remain strictly read-only and uncommitted.

### Minute 2:30 – 4:00 | Image Ingestion, Validation & Live Diagnostics (Tab 3)
- **Action:** Switch to Tab 3 (*Image Acquisition & Ingestion*).
- **Action:** Open a sample Tibia/Fibula X-ray (`fracture/0.png` or `normal/0.png`).
- **Key Point:** Demonstrate real-time metadata calculation: width, height, channel count, dynamic range, bit depth, aspect ratio, and memory footprint.
- **Action:** Show the interactive intensity histogram (RGB multi-channel or Grayscale distribution). Toggle the grayscale ingestion mode to demonstrate dynamic color conversion.

### Minute 4:00 – 5:30 | Code Modularity & Automated Testing
- **Action:** Switch to VS Code / terminal.
- **Key Point:** Show `src/acquisition.py`, `src/visualization.py`, and the automated test suite in `tests/test_acquisition.py`.
- **Command:** Run `python -m pytest tests/test_acquisition.py -v`.
- **Key Point:** "All 8 unit tests validate edge cases, including corrupt headers, invalid extensions, zero-byte files, and buffer loading with a 100% pass rate."

### Minute 5:30 – 6:30 | Next Milestone & Q&A Transition
- **Key Point:** "For Review 2 (27 Nov 2026), we will demonstrate the core spatial and frequency domain modules: CLAHE, Bilateral denoising, 2D-FFT spectral visualization, and Butterworth filtering. Thank you, and I look forward to your questions."
