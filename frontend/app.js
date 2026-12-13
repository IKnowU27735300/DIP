/**
 * OrthoScan AI — Complete DIP Pipeline Frontend Logic (Weeks 01–07).
 * Course: DSC4019 Digital Image Processing | M.Tech Data Science
 * Dataset: Bone Fracture Dataset - Tibia and Fibula (2,127 X-Rays)
 * Student: Anish Inamadar
 */

document.addEventListener("DOMContentLoaded", () => {
  // Global Application State
  let allInventoryFiles = [];
  let activeClass = "fracture";
  let originalRawBase64 = null;
  let originalRawMeta = null;
  let originalFilename = "Radiograph";
  let currentImageBase64 = null;
  let currentProcessedBase64 = null;
  let currentMetadata = null;
  let backendOnline = true;

  const engineModeBadge = document.getElementById("engineModeBadge");
  const cleaningControls = document.getElementById("cleaningControls");
  const cleaningAuditCard = document.getElementById("cleaningAuditCard");
  const cleaningStageBadge = document.getElementById("cleaningStageBadge");
  const cleaningAuditGrid = document.getElementById("cleaningAuditGrid");
  const cleaningStagesList = document.getElementById("cleaningStagesList");
  const runCleaningBtn = document.getElementById("runCleaningBtn");
  const chainCleanToEnhanceBtn = document.getElementById("chainCleanToEnhanceBtn");
  const promoteOutputBtn = document.getElementById("promoteOutputBtn");
  const downloadOutputBtn = document.getElementById("downloadOutputBtn");
  const resetOriginalBtn = document.getElementById("resetOriginalBtn");
  const toggleCompareModeBtn = document.getElementById("toggleCompareModeBtn");
  const sideBySideView = document.getElementById("sideBySideView");
  const sbsBefore = document.getElementById("sbsBefore");
  const sbsAfter = document.getElementById("sbsAfter");
  const useChainedInput = document.getElementById("useChainedInput");
  const enhCards = document.querySelectorAll("#enhancementCardGrid .enh-card");
  const spStretch = document.getElementById("sp-params-stretch");
  const spPointInfo = document.getElementById("sp-params-pointinfo");
  const pointInfoNote = document.getElementById("pointInfoNote");

  // DOM Elements - Selectors & Ingestion
  const dropArea = document.getElementById("dropArea");
  const fileInput = document.getElementById("fileInput");
  const specimenList = document.getElementById("specimenList");
  const specimenDropdown = document.getElementById("specimenDropdown");
  const classFilterBtns = document.querySelectorAll("#classFilterGroup .specimen-chip");
  const refreshInventoryBtn = document.getElementById("refreshInventoryBtn");

  // Comparison Viewport
  const imgBefore = document.getElementById("imgBefore");
  const imgAfter = document.getElementById("imgAfter");
  const imgAfterWrapper = document.getElementById("imgAfterWrapper");
  const sliderHandle = document.getElementById("sliderHandle");
  const comparisonWrapper = document.getElementById("comparisonWrapper");
  const opBadge = document.getElementById("opBadge");

  // HUD Elements
  const hudName = document.getElementById("hudName");
  const hudRes = document.getElementById("hudRes");
  const hudChannels = document.getElementById("hudChannels");
  const hudFocus = document.getElementById("hudFocus");
  const hudLatency = document.getElementById("hudLatency");

  // Tabs & Views
  const tabBtns = document.querySelectorAll(".tab-btn");
  const datasetControls = document.getElementById("datasetControls");
  const ingestionControls = document.getElementById("ingestionControls");
  const prepControls = document.getElementById("prepControls");
  const spatialControls = document.getElementById("spatialControls");
  const freqControls = document.getElementById("freqControls");
  const segControls = document.getElementById("segControls");
  const featuresControls = document.getElementById("featuresControls");
  const evalControls = document.getElementById("evalControls");

  const activeWeekView = document.getElementById("activeWeekView");
  const lockedWeeksView = document.getElementById("lockedWeeksView");
  const channelDecompSection = document.getElementById("channelDecompSection");
  const channelsGrid = document.getElementById("channelsGrid");
  const freqGallery = document.getElementById("freqGallery");
  const freqGalleryBadge = document.getElementById("freqGalleryBadge");
  const ringingGallery = document.getElementById("ringingGallery");
  const ringingBadge = document.getElementById("ringingBadge");
  const ringingGrid = document.getElementById("ringingGrid");
  const waveletGallery = document.getElementById("waveletGallery");
  const waveletEnergyBadge = document.getElementById("waveletEnergyBadge");
  const waveletGrid = document.getElementById("waveletGrid");
  const analyticsSummaryCard = document.getElementById("analyticsSummaryCard");
  const analyticsBadge = document.getElementById("analyticsBadge");
  const analyticsGrid = document.getElementById("analyticsGrid");
  const evalBenchCard = document.getElementById("evalBenchCard");
  const evalTotalBadge = document.getElementById("evalTotalBadge");
  const evalTableBody = document.getElementById("evalTableBody");
  const metaTableBody = document.getElementById("metaTableBody");

  // Week 01 Preprocessing Form Controls
  const prepMode = document.getElementById("prepMode");
  const panelColorspace = document.getElementById("panel-colorspace");
  const panelResize = document.getElementById("panel-resize");
  const panelNormalize = document.getElementById("panel-normalize");
  const targetColorSpace = document.getElementById("targetColorSpace");
  const formulaExplanation = document.getElementById("formulaExplanation");

  const resizeScale = document.getElementById("resizeScale");
  const customResizeInputs = document.getElementById("customResizeInputs");
  const targetW = document.getElementById("targetW");
  const targetWVal = document.getElementById("targetWVal");
  const targetH = document.getElementById("targetH");
  const targetHVal = document.getElementById("targetHVal");
  const preserveAspect = document.getElementById("preserveAspect");
  const interpMethod = document.getElementById("interpMethod");

  const normMethod = document.getElementById("normMethod");
  const applyPrepBtn = document.getElementById("applyPrepBtn");

  // Week 02 Spatial Enhancement Form Controls
  const spatialOp = document.getElementById("spatialOp");
  const spClahe = document.getElementById("sp-params-clahe");
  const spGamma = document.getElementById("sp-params-gamma");
  const spCb = document.getElementById("sp-params-cb");
  const spFilter = document.getElementById("sp-params-filter");
  const spUnsharp = document.getElementById("sp-params-unsharp");
  const spLaplacian = document.getElementById("sp-params-laplacian");
  const applySpatialBtn = document.getElementById("applySpatialBtn");

  // Week 03 Frequency & Wavelet Controls
  const freqOp = document.getElementById("freqOp");
  const freqFilterParams = document.getElementById("freqFilterParams");
  const freqTypeGroup = document.getElementById("freqTypeGroup");
  const freqPassGroup = document.getElementById("freqPassGroup");
  const applyFreqBtn = document.getElementById("applyFreqBtn");

  function hideExtraGalleries() {
    channelDecompSection.classList.add("hidden");
    freqGallery.classList.add("hidden");
    ringingGallery.classList.add("hidden");
    waveletGallery.classList.add("hidden");
    if (cleaningAuditCard) cleaningAuditCard.classList.add("hidden");
    if (analyticsSummaryCard) analyticsSummaryCard.classList.add("hidden");
    if (evalBenchCard) evalBenchCard.classList.add("hidden");
  }

  // Histogram Canvas
  const histCanvas = document.getElementById("histCanvas");
  const ctx = histCanvas.getContext("2d");

  // ---------------------------------------------------------------------------
  // 1. INITIALIZATION & DATASET INVENTORY LOAD (AUTO-FALLBACK TO BROWSER ENGINE)
  // ---------------------------------------------------------------------------
  async function loadDatasetInventory() {
    try {
      const res = await fetch("/api/dataset/inventory");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      backendOnline = true;
      if (engineModeBadge) {
        engineModeBadge.textContent = "Python OpenCV API";
        engineModeBadge.style.color = "#34d399";
      }
      allInventoryFiles = data.files || [];

      if (data.classes) {
        classFilterBtns.forEach(btn => {
          const cls = btn.getAttribute("data-cls");
          const count = data.classes[cls] ?? 0;
          const label = cls.charAt(0).toUpperCase() + cls.slice(1);
          btn.textContent = `${label} (${count})`;
        });
      }

      renderClassSpecimens(activeClass, true);
    } catch (err) {
      backendOnline = false;
      if (engineModeBadge) {
        engineModeBadge.textContent = "Browser Canvas Engine";
        engineModeBadge.style.color = "#60a5fa";
      }
      specimenList.innerHTML = `<span class="picker-label">Static Edge Mode — Upload any image or try Demo X-Ray</span>`;
      loadStaticDemoXray();
    }
  }

  function renderClassSpecimens(cls, autoLoadFirst = false) {
    activeClass = cls;
    const filtered = allInventoryFiles.filter(f => f.class === cls);

    specimenDropdown.innerHTML = "";
    filtered.forEach(file => {
      const opt = document.createElement("option");
      opt.value = file.relative_path;
      opt.textContent = `${file.relative_path} (${file.size_kb} KB)`;
      specimenDropdown.appendChild(opt);
    });

    specimenList.innerHTML = "";
    const quickSamples = filtered.slice(0, 8);
    if (quickSamples.length > 0) {
      quickSamples.forEach((file, index) => {
        const btn = document.createElement("button");
        btn.className = "specimen-chip";
        btn.textContent = file.relative_path;
        btn.title = `Class: ${file.class}, Size: ${file.size_kb} KB`;
        btn.addEventListener("click", () => {
          specimenDropdown.value = file.relative_path;
          loadSpecimen(file.relative_path, btn);
        });
        specimenList.appendChild(btn);

        if (autoLoadFirst && index === 0) {
          specimenDropdown.value = file.relative_path;
          loadSpecimen(file.relative_path, btn);
        }
      });
    } else {
      specimenList.innerHTML = `<span class="picker-label">No radiographs found in class '${cls}'</span>`;
    }
  }

  classFilterBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      classFilterBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderClassSpecimens(btn.getAttribute("data-cls"), true);
    });
  });

  if (specimenDropdown) {
    specimenDropdown.addEventListener("change", () => {
      if (specimenDropdown.value) {
        loadSpecimen(specimenDropdown.value, null);
      }
    });
  }

  async function loadSpecimen(relativePath, activeBtn = null) {
    document.querySelectorAll("#specimenList .specimen-chip").forEach(c => c.classList.remove("active"));
    if (activeBtn) activeBtn.classList.add("active");

    try {
      const res = await fetch(`/api/dataset/image/${relativePath}`);
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      originalRawBase64 = data.image;
      originalRawMeta = data.metadata;
      originalFilename = relativePath;
      setImageState(data.image, data.image, data.metadata, relativePath);
      opBadge.textContent = `Original (${relativePath})`;
      hideExtraGalleries();
    } catch (err) {
      alert("Error loading radiograph: " + err);
    }
  }

  if (refreshInventoryBtn) {
    refreshInventoryBtn.addEventListener("click", loadDatasetInventory);
  }

  // ---------------------------------------------------------------------------
  // 2. STATE & VIEWPORT MANAGEMENT
  // ---------------------------------------------------------------------------
  function setImageState(origB64, procB64, meta, filename = "Custom X-Ray", latency = 0.0) {
    currentImageBase64 = origB64;
    currentProcessedBase64 = procB64;
    currentMetadata = meta;

    imgBefore.src = origB64;
    imgAfter.src = procB64;
    if (sbsBefore) sbsBefore.src = origB64;
    if (sbsAfter) sbsAfter.src = procB64;
    setSliderPosition(50);

    hudName.textContent = filename.length > 22 ? filename.substring(0, 20) + "..." : filename;
    hudRes.textContent = `${meta.width} x ${meta.height} px`;
    hudChannels.textContent = `${meta.channels} (${meta.color_mode || "Raw"})`;
    hudFocus.textContent = meta.tenengrad_after !== undefined ? `${meta.tenengrad_after}` : `[${Math.round(meta.min_intensity)}, ${Math.round(meta.max_intensity)}]`;
    hudLatency.textContent = `${latency} ms`;

    drawHistogramFromImage(procB64);
    renderMetadataTable(meta);
  }

  function renderMetadataTable(meta) {
    const academicNotes = {
      filename: "Source file identifier in Tibia & Fibula dataset or user upload",
      width: "Horizontal spatial dimension (columns M)",
      height: "Vertical spatial dimension (rows N)",
      channels: "Spectral band depth (1 = Grayscale radiograph, 3 = RGB-encoded PNG)",
      color_mode: "Color model representation in memory",
      dtype: "Numerical data type representation per pixel (uint8)",
      min_intensity: "Lower dynamic range boundary (dark X-ray background)",
      max_intensity: "Upper dynamic range boundary (dense cortical bone)",
      aspect_ratio: "Proportional aspect ratio (Width / Height)",
      memory_size_kb: "Uncompressed array footprint in memory",
      mean_intensity: "First statistical moment: overall radiograph exposure level",
      std_intensity: "Second central moment: global bone-to-tissue contrast spread",
      tenengrad_before: "Baseline Sobel gradient energy focus metric",
      tenengrad_after: "Post-enhancement Sobel gradient energy focus metric",
      entropy_before: "Baseline Shannon entropy (information bits/pixel)",
      entropy_after: "Post-enhancement Shannon entropy (information bits/pixel)",
      psnr_to_input_db: "Peak Signal-to-Noise Ratio (dB) vs. input radiograph",
      ssim_to_input: "Structural Similarity Index (SSIM) vs. input radiograph"
    };

    let rowsHtml = "";
    for (const [key, val] of Object.entries(meta)) {
      if (val === null || val === undefined) continue;
      const note = academicNotes[key] || "Extracted DIP feature parameter";
      rowsHtml += `
        <tr>
          <td><strong>${key}</strong></td>
          <td>${val}</td>
          <td style="color: var(--text-muted);">${note}</td>
        </tr>
      `;
    }
    metaTableBody.innerHTML = rowsHtml;
  }

  // ---------------------------------------------------------------------------
  // 3. INTERACTIVE SPLIT COMPARISON SLIDER
  // ---------------------------------------------------------------------------
  let isDragging = false;

  function setSliderPosition(percentage) {
    const clamped = Math.max(0, Math.min(100, percentage));
    comparisonWrapper.style.setProperty("--split", `${clamped}%`);
    sliderHandle.style.left = `${clamped}%`;
  }

  function updateSliderFromEvent(e) {
    const rect = comparisonWrapper.getBoundingClientRect();
    const clientX = e.clientX !== undefined ? e.clientX : (e.touches && e.touches[0] ? e.touches[0].clientX : null);
    if (clientX === null || rect.width <= 0) return;
    const percentage = ((clientX - rect.left) / rect.width) * 100;
    setSliderPosition(percentage);
  }

  function handleSliderMove(e) {
    if (!isDragging) return;
    updateSliderFromEvent(e);
  }

  comparisonWrapper.addEventListener("mousedown", (e) => {
    isDragging = true;
    updateSliderFromEvent(e);
  });
  window.addEventListener("mouseup", () => isDragging = false);
  window.addEventListener("mousemove", handleSliderMove);

  comparisonWrapper.addEventListener("touchstart", (e) => {
    isDragging = true;
    updateSliderFromEvent(e);
  }, { passive: true });
  window.addEventListener("touchend", () => isDragging = false);
  window.addEventListener("touchmove", handleSliderMove, { passive: true });

  if (toggleCompareModeBtn && sideBySideView) {
    let isSideBySide = false;
    toggleCompareModeBtn.addEventListener("click", () => {
      isSideBySide = !isSideBySide;
      comparisonWrapper.classList.toggle("hidden", isSideBySide);
      sideBySideView.classList.toggle("hidden", !isSideBySide);
      toggleCompareModeBtn.textContent = isSideBySide ? "↔ Switch to Split Curtain" : "🪟 Switch to Side-by-Side";
    });
  }

  // ---------------------------------------------------------------------------
  // 4. TAB SWITCHING (CLEANING, ENHANCEMENT & FULL DIP SUITE)
  // ---------------------------------------------------------------------------
  function activateTab(tabId) {
    tabBtns.forEach(b => b.classList.toggle("active", b.getAttribute("data-tab") === tabId));

    if (cleaningControls) cleaningControls.classList.add("hidden");
    datasetControls.classList.add("hidden");
    ingestionControls.classList.add("hidden");
    prepControls.classList.add("hidden");
    spatialControls.classList.add("hidden");
    freqControls.classList.add("hidden");
    if (segControls) segControls.classList.add("hidden");
    if (featuresControls) featuresControls.classList.add("hidden");
    if (evalControls) evalControls.classList.add("hidden");

    activeWeekView.classList.remove("hidden");
    lockedWeeksView.classList.add("hidden");

    if (tabId === "tab-cleaning" && cleaningControls) {
      cleaningControls.classList.remove("hidden");
    } else if (tabId === "tab-dataset") {
      datasetControls.classList.remove("hidden");
    } else if (tabId === "tab-ingestion") {
      ingestionControls.classList.remove("hidden");
    } else if (tabId === "tab-preprocessing") {
      prepControls.classList.remove("hidden");
    } else if (tabId === "tab-spatial") {
      spatialControls.classList.remove("hidden");
    } else if (tabId === "tab-frequency") {
      freqControls.classList.remove("hidden");
    } else if (tabId === "tab-segmentation" && segControls) {
      segControls.classList.remove("hidden");
    } else if (tabId === "tab-features" && featuresControls) {
      featuresControls.classList.remove("hidden");
    } else if (tabId === "tab-evaluation" && evalControls) {
      evalControls.classList.remove("hidden");
      lockedWeeksView.classList.remove("hidden");
    }
  }

  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      activateTab(btn.getAttribute("data-tab"));
    });
  });

  // ---------------------------------------------------------------------------
  // 5. FILE UPLOAD & VALIDATION (WEEK 01 TOPIC 1)
  // ---------------------------------------------------------------------------
  dropArea.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) uploadFile(e.target.files[0]);
  });
  dropArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropArea.style.borderColor = "var(--primary)";
  });
  dropArea.addEventListener("dragleave", () => {
    dropArea.style.borderColor = "var(--border)";
  });
  dropArea.addEventListener("drop", (e) => {
    e.preventDefault();
    dropArea.style.borderColor = "var(--border)";
    if (e.dataTransfer.files.length > 0) uploadFile(e.dataTransfer.files[0]);
  });

  async function uploadFile(file) {
    if (file.size > 50 * 1024 * 1024) {
      alert("File exceeds 50MB size limit.");
      return;
    }
    if (!backendOnline) {
      const reader = new FileReader();
      reader.onload = async (ev) => {
        const b64 = ev.target.result;
        const meta = await computeBrowserImageMetadata(b64, file.name);
        originalRawBase64 = b64;
        originalRawMeta = meta;
        originalFilename = file.name;
        document.querySelectorAll("#specimenList .specimen-chip").forEach(c => c.classList.remove("active"));
        setImageState(b64, b64, meta, file.name);
        opBadge.textContent = "Ingested (Browser Edge)";
        hideExtraGalleries();
      };
      reader.readAsDataURL(file);
      return;
    }
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      originalRawBase64 = data.image;
      originalRawMeta = data.metadata;
      originalFilename = data.filename;
      document.querySelectorAll("#specimenList .specimen-chip").forEach(c => c.classList.remove("active"));
      setImageState(data.image, data.image, data.metadata, data.filename);
      opBadge.textContent = "Ingested & Validated";
      hideExtraGalleries();
    } catch (err) {
      alert("Validation/Upload failed: " + err);
    }
  }

  // ---------------------------------------------------------------------------
  // 6. WEEK 01 PREPROCESSING CONTROLS
  // ---------------------------------------------------------------------------
  function setupSliderSync(sliderId, labelId, fmt = "{val}") {
    const s = document.getElementById(sliderId);
    const l = document.getElementById(labelId);
    if (!s || !l) return;
    s.addEventListener("input", () => {
      l.textContent = fmt.replace("{val}", s.value);
    });
  }

  setupSliderSync("targetW", "targetWVal", "{val} px");
  setupSliderSync("targetH", "targetHVal", "{val} px");
  setupSliderSync("claheClip", "claheClipVal");
  setupSliderSync("claheGrid", "claheGridVal", "{val}x{val}".replace("{val}", "8"));
  setupSliderSync("gammaInput", "gammaVal");
  setupSliderSync("alphaInput", "alphaVal");
  setupSliderSync("betaInput", "betaVal");
  setupSliderSync("bfD", "bfDVal");
  setupSliderSync("bfSc", "bfScVal");
  setupSliderSync("unsharpAmt", "unsharpAmtVal");
  setupSliderSync("unsharpThresh", "unsharpThreshVal");
  setupSliderSync("lapAlpha", "lapAlphaVal");
  setupSliderSync("cutoffInput", "cutoffVal", "{val} px");
  setupSliderSync("stretchLow", "stretchLowVal", "{val}%");
  setupSliderSync("stretchHigh", "stretchHighVal", "{val}%");

  const claheGridSlider = document.getElementById("claheGrid");
  const claheGridLabel = document.getElementById("claheGridVal");
  if (claheGridSlider && claheGridLabel) {
    claheGridSlider.addEventListener("input", () => {
      claheGridLabel.textContent = `${claheGridSlider.value}x${claheGridSlider.value}`;
    });
  }

  prepMode.addEventListener("change", () => {
    const val = prepMode.value;
    panelColorspace.classList.toggle("hidden", val !== "colorspace");
    panelResize.classList.toggle("hidden", val !== "resize");
    panelNormalize.classList.toggle("hidden", val !== "normalize");
  });

  targetColorSpace.addEventListener("change", () => {
    const s = targetColorSpace.value;
    if (s === "GRAY") formulaExplanation.textContent = "Luminance Y = 0.299*R + 0.587*G + 0.114*B (ITU-R BT.601)";
    else if (s === "HSV") formulaExplanation.textContent = "H: Hue [0°-360°], S: Saturation [0-1], V: Brightness Value";
    else if (s === "LAB") formulaExplanation.textContent = "CIE L*: Lightness [0-100], a*: Green-Red, b*: Blue-Yellow";
    else if (s === "YCRCB") formulaExplanation.textContent = "Y: Luma, Cr: Red Chroma Difference, Cb: Blue Chroma Difference";
    else formulaExplanation.textContent = "Standard 3-band additive Red-Green-Blue color model";
  });

  resizeScale.addEventListener("change", () => {
    customResizeInputs.classList.toggle("hidden", resizeScale.value !== "custom");
  });

  applyPrepBtn.addEventListener("click", async () => {
    if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
    const mode = prepMode.value;

    if (mode === "colorspace") {
      freqGallery.classList.add("hidden");
      ringingGallery.classList.add("hidden");
      waveletGallery.classList.add("hidden");
      const space = targetColorSpace.value;
      try {
        const res = await fetch("/api/preprocess/colorspace", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentImageBase64, target_space: space })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        setImageState(currentImageBase64, data.processed_image, data.metadata, `Transformed (${space})`, data.latency_ms);
        opBadge.textContent = `Color Space: ${space}`;

        if (data.channels && Object.keys(data.channels).length > 0) {
          channelsGrid.innerHTML = "";
          for (const [chName, chB64] of Object.entries(data.channels)) {
            const card = document.createElement("div");
            card.className = "channel-card";
            card.innerHTML = `<img src="${chB64}" alt="${chName}"><span>${chName}</span>`;
            channelsGrid.appendChild(card);
          }
          channelDecompSection.classList.remove("hidden");
        } else {
          channelDecompSection.classList.add("hidden");
        }
      } catch (err) {
        alert("Color space conversion failed: " + err);
      }
    } else if (mode === "resize") {
      channelDecompSection.classList.add("hidden");
      let w = resizeScale.value === "custom" ? parseInt(targetW.value) : Math.max(16, Math.round(currentMetadata.width * parseFloat(resizeScale.value)));
      let h = resizeScale.value === "custom" ? parseInt(targetH.value) : Math.max(16, Math.round(currentMetadata.height * parseFloat(resizeScale.value)));
      try {
        const res = await fetch("/api/preprocess/resize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image: currentImageBase64,
            target_width: w,
            target_height: h,
            preserve_aspect_ratio: preserveAspect.checked,
            interpolation: interpMethod.value
          })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        setImageState(currentImageBase64, data.processed_image, data.metadata, `Resized (${data.final_dimensions})`, data.latency_ms);
        opBadge.textContent = `Resized: ${data.final_dimensions}`;
      } catch (err) {
        alert("Resize operation failed: " + err);
      }
    } else if (mode === "normalize") {
      channelDecompSection.classList.add("hidden");
      const norm = normMethod.value;
      try {
        const res = await fetch("/api/preprocess/normalize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentImageBase64, method: norm })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        setImageState(currentImageBase64, data.processed_image, data.metadata, `Normalized (${norm})`, data.latency_ms);
        opBadge.textContent = `Normalized: ${norm.toUpperCase()}`;
      } catch (err) {
        alert("Normalization failed: " + err);
      }
    }
  });

  // ---------------------------------------------------------------------------
  // 7. ENHANCEMENT TYPES & DATA CLEANING CONTROLLERS + BROWSER CANVAS ENGINE
  // ---------------------------------------------------------------------------
  function syncSpatialSubpanels(val) {
    enhCards.forEach(c => c.classList.toggle("active", c.getAttribute("data-op") === val));
    spClahe.classList.toggle("hidden", val !== "clahe");
    if (spStretch) spStretch.classList.toggle("hidden", val !== "contrast_stretch");
    spGamma.classList.toggle("hidden", val !== "gamma");
    spCb.classList.toggle("hidden", val !== "contrast_brightness");
    spFilter.classList.toggle("hidden", val !== "filter");
    spUnsharp.classList.toggle("hidden", val !== "unsharp");
    spLaplacian.classList.toggle("hidden", val !== "laplacian");
    if (spPointInfo) {
      const showInfo = val === "log" || val === "negative" || val === "he";
      spPointInfo.classList.toggle("hidden", !showInfo);
      if (pointInfoNote) {
        if (val === "log") pointInfoNote.textContent = "Logarithmic transform s = c · log(1 + r) expands dark soft-tissue and trabecular intensities.";
        else if (val === "negative") pointInfoNote.textContent = "Photographic negative s = 255 − r inverts cortical brightness so dark hairline cracks pop visually.";
        else if (val === "he") pointInfoNote.textContent = "Global Histogram Equalization redistributes pixel intensities uniformly across [0, 255].";
      }
    }
  }

  enhCards.forEach(card => {
    card.addEventListener("click", () => {
      const op = card.getAttribute("data-op");
      spatialOp.value = op;
      syncSpatialSubpanels(op);
    });
  });

  spatialOp.addEventListener("change", () => {
    syncSpatialSubpanels(spatialOp.value);
  });

  function renderCleaningAudit(report) {
    if (!cleaningAuditCard || !report) return;
    cleaningStageBadge.textContent = `${report.stage_count || report.stages_applied.length} Stages Applied`;
    cleaningAuditGrid.innerHTML = `
      <div class="audit-kpi"><span class="audit-kpi-label">Dimensions (Before → After)</span><span class="audit-kpi-val">${report.original_shape} → ${report.cleaned_shape}</span></div>
      <div class="audit-kpi"><span class="audit-kpi-label">Borders Trimmed</span><span class="audit-kpi-val">${report.borders_cropped_px} px</span></div>
      <div class="audit-kpi"><span class="audit-kpi-label">Outliers Clipped</span><span class="audit-kpi-val">${report.outlier_values_clipped}</span></div>
      <div class="audit-kpi"><span class="audit-kpi-label">Speckles Repaired</span><span class="audit-kpi-val">${report.speckles_repaired}</span></div>
      <div class="audit-kpi"><span class="audit-kpi-label">Dynamic Range</span><span class="audit-kpi-val">${report.dynamic_range_before} → ${report.dynamic_range_after}</span></div>
    `;
    cleaningStagesList.innerHTML = (report.stages_applied || []).map(st => `<li>${st}</li>`).join("");
    cleaningAuditCard.classList.remove("hidden");
  }

  async function executeDataCleaning(switchToEnhanceAfter = false) {
    if (!currentImageBase64) return alert("Please select or upload an image first.");
    hideExtraGalleries();

    const params = {
      trim_dark_borders: document.getElementById("cleanTrimBorders")?.checked ?? true,
      clip_outliers: document.getElementById("cleanClipOutliers")?.checked ?? true,
      remove_speckles: document.getElementById("cleanRemoveSpeckles")?.checked ?? true,
      standardize_grayscale: document.getElementById("cleanGrayscale")?.checked ?? false,
      normalize_range: document.getElementById("cleanNormalize")?.checked ?? true,
      denoise_method: document.getElementById("cleanDenoiseSelect")?.value ?? "bilateral"
    };

    try {
      let data;
      if (backendOnline) {
        const res = await fetch("/api/process/clean", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentImageBase64, params })
        });
        data = await res.json();
        if (data.error) throw new Error(data.error);
      } else {
        data = await runCanvasDataCleaning(currentImageBase64, params);
      }

      setImageState(currentImageBase64, data.cleaned_image, data.metadata, `Cleaned (${params.denoise_method})`, data.latency_ms);
      opBadge.textContent = `Cleaned (${data.cleaning_report.stage_count} stages)`;
      renderCleaningAudit(data.cleaning_report);

      if (switchToEnhanceAfter) {
        currentImageBase64 = data.cleaned_image;
        if (useChainedInput) useChainedInput.checked = true;
        activateTab("tab-spatial");
      }
    } catch (err) {
      alert("Data cleaning process failed: " + err);
    }
  }

  if (runCleaningBtn) runCleaningBtn.addEventListener("click", () => executeDataCleaning(false));
  if (chainCleanToEnhanceBtn) chainCleanToEnhanceBtn.addEventListener("click", () => executeDataCleaning(true));

  if (promoteOutputBtn) {
    promoteOutputBtn.addEventListener("click", () => {
      if (!currentProcessedBase64) return;
      currentImageBase64 = currentProcessedBase64;
      imgBefore.src = currentProcessedBase64;
      setSliderPosition(50);
      opBadge.textContent = "Locked Output as Input";
    });
  }

  if (downloadOutputBtn) {
    downloadOutputBtn.addEventListener("click", () => {
      if (!currentProcessedBase64) return alert("No processed image to download yet.");
      const a = document.createElement("a");
      a.href = currentProcessedBase64;
      a.download = `orthoscan_${Date.now()}.png`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    });
  }

  if (resetOriginalBtn) {
    resetOriginalBtn.addEventListener("click", () => {
      if (!originalRawBase64) return;
      if (useChainedInput) useChainedInput.checked = false;
      setImageState(originalRawBase64, originalRawBase64, originalRawMeta, originalFilename, 0.0);
      opBadge.textContent = `Original (${originalFilename})`;
      hideExtraGalleries();
    });
  }

  applySpatialBtn.addEventListener("click", async () => {
    if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
    hideExtraGalleries();

    const sourceB64 = (useChainedInput && useChainedInput.checked && currentProcessedBase64)
      ? currentProcessedBase64
      : currentImageBase64;

    const op = spatialOp.value;
    const params = {};

    if (op === "clahe") {
      params.clip_limit = parseFloat(document.getElementById("claheClip").value);
      params.grid_size = parseInt(document.getElementById("claheGrid").value);
    } else if (op === "contrast_stretch") {
      params.low_percentile = parseFloat(document.getElementById("stretchLow").value);
      params.high_percentile = parseFloat(document.getElementById("stretchHigh").value);
    } else if (op === "gamma") {
      params.gamma = parseFloat(document.getElementById("gammaInput").value);
    } else if (op === "contrast_brightness") {
      params.alpha = parseFloat(document.getElementById("alphaInput").value);
      params.beta = parseFloat(document.getElementById("betaInput").value);
    } else if (op === "filter") {
      params.filter_type = document.getElementById("filterTypeSelect").value;
      const k = parseInt(document.getElementById("bfD").value);
      params.kernel_size = k;
      params.d = k;
      params.sigma = 1.5;
      params.sigma_color = parseFloat(document.getElementById("bfSc").value);
      params.sigma_space = parseFloat(document.getElementById("bfSc").value);
    } else if (op === "unsharp") {
      params.kernel_size = 5;
      params.amount = parseFloat(document.getElementById("unsharpAmt").value);
      params.threshold = parseInt(document.getElementById("unsharpThresh").value);
    } else if (op === "laplacian") {
      params.alpha = parseFloat(document.getElementById("lapAlpha").value);
      params.kernel_size = 3;
    }

    try {
      let data;
      if (backendOnline) {
        const res = await fetch("/api/process/spatial", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: sourceB64, operation: op, params })
        });
        data = await res.json();
        if (data.error) throw new Error(data.error);
      } else {
        data = await runCanvasSpatialEnhancement(sourceB64, op, params);
      }

      const labelMap = {
        clahe: `CLAHE (clip=${params.clip_limit})`,
        he: "Global Histogram Eq",
        contrast_stretch: `Contrast Stretch [P${params.low_percentile}-P${params.high_percentile}]`,
        gamma: `Power-Law Gamma (γ=${params.gamma})`,
        log: "Log Transform",
        negative: "Image Negative",
        contrast_brightness: `Linear (α=${params.alpha}, β=${params.beta})`,
        filter: `Denoise (${params.filter_type})`,
        unsharp: `Unsharp / High-Boost (${params.amount}x)`,
        laplacian: `Laplacian Sharpen (α=${params.alpha})`
      };
      const label = labelMap[op] || op;
      setImageState(sourceB64, data.processed_image, data.metadata, label, data.latency_ms);
      opBadge.textContent = label;
    } catch (err) {
      alert("Enhancement operation failed: " + err);
    }
  });

  // ---------------------------------------------------------------------------
  // 7B. WEEK 03 FREQUENCY & WAVELETS LAB CONTROLS
  // ---------------------------------------------------------------------------
  if (freqOp) {
    freqOp.addEventListener("change", () => {
      const m = freqOp.value;
      freqFilterParams.classList.toggle("hidden", m === "wavelet");
      if (freqTypeGroup) freqTypeGroup.classList.toggle("hidden", m !== "filter");
      if (freqPassGroup) freqPassGroup.classList.toggle("hidden", m !== "filter");
    });
  }

  if (applyFreqBtn) {
    applyFreqBtn.addEventListener("click", async () => {
      if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
      hideExtraGalleries();

      const mode = freqOp.value;
      const cutoff = parseFloat(document.getElementById("cutoffInput").value);
      const filterType = document.getElementById("filterType").value;
      const passType = document.getElementById("passType").value;

      try {
        const res = await fetch("/api/process/frequency", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image: currentImageBase64,
            operation: mode,
            params: { filter_type: filterType, pass_type: passType, cutoff, order: 2 }
          })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        if (mode === "filter") {
          setImageState(currentImageBase64, data.reconstructed_image, data.metadata, `2D-FFT (${filterType} ${passType})`, data.latency_ms);
          opBadge.textContent = `${filterType.toUpperCase()} ${passType.toUpperCase()}-PASS (D₀=${cutoff})`;
          document.getElementById("pipeOrig").src = data.orig_spatial;
          document.getElementById("pipeInputSpec").src = data.input_spectrum;
          document.getElementById("pipeFilterMask").src = data.filter_mask;
          document.getElementById("pipeOutputSpec").src = data.output_spectrum;
          document.getElementById("pipeRecon").src = data.reconstructed_image;
          freqGalleryBadge.textContent = `${filterType.toUpperCase()} ${passType.toUpperCase()} (D₀=${cutoff})`;
          freqGallery.classList.remove("hidden");
        } else if (mode === "ringing") {
          const gImg = data.ringing_results.gaussian.image;
          setImageState(currentImageBase64, gImg, data.metadata, `Gibbs Ringing (D₀=${cutoff})`, data.latency_ms);
          opBadge.textContent = `Gibbs Ringing Comparison (D₀=${cutoff})`;
          ringingBadge.textContent = `Cutoff D₀ = ${cutoff} px`;
          ringingGrid.innerHTML = "";
          for (const fkey of ["ideal", "butterworth", "gaussian"]) {
            const info = data.ringing_results[fkey];
            const card = document.createElement("div");
            card.className = "channel-card";
            card.innerHTML = `
              <img src="${info.image}" alt="${fkey}">
              <span><strong>${fkey.toUpperCase()}</strong><br>MSE: ${info.mse} | PSNR: ${info.psnr} dB | SSIM: ${info.ssim}<br><small style="color:var(--text-muted)">${info.assessment}</small></span>
            `;
            ringingGrid.appendChild(card);
          }
          ringingGallery.classList.remove("hidden");
        } else if (mode === "wavelet") {
          setImageState(currentImageBase64, data.wavelet_composite, data.metadata, "2D Haar DWT", data.latency_ms);
          opBadge.textContent = `2D Haar Wavelet (LL=${data.energy_approximation_pct}%)`;
          waveletEnergyBadge.textContent = `LL: ${data.energy_approximation_pct}% | Details (LH+HL+HH): ${data.energy_details_pct}%`;
          waveletGrid.innerHTML = "";
          const labels = {
            LL: "LL (Approximation Structure)",
            LH: "LH (Horizontal Bone Edges)",
            HL: "HL (Vertical Bone Edges)",
            HH: "HH (Diagonal Fracture / Texture)"
          };
          for (const sb of ["LL", "LH", "HL", "HH"]) {
            const card = document.createElement("div");
            card.className = "channel-card";
            card.innerHTML = `<img src="${data.subbands[sb]}" alt="${sb}"><span>${labels[sb]}</span>`;
            waveletGrid.appendChild(card);
          }
          waveletGallery.classList.remove("hidden");
        }
      } catch (err) {
        alert("Frequency operation failed: " + err);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 7C. WEEK 04 SEGMENTATION & MORPHOLOGY LAB CONTROLS
  // ---------------------------------------------------------------------------
  const segMethod = document.getElementById("segMethod");
  const segParamsManual = document.getElementById("seg-params-manual");
  const segParamsCanny = document.getElementById("seg-params-canny");
  const segParamsMorph = document.getElementById("seg-params-morph");
  const segParamsWs = document.getElementById("seg-params-watershed");
  const applySegBtn = document.getElementById("applySegBtn");

  setupSliderSync("segThresh", "segThreshVal");
  setupSliderSync("cannyLow", "cannyLowVal");
  setupSliderSync("cannyHigh", "cannyHighVal");
  setupSliderSync("wsRatio", "wsRatioVal");
  const morphKSlider = document.getElementById("morphK");
  const morphKVal = document.getElementById("morphKVal");
  if (morphKSlider && morphKVal) {
    morphKSlider.addEventListener("input", () => {
      morphKVal.textContent = `${morphKSlider.value}x${morphKSlider.value}`;
    });
  }

  if (segMethod) {
    segMethod.addEventListener("change", () => {
      const m = segMethod.value;
      if (segParamsManual) segParamsManual.classList.toggle("hidden", m !== "manual");
      if (segParamsCanny) segParamsCanny.classList.toggle("hidden", m !== "canny");
      if (segParamsMorph) segParamsMorph.classList.toggle("hidden", m !== "morphology");
      if (segParamsWs) segParamsWs.classList.toggle("hidden", m !== "watershed");
    });
  }

  if (applySegBtn) {
    applySegBtn.addEventListener("click", async () => {
      if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
      hideExtraGalleries();

      const method = segMethod.value;
      const params = {};
      if (method === "manual") {
        params.threshold = parseInt(document.getElementById("segThresh").value);
      } else if (method === "canny") {
        params.t_low = parseInt(document.getElementById("cannyLow").value);
        params.t_high = parseInt(document.getElementById("cannyHigh").value);
      } else if (method === "morphology") {
        params.morph_op = document.getElementById("morphOpSelect").value;
        params.shape = document.getElementById("morphShapeSelect").value;
        params.kernel_size = parseInt(document.getElementById("morphK").value);
      } else if (method === "watershed") {
        params.dist_ratio = parseFloat(document.getElementById("wsRatio").value);
        params.kernel_size = 3;
      }

      try {
        const res = await fetch("/api/process/segmentation", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentImageBase64, method, params })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        setImageState(currentImageBase64, data.segmented_image, data.metadata, data.threshold_info, data.latency_ms);
        opBadge.textContent = data.threshold_info;
      } catch (err) {
        alert("Segmentation operation failed: " + err);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 7D. WEEK 05 FEATURE EXTRACTION & INTELLIGENT ANALYTICS
  // ---------------------------------------------------------------------------
  const runFeaturesBtn = document.getElementById("runFeaturesBtn");
  const runAnalyticsBtn = document.getElementById("runAnalyticsBtn");
  const runEvalBtn = document.getElementById("runEvalBtn");

  if (runFeaturesBtn) {
    runFeaturesBtn.addEventListener("click", async () => {
      if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
      hideExtraGalleries();
      try {
        const res = await fetch("/api/process/features", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentImageBase64 })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        const mergedMeta = { ...currentMetadata, ...data.features, ...data.no_reference_metrics };
        setImageState(currentImageBase64, currentImageBase64, mergedMeta, "Feature Vector Extracted", data.latency_ms);
        opBadge.textContent = `${Object.keys(data.features).length} Features Extracted`;
      } catch (err) {
        alert("Feature extraction failed: " + err);
      }
    });
  }

  if (runAnalyticsBtn) {
    runAnalyticsBtn.addEventListener("click", async () => {
      if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
      hideExtraGalleries();
      try {
        const res = await fetch("/api/process/analytics", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentImageBase64 })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        hudLatency.textContent = `${data.latency_ms} ms`;
        opBadge.textContent = `AI Quality: ${data.quality_prediction.predicted_label}`;
        analyticsBadge.textContent = `Score: ${data.quality_score.quality_score_100}/100`;

        const qProbs = Object.entries(data.quality_prediction.probabilities_pct)
          .map(([k, v]) => `${k}: ${v}%`).join("<br>");
        const fProbs = Object.entries(data.fracture_prediction.probabilities_pct)
          .map(([k, v]) => `${k}: ${v}%`).join("<br>");

        analyticsGrid.innerHTML = `
          <div class="channel-card" style="align-items:flex-start; text-align:left; padding:1rem;">
            <strong style="color:#34d399;">Radiograph Quality Score: ${data.quality_score.quality_score_100} / 100</strong>
            <span style="text-align:left; margin-top:6px;">
              Contrast: ${data.quality_score.contrast_component}/100<br>
              Sharpness: ${data.quality_score.sharpness_component}/100<br>
              Entropy: ${data.quality_score.entropy_component}/100
            </span>
          </div>
          <div class="channel-card" style="align-items:flex-start; text-align:left; padding:1rem;">
            <strong style="color:#60a5fa;">Quality Condition: ${data.quality_prediction.predicted_label}</strong>
            <span style="text-align:left; margin-top:6px;">${qProbs}<br><small>Test Acc: ${(data.quality_model_metrics.accuracy * 100).toFixed(2)}%</small></span>
          </div>
          <div class="channel-card" style="align-items:flex-start; text-align:left; padding:1rem;">
            <strong style="color:#fbbf24;">Screening Baseline: ${data.fracture_prediction.predicted_label}</strong>
            <span style="text-align:left; margin-top:6px;">${fProbs}<br><small>Note: Domain-shift caveat documented in final report.</small></span>
          </div>
        `;
        analyticsSummaryCard.classList.remove("hidden");
      } catch (err) {
        alert("Intelligent analytics failed: " + err);
      }
    });
  }

  if (runEvalBtn) {
    runEvalBtn.addEventListener("click", async () => {
      if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
      hideExtraGalleries();
      try {
        const res = await fetch("/api/process/evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: currentImageBase64 })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        hudLatency.textContent = `${data.latency_ms} ms`;
        opBadge.textContent = "Pipeline Profiled";

        let rows = "";
        let totalMs = 0;
        for (const s of data.pipeline_stages) {
          totalMs += s["Latency (ms)"];
          rows += `
            <tr>
              <td><strong>${s["Stage"]}</strong></td>
              <td>${s["Week"]}</td>
              <td>${s["Latency (ms)"]} ms</td>
              <td style="color: var(--text-muted);">${s["Output Shape"]}</td>
            </tr>
          `;
        }
        evalTableBody.innerHTML = rows;
        evalTotalBadge.textContent = `11 Stages | Total: ${totalMs.toFixed(2)} ms`;
        evalBenchCard.classList.remove("hidden");
      } catch (err) {
        alert("Pipeline evaluation failed: " + err);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 8. HISTOGRAM DRAWING
  // ---------------------------------------------------------------------------
  function drawHistogramFromImage(base64Src) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const offCanvas = document.createElement("canvas");
      offCanvas.width = img.width;
      offCanvas.height = img.height;
      const offCtx = offCanvas.getContext("2d");
      offCtx.drawImage(img, 0, 0);

      const imgData = offCtx.getImageData(0, 0, img.width, img.height).data;
      const hist = new Uint32Array(256);

      for (let i = 0; i < imgData.length; i += 4) {
        const y = Math.round(0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2]);
        hist[y]++;
      }

      let maxCount = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > maxCount) maxCount = hist[i];
      }

      ctx.clearRect(0, 0, histCanvas.width, histCanvas.height);
      const w = histCanvas.width;
      const h = histCanvas.height;
      const barW = w / 256;

      ctx.fillStyle = "#3b82f6";
      for (let i = 0; i < 256; i++) {
        const barH = maxCount > 0 ? (hist[i] / maxCount) * (h - 20) : 0;
        ctx.fillRect(i * barW, h - barH - 10, Math.max(1, barW), barH);
      }

      ctx.fillStyle = "#64748b";
      ctx.font = "10px Inter";
      ctx.fillText("0 (Dark Bg)", 5, h - 2);
      ctx.fillText("128", w / 2 - 10, h - 2);
      ctx.fillText("255 (Dense Bone)", w - 82, h - 2);
    };
    img.src = base64Src;
  }

  // ---------------------------------------------------------------------------
  // 9. CLIENT-SIDE BROWSER CANVAS ENGINE (FOR VERCEL / STATIC EDGE FALLBACK)
  // ---------------------------------------------------------------------------
  function _loadPixels(b64) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = img.width;
        c.height = img.height;
        const g = c.getContext("2d");
        g.drawImage(img, 0, 0);
        const im = g.getImageData(0, 0, c.width, c.height);
        resolve({ width: c.width, height: c.height, data: new Uint8ClampedArray(im.data) });
      };
      img.onerror = reject;
      img.src = b64;
    });
  }

  function _pixelsToDataUrl(data, width, height) {
    const c = document.createElement("canvas");
    c.width = width;
    c.height = height;
    const g = c.getContext("2d");
    const im = new ImageData(new Uint8ClampedArray(data), width, height);
    g.putImageData(im, 0, 0);
    return c.toDataURL("image/png");
  }

  function _toGray(data, width, height) {
    const gray = new Uint8Array(width * height);
    for (let i = 0, j = 0; i < data.length; i += 4, j++) {
      gray[j] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    }
    return gray;
  }

  function _computeImageStats(data, width, height, prevGray = null) {
    const gray = _toGray(data, width, height);
    const hist = new Uint32Array(256);
    let minV = 255, maxV = 0, sum = 0;
    for (let i = 0; i < gray.length; i++) {
      const v = gray[i];
      hist[v]++;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
      sum += v;
    }
    const n = gray.length;
    const mean = sum / Math.max(1, n);
    let varSum = 0, ent = 0;
    for (let i = 0; i < n; i++) varSum += (gray[i] - mean) ** 2;
    for (let b = 0; b < 256; b++) {
      if (hist[b] > 0) {
        const p = hist[b] / n;
        ent -= p * Math.log2(p);
      }
    }
    // Tenengrad focus metric (Sobel energy)
    let tenSum = 0;
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const tl = gray[(y - 1) * width + (x - 1)], tc = gray[(y - 1) * width + x], tr = gray[(y - 1) * width + (x + 1)];
        const ml = gray[y * width + (x - 1)], mr = gray[y * width + (x + 1)];
        const bl = gray[(y + 1) * width + (x - 1)], bc = gray[(y + 1) * width + x], br = gray[(y + 1) * width + (x + 1)];
        const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
        const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
        tenSum += gx * gx + gy * gy;
      }
    }
    const meta = {
      width,
      height,
      channels: 3,
      color_mode: "RGB (Browser)",
      dtype: "uint8",
      min_intensity: minV,
      max_intensity: maxV,
      aspect_ratio: Number((width / height).toFixed(3)),
      mean_intensity: Number(mean.toFixed(2)),
      std_intensity: Number(Math.sqrt(varSum / Math.max(1, n)).toFixed(2)),
      tenengrad_after: Number((tenSum / Math.max(1, (width - 2) * (height - 2))).toFixed(2)),
      entropy_after: Number(ent.toFixed(3))
    };
    if (prevGray && prevGray.length === gray.length) {
      let mseSum = 0, prevMean = 0;
      for (let i = 0; i < n; i++) {
        const d = prevGray[i] - gray[i];
        mseSum += d * d;
        prevMean += prevGray[i];
      }
      const mse = mseSum / Math.max(1, n);
      const psnr = mse <= 1e-8 ? "Infinity" : Number((10 * Math.log10((255 * 255) / mse)).toFixed(2));
      prevMean /= Math.max(1, n);
      let v1 = 0, v2 = 0, cov = 0;
      for (let i = 0; i < n; i++) {
        const a = prevGray[i] - prevMean;
        const b = gray[i] - mean;
        v1 += a * a; v2 += b * b; cov += a * b;
      }
      v1 /= n; v2 /= n; cov /= n;
      const c1 = (0.01 * 255) ** 2, c2 = (0.03 * 255) ** 2;
      const ssim = ((2 * prevMean * mean + c1) * (2 * cov + c2)) / ((prevMean ** 2 + mean ** 2 + c1) * (v1 + v2 + c2));
      meta.mse_to_input = Number(mse.toFixed(2));
      meta.psnr_to_input_db = psnr;
      meta.ssim_to_input = Number(ssim.toFixed(4));
    }
    return meta;
  }

  async function computeBrowserImageMetadata(b64, name) {
    const px = await _loadPixels(b64);
    const meta = _computeImageStats(px.data, px.width, px.height);
    meta.filename = name;
    return meta;
  }

  function loadStaticDemoXray() {
    const c = document.createElement("canvas");
    c.width = 360;
    c.height = 360;
    const g = c.getContext("2d");
    g.fillStyle = "#000";
    g.fillRect(0, 0, 360, 360);
    // Slight dark scanner frame + radiographic background
    const bg = g.createRadialGradient(180, 180, 30, 180, 180, 190);
    bg.addColorStop(0, "#3b4252");
    bg.addColorStop(1, "#0b0f17");
    g.fillStyle = bg;
    g.fillRect(16, 14, 328, 332);
    // Tibia & Fibula bone shafts with synthetic oblique fracture cleft
    g.fillStyle = "#cbd5e1";
    g.fillRect(142, 30, 44, 146);
    g.fillRect(148, 184, 44, 146);
    g.fillStyle = "#94a3b8";
    g.fillRect(202, 42, 18, 276);
    // Fracture gap line
    g.strokeStyle = "#1e293b";
    g.lineWidth = 4;
    g.beginPath();
    g.moveTo(138, 174);
    g.lineTo(192, 186);
    g.stroke();
    // Salt & pepper noise speckles for cleaning demonstration
    for (let i = 0; i < 160; i++) {
      g.fillStyle = i % 2 === 0 ? "#ffffff" : "#000000";
      const rx = 24 + ((i * 73) % 312);
      const ry = 24 + ((i * 137) % 312);
      g.fillRect(rx, ry, 2, 2);
    }
    const b64 = c.toDataURL("image/png");
    computeBrowserImageMetadata(b64, "demo_tibia_fibula_xray.png").then(meta => {
      originalRawBase64 = b64;
      originalRawMeta = meta;
      originalFilename = "demo_tibia_fibula_xray.png";
      setImageState(b64, b64, meta, "demo_tibia_fibula_xray.png");
      opBadge.textContent = "Demo Radiograph Ready";
    });
  }

  function _percentileBounds(arr, lowPct, highPct) {
    const hist = new Uint32Array(256);
    for (let i = 0; i < arr.length; i++) hist[arr[i]]++;
    const loTarget = (lowPct / 100) * arr.length;
    const hiTarget = (highPct / 100) * arr.length;
    let acc = 0, pLo = 0, pHi = 255;
    for (let b = 0; b < 256; b++) {
      acc += hist[b];
      if (acc >= loTarget && pLo === 0 && lowPct > 0) { pLo = b; break; }
    }
    acc = 0;
    for (let b = 0; b < 256; b++) {
      acc += hist[b];
      if (acc >= hiTarget) { pHi = b; break; }
    }
    return [pLo, Math.max(pLo + 1, pHi)];
  }

  function _medianFilterRGBA(data, w, h) {
    const out = new Uint8ClampedArray(data.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        for (let ch = 0; ch < 3; ch++) {
          const vals = [];
          for (let dy = -1; dy <= 1; dy++) {
            const yy = Math.min(h - 1, Math.max(0, y + dy));
            for (let dx = -1; dx <= 1; dx++) {
              const xx = Math.min(w - 1, Math.max(0, x + dx));
              vals.push(data[(yy * w + xx) * 4 + ch]);
            }
          }
          vals.sort((a, b) => a - b);
          out[idx + ch] = vals[4];
        }
        out[idx + 3] = 255;
      }
    }
    return out;
  }

  function _gaussianSmoothRGBA(data, w, h, radius = 1) {
    const out = new Uint8ClampedArray(data.length);
    const k = [1, 2, 1, 2, 4, 2, 1, 2, 1];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        for (let ch = 0; ch < 3; ch++) {
          let sum = 0, ki = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = Math.min(h - 1, Math.max(0, y + dy));
            for (let dx = -1; dx <= 1; dx++) {
              const xx = Math.min(w - 1, Math.max(0, x + dx));
              sum += data[(yy * w + xx) * 4 + ch] * k[ki++];
            }
          }
          out[idx + ch] = Math.round(sum / 16);
        }
        out[idx + 3] = 255;
      }
    }
    return out;
  }

  async function runCanvasDataCleaning(b64, params) {
    const t0 = performance.now();
    const px = await _loadPixels(b64);
    let { width: w, height: h, data } = px;
    const origShape = `${w}x${h}x3`;
    const prevGray = _toGray(data, w, h);
    let minBefore = 255, maxBefore = 0;
    for (let i = 0; i < prevGray.length; i++) {
      if (prevGray[i] < minBefore) minBefore = prevGray[i];
      if (prevGray[i] > maxBefore) maxBefore = prevGray[i];
    }

    const stages = [];
    let croppedPx = 0, clippedCount = 0, specklesCount = 0;

    if (params.standardize_grayscale) {
      for (let i = 0; i < data.length; i += 4) {
        const yv = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
        data[i] = data[i + 1] = data[i + 2] = yv;
      }
      stages.push("Standardized to Grayscale luminance");
    }

    if (params.trim_dark_borders) {
      let x0 = w, y0 = h, x1 = 0, y1 = 0;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = (y * w + x) * 4;
          const v = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
          if (v > 8) {
            if (x < x0) x0 = x; if (x > x1) x1 = x;
            if (y < y0) y0 = y; if (y > y1) y1 = y;
          }
        }
      }
      const nw = x1 - x0 + 1, nh = y1 - y0 + 1;
      if (nw >= Math.max(16, w * 0.4) && nh >= Math.max(16, h * 0.4) && (nw < w || nh < h)) {
        const cropped = new Uint8ClampedArray(nw * nh * 4);
        for (let y = 0; y < nh; y++) {
          for (let x = 0; x < nw; x++) {
            const sIdx = ((y0 + y) * w + (x0 + x)) * 4;
            const dIdx = (y * nw + x) * 4;
            cropped[dIdx] = data[sIdx]; cropped[dIdx + 1] = data[sIdx + 1];
            cropped[dIdx + 2] = data[sIdx + 2]; cropped[dIdx + 3] = 255;
          }
        }
        croppedPx = (w - nw) + (h - nh);
        data = cropped; w = nw; h = nh;
        stages.push(`Trimmed dark scanner borders (${croppedPx} px removed)`);
      } else {
        stages.push("Border scan clean (0 empty border rows/cols)");
      }
    }

    if (params.clip_outliers) {
      const gCur = _toGray(data, w, h);
      const [pLo, pHi] = _percentileBounds(gCur, 1, 99);
      for (let i = 0; i < data.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) {
          if (data[i + ch] < pLo) { data[i + ch] = pLo; clippedCount++; }
          else if (data[i + ch] > pHi) { data[i + ch] = pHi; clippedCount++; }
        }
      }
      stages.push(`Clipped intensity outliers outside [1%, 99%] (${clippedCount} values)`);
    }

    if (params.remove_speckles) {
      const med = _medianFilterRGBA(data, w, h);
      for (let i = 0; i < data.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) {
          if (Math.abs(data[i + ch] - med[i + ch]) > 35) {
            data[i + ch] = med[i + ch];
            specklesCount++;
          }
        }
      }
      stages.push(`Salt-and-pepper despeckling (${specklesCount} spike values repaired)`);
    }

    if (params.denoise_method && params.denoise_method !== "none") {
      data = params.denoise_method === "median"
        ? _medianFilterRGBA(data, w, h)
        : _gaussianSmoothRGBA(data, w, h);
      stages.push(`Applied ${params.denoise_method.toUpperCase()} noise reduction`);
    }

    if (params.normalize_range) {
      let lo = 255, hi = 0;
      for (let i = 0; i < data.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) {
          if (data[i + ch] < lo) lo = data[i + ch];
          if (data[i + ch] > hi) hi = data[i + ch];
        }
      }
      if (hi > lo) {
        const scale = 255 / (hi - lo);
        for (let i = 0; i < data.length; i += 4) {
          for (let ch = 0; ch < 3; ch++) data[i + ch] = Math.round((data[i + ch] - lo) * scale);
        }
      }
      stages.push("Normalized dynamic range to [0, 255]");
    }

    const outB64 = _pixelsToDataUrl(data, w, h);
    const meta = _computeImageStats(data, w, h, w * h === prevGray.length ? prevGray : null);
    return {
      cleaned_image: outB64,
      metadata: meta,
      latency_ms: Number((performance.now() - t0).toFixed(2)),
      cleaning_report: {
        original_shape: origShape,
        cleaned_shape: `${w}x${h}x3`,
        borders_cropped_px: croppedPx,
        outlier_values_clipped: clippedCount,
        speckles_repaired: specklesCount,
        denoise_method: params.denoise_method,
        dynamic_range_before: `[${minBefore}, ${maxBefore}]`,
        dynamic_range_after: `[${meta.min_intensity}, ${meta.max_intensity}]`,
        stages_applied: stages,
        stage_count: stages.length
      }
    };
  }

  async function runCanvasSpatialEnhancement(b64, op, params) {
    const t0 = performance.now();
    const px = await _loadPixels(b64);
    const { width: w, height: h, data } = px;
    const prevGray = _toGray(data, w, h);
    let out = new Uint8ClampedArray(data);

    if (op === "negative") {
      for (let i = 0; i < out.length; i += 4) {
        out[i] = 255 - out[i]; out[i + 1] = 255 - out[i + 1]; out[i + 2] = 255 - out[i + 2];
      }
    } else if (op === "log") {
      const c = 255 / Math.log(1 + 255);
      for (let i = 0; i < out.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) out[i + ch] = Math.min(255, Math.round(c * Math.log(1 + out[i + ch])));
      }
    } else if (op === "gamma") {
      const gam = params.gamma || 1.0;
      const lut = new Uint8Array(256);
      for (let v = 0; v < 256; v++) lut[v] = Math.min(255, Math.round(((v / 255) ** gam) * 255));
      for (let i = 0; i < out.length; i += 4) {
        out[i] = lut[out[i]]; out[i + 1] = lut[out[i + 1]]; out[i + 2] = lut[out[i + 2]];
      }
    } else if (op === "contrast_brightness") {
      const a = params.alpha ?? 1.2, b = params.beta ?? 10;
      for (let i = 0; i < out.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) out[i + ch] = Math.max(0, Math.min(255, Math.round(a * out[i + ch] + b)));
      }
    } else if (op === "contrast_stretch") {
      const [pLo, pHi] = _percentileBounds(prevGray, params.low_percentile ?? 2, params.high_percentile ?? 98);
      const scale = 255 / Math.max(1, pHi - pLo);
      for (let i = 0; i < out.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) out[i + ch] = Math.max(0, Math.min(255, Math.round((out[i + ch] - pLo) * scale)));
      }
    } else if (op === "he" || op === "clahe") {
      const hist = new Uint32Array(256);
      for (let i = 0; i < prevGray.length; i++) hist[prevGray[i]]++;
      if (op === "clahe") {
        const clipThreshold = Math.max(1, Math.round((params.clip_limit || 2.5) * (prevGray.length / 256)));
        let excess = 0;
        for (let b = 0; b < 256; b++) {
          if (hist[b] > clipThreshold) { excess += hist[b] - clipThreshold; hist[b] = clipThreshold; }
        }
        const addPerBin = excess / 256;
        for (let b = 0; b < 256; b++) hist[b] += addPerBin;
      }
      const cdf = new Float64Array(256);
      cdf[0] = hist[0];
      for (let b = 1; b < 256; b++) cdf[b] = cdf[b - 1] + hist[b];
      const cdfMin = cdf.find(v => v > 0) || 0;
      const denom = Math.max(1, cdf[255] - cdfMin);
      const lut = new Uint8Array(256);
      for (let b = 0; b < 256; b++) lut[b] = Math.max(0, Math.min(255, Math.round(((cdf[b] - cdfMin) / denom) * 255)));
      for (let i = 0, p = 0; i < out.length; i += 4, p++) {
        const ratio = prevGray[p] > 0 ? lut[prevGray[p]] / prevGray[p] : 1;
        out[i] = Math.min(255, Math.round(out[i] * ratio));
        out[i + 1] = Math.min(255, Math.round(out[i + 1] * ratio));
        out[i + 2] = Math.min(255, Math.round(out[i + 2] * ratio));
      }
    } else if (op === "filter") {
      out = params.filter_type === "median" ? _medianFilterRGBA(out, w, h) : _gaussianSmoothRGBA(out, w, h);
    } else if (op === "unsharp") {
      const blur = _gaussianSmoothRGBA(out, w, h);
      const amt = params.amount || 1.8;
      const thr = params.threshold || 0;
      for (let i = 0; i < out.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) {
          const diff = out[i + ch] - blur[i + ch];
          out[i + ch] = Math.abs(diff) >= thr ? Math.max(0, Math.min(255, Math.round(out[i + ch] + amt * diff))) : out[i + ch];
        }
      }
    } else if (op === "laplacian") {
      const alpha = params.alpha || 0.4;
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const idx = (y * w + x) * 4;
          for (let ch = 0; ch < 3; ch++) {
            const center = data[idx + ch];
            const lap = data[((y - 1) * w + x) * 4 + ch] + data[((y + 1) * w + x) * 4 + ch]
              + data[(y * w + (x - 1)) * 4 + ch] + data[(y * w + (x + 1)) * 4 + ch] - 4 * center;
            out[idx + ch] = Math.max(0, Math.min(255, Math.round(center - alpha * lap)));
          }
        }
      }
    }

    const outB64 = _pixelsToDataUrl(out, w, h);
    const meta = _computeImageStats(out, w, h, prevGray);
    return {
      processed_image: outB64,
      metadata: meta,
      latency_ms: Number((performance.now() - t0).toFixed(2))
    };
  }

  // Initial Boot
  loadDatasetInventory();
});
