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
  let currentImageBase64 = null;
  let currentProcessedBase64 = null;
  let currentMetadata = null;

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
    if (analyticsSummaryCard) analyticsSummaryCard.classList.add("hidden");
    if (evalBenchCard) evalBenchCard.classList.add("hidden");
  }

  // Histogram Canvas
  const histCanvas = document.getElementById("histCanvas");
  const ctx = histCanvas.getContext("2d");

  // ---------------------------------------------------------------------------
  // 1. INITIALIZATION & DATASET INVENTORY LOAD
  // ---------------------------------------------------------------------------
  async function loadDatasetInventory() {
    try {
      const res = await fetch("/api/dataset/inventory");
      const data = await res.json();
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
      console.error("Failed to load inventory:", err);
      specimenList.innerHTML = `<span class="picker-label">Error loading dataset</span>`;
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
    imgAfterWrapper.style.width = `${clamped}%`;
    sliderHandle.style.left = `${clamped}%`;
  }

  function handleSliderMove(e) {
    if (!isDragging) return;
    const rect = comparisonWrapper.getBoundingClientRect();
    const x = (e.clientX || (e.touches && e.touches[0].clientX)) - rect.left;
    const percentage = (x / rect.width) * 100;
    setSliderPosition(percentage);
  }

  sliderHandle.addEventListener("mousedown", () => isDragging = true);
  window.addEventListener("mouseup", () => isDragging = false);
  window.addEventListener("mousemove", handleSliderMove);

  sliderHandle.addEventListener("touchstart", () => isDragging = true);
  window.addEventListener("touchend", () => isDragging = false);
  window.addEventListener("touchmove", handleSliderMove);

  // ---------------------------------------------------------------------------
  // 4. TAB SWITCHING (COMPLETE SYSTEM W1-W7)
  // ---------------------------------------------------------------------------
  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      tabBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      const tabId = btn.getAttribute("data-tab");

      datasetControls.classList.add("hidden");
      ingestionControls.classList.add("hidden");
      prepControls.classList.add("hidden");
      spatialControls.classList.add("hidden");
      freqControls.classList.add("hidden");
      if (segControls) segControls.classList.add("hidden");
      if (featuresControls) featuresControls.classList.add("hidden");
      if (evalControls) evalControls.classList.add("hidden");

      if (tabId === "tab-dataset") {
        datasetControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.add("hidden");
      } else if (tabId === "tab-ingestion") {
        ingestionControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.add("hidden");
      } else if (tabId === "tab-preprocessing") {
        prepControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.add("hidden");
      } else if (tabId === "tab-spatial") {
        spatialControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.add("hidden");
      } else if (tabId === "tab-frequency") {
        freqControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.add("hidden");
      } else if (tabId === "tab-segmentation") {
        if (segControls) segControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.add("hidden");
      } else if (tabId === "tab-features") {
        if (featuresControls) featuresControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.add("hidden");
      } else if (tabId === "tab-evaluation") {
        if (evalControls) evalControls.classList.remove("hidden");
        activeWeekView.classList.remove("hidden");
        lockedWeeksView.classList.remove("hidden");
      }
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
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      document.querySelectorAll("#specimenList .specimen-chip").forEach(c => c.classList.remove("active"));
      setImageState(data.image, data.image, data.metadata, data.filename);
      opBadge.textContent = "Ingested & Validated";
      channelDecompSection.classList.add("hidden");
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
  // 7. WEEK 02 SPATIAL ENHANCEMENT & FILTERING CONTROLS
  // ---------------------------------------------------------------------------
  spatialOp.addEventListener("change", () => {
    const val = spatialOp.value;
    spClahe.classList.toggle("hidden", val !== "clahe");
    spGamma.classList.toggle("hidden", val !== "gamma");
    spCb.classList.toggle("hidden", val !== "contrast_brightness");
    spFilter.classList.toggle("hidden", val !== "filter");
    spUnsharp.classList.toggle("hidden", val !== "unsharp");
    spLaplacian.classList.toggle("hidden", val !== "laplacian");
  });

  applySpatialBtn.addEventListener("click", async () => {
    if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");
    hideExtraGalleries();

    const op = spatialOp.value;
    const params = {};

    if (op === "clahe") {
      params.clip_limit = parseFloat(document.getElementById("claheClip").value);
      params.grid_size = parseInt(document.getElementById("claheGrid").value);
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
      const res = await fetch("/api/process/spatial", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: currentImageBase64, operation: op, params })
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);

      const labelMap = {
        clahe: `CLAHE (clip=${params.clip_limit})`,
        he: "Global Hist Eq",
        gamma: `Gamma (γ=${params.gamma})`,
        contrast_brightness: `Linear (α=${params.alpha}, β=${params.beta})`,
        filter: `Filter (${params.filter_type})`,
        unsharp: `Unsharp Mask (amt=${params.amount})`,
        laplacian: `Laplacian (α=${params.alpha})`
      };
      const label = labelMap[op] || op;
      setImageState(currentImageBase64, data.processed_image, data.metadata, label, data.latency_ms);
      opBadge.textContent = label;
    } catch (err) {
      alert("Spatial operation failed: " + err);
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

  // Initial Boot
  loadDatasetInventory();
});
