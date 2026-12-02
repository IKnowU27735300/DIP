/**
 * OrthoScan AI — Week 01 Interactive Frontend Logic.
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
  const hudRange = document.getElementById("hudRange");
  const hudLatency = document.getElementById("hudLatency");

  // Tabs & Views
  const tabBtns = document.querySelectorAll(".tab-btn");
  const datasetControls = document.getElementById("datasetControls");
  const ingestionControls = document.getElementById("ingestionControls");
  const prepControls = document.getElementById("prepControls");
  const lockedControls = document.getElementById("lockedControls");

  const activeWeekView = document.getElementById("activeWeekView");
  const lockedWeeksView = document.getElementById("lockedWeeksView");
  const channelDecompSection = document.getElementById("channelDecompSection");
  const channelsGrid = document.getElementById("channelsGrid");
  const metaTableBody = document.getElementById("metaTableBody");

  // Preprocessing Form Controls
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

    // Populate Jump Dropdown (all items in selected class)
    specimenDropdown.innerHTML = "";
    filtered.forEach(file => {
      const opt = document.createElement("option");
      opt.value = file.relative_path;
      opt.textContent = `${file.relative_path} (${file.size_kb} KB)`;
      specimenDropdown.appendChild(opt);
    });

    // Populate Quick Sample Chips (first 8 representative radiographs)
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
      channelDecompSection.classList.add("hidden");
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

    // Reset split slider to 50%
    setSliderPosition(50);

    // Update HUD
    hudName.textContent = filename.length > 22 ? filename.substring(0, 20) + "..." : filename;
    hudRes.textContent = `${meta.width} x ${meta.height} px`;
    hudChannels.textContent = `${meta.channels} (${meta.color_mode || "Raw"})`;
    hudRange.textContent = `[${Math.round(meta.min_intensity)}, ${Math.round(meta.max_intensity)}]`;
    hudLatency.textContent = `${latency} ms`;

    // Draw Histogram
    drawHistogramFromImage(procB64);

    // Update Metadata Table
    renderMetadataTable(meta);
  }

  function renderMetadataTable(meta) {
    const academicNotes = {
      filename: "Source file identifier in Tibia & Fibula dataset or user upload",
      format: "Raster encoding format validated against allowed extensions",
      width: "Horizontal spatial dimension (number of columns M)",
      height: "Vertical spatial dimension (number of rows N)",
      channels: "Spectral band depth (1 = Grayscale radiograph, 3 = RGB-encoded PNG)",
      color_mode: "Color model representation in memory",
      dtype: "Numerical data type representation per pixel (typically uint8)",
      min_intensity: "Lower dynamic range boundary (0 represents dark X-ray background)",
      max_intensity: "Upper dynamic range boundary (255 represents dense cortical bone)",
      aspect_ratio: "Proportional aspect ratio (Width / Height)",
      memory_size_kb: "Raw uncompressed memory array footprint in memory",
      mean_intensity: "First statistical moment: overall radiograph exposure level",
      std_intensity: "Second central moment: global bone-to-tissue contrast spread"
    };

    let rowsHtml = "";
    for (const [key, val] of Object.entries(meta)) {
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
  // 4. TAB SWITCHING (WEEK 01 ONLY)
  // ---------------------------------------------------------------------------
  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      tabBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      const tabId = btn.getAttribute("data-tab");

      datasetControls.classList.add("hidden");
      ingestionControls.classList.add("hidden");
      prepControls.classList.add("hidden");
      lockedControls.classList.add("hidden");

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
      } else if (tabId === "tab-locked") {
        lockedControls.classList.remove("hidden");
        activeWeekView.classList.add("hidden");
        lockedWeeksView.classList.remove("hidden");
      }
    });
  });

  // ---------------------------------------------------------------------------
  // 5. FILE UPLOAD & VALIDATION (TOPIC 1)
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
      alert("File exceeds 50MB size limit. Please choose a smaller image.");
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
  // 6. PREPROCESSING CONTROLS (TOPIC 2)
  // ---------------------------------------------------------------------------
  prepMode.addEventListener("change", () => {
    const val = prepMode.value;
    panelColorspace.classList.toggle("hidden", val !== "colorspace");
    panelResize.classList.toggle("hidden", val !== "resize");
    panelNormalize.classList.toggle("hidden", val !== "normalize");
  });

  targetColorSpace.addEventListener("change", () => {
    const s = targetColorSpace.value;
    if (s === "GRAY") {
      formulaExplanation.textContent = "Luminance Y = 0.299*R + 0.587*G + 0.114*B (ITU-R BT.601)";
    } else if (s === "HSV") {
      formulaExplanation.textContent = "H: Hue [0°-360°], S: Saturation purity [0-1], V: Brightness Value";
    } else if (s === "LAB") {
      formulaExplanation.textContent = "CIE L*: Lightness [0-100], a*: Green-to-Red axis, b*: Blue-to-Yellow axis";
    } else if (s === "YCRCB") {
      formulaExplanation.textContent = "Y: Luma, Cr: Red Chroma Difference, Cb: Blue Chroma Difference";
    } else {
      formulaExplanation.textContent = "Standard 3-band additive Red-Green-Blue color model";
    }
  });

  resizeScale.addEventListener("change", () => {
    const isCustom = resizeScale.value === "custom";
    customResizeInputs.classList.toggle("hidden", !isCustom);
  });

  targetW.addEventListener("input", () => targetWVal.textContent = targetW.value + " px");
  targetH.addEventListener("input", () => targetHVal.textContent = targetH.value + " px");

  applyPrepBtn.addEventListener("click", async () => {
    if (!currentImageBase64) return alert("Please select or upload an X-ray image first.");

    const mode = prepMode.value;

    if (mode === "colorspace") {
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
            card.innerHTML = `
              <img src="${chB64}" alt="${chName}">
              <span>${chName}</span>
            `;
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
      let w = 256;
      let h = 256;

      if (resizeScale.value === "custom") {
        w = parseInt(targetW.value);
        h = parseInt(targetH.value);
      } else {
        const factor = parseFloat(resizeScale.value);
        w = Math.max(16, Math.round(currentMetadata.width * factor));
        h = Math.max(16, Math.round(currentMetadata.height * factor));
      }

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
  // 7. HISTOGRAM DRAWING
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
