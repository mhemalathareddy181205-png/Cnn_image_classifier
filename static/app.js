const state = {
  appData: null,
  pollTimer: null,
  activeTab: "interactive",
};

const CATEGORY_EMOJI = {
  cats: "&#128049;",
  dogs: "&#128054;",
  flowers: "&#127800;",
};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => {
    el.hidden = true;
  }, 3600);
}

function getEmoji(name) {
  const key = (name || "").toLowerCase();
  if (CATEGORY_EMOJI[key]) return CATEGORY_EMOJI[key];
  if (key.includes("cat")) return CATEGORY_EMOJI.cats;
  if (key.includes("dog")) return CATEGORY_EMOJI.dogs;
  if (key.includes("flower")) return CATEGORY_EMOJI.flowers;
  return "&#127991;";
}

async function fetchState() {
  const res = await fetch("/api/state");
  if (!res.ok) throw new Error("Failed to load application state");
  const data = await res.json();
  state.appData = data;
  renderDataset(data);
  renderModelState(data);
  if (data.training && data.training.status === "running") {
    startTrainingPoller();
  }
}

function renderDataset(data) {
  const { dataset, zip_file } = data;
  document.getElementById("zipFileName").textContent = zip_file.name;
  document.getElementById("zipFileSize").textContent = `${zip_file.size_kb} KB`;
  document.getElementById("totalImagesCount").textContent = dataset.total_images;
  document.getElementById("numClassesCount").textContent = dataset.num_classes;

  const grid = document.getElementById("classCardsGrid");
  grid.innerHTML = "";

  dataset.classes.forEach((cls) => {
    const card = document.createElement("div");
    card.className = "class-card";
    const thumbsHtml = cls.samples
      .map(
        (relPath) =>
          `<img src="/dataset_image/${encodeURIComponent(relPath).replace(/%2F/g, "/")}" alt="${cls.name}" loading="lazy" />`
      )
      .join("");

    card.innerHTML = `
      <div class="class-card-head">
        <div class="class-title"><span>${getEmoji(cls.name)}</span> ${cls.name}</div>
        <span class="badge badge-cyan">${cls.count} images</span>
      </div>
      <div class="thumb-strip">${thumbsHtml}</div>
    `;
    grid.appendChild(card);
  });
}

function renderModelState(data) {
  const badge = document.getElementById("modelStatusBadge");
  const meta = data.metadata;

  if (!meta) {
    badge.className = "badge badge-amber";
    badge.textContent = "Model Not Trained Yet";
    renderQuickTestSamples(data.dataset, null);
    return;
  }

  badge.className = "badge badge-emerald";
  badge.textContent = `Trained • Test Acc ${meta.metrics.test_accuracy.toFixed(1)}%`;

  // Mark all 7 pipeline steps active
  document.querySelectorAll(".pipe-step").forEach((el) => el.classList.add("active"));

  // Architecture table
  document.getElementById("totalParamsBadge").textContent = `${meta.architecture.total_params.toLocaleString()} params`;
  const archBody = document.getElementById("archTableBody");
  archBody.innerHTML = meta.architecture.layers
    .map(
      (layer) => `
      <tr>
        <td class="mono">${layer.name}</td>
        <td><span class="badge badge-violet">${layer.type}</span></td>
        <td class="mono">${layer.output_shape}</td>
        <td class="mono">${layer.params.toLocaleString()}</td>
      </tr>`
    )
    .join("");

  // KPI cards
  document.getElementById("kpiTestAcc").textContent = `${meta.metrics.test_accuracy.toFixed(2)}%`;
  document.getElementById("kpiTestLoss").textContent = meta.metrics.test_loss.toFixed(4);
  document.getElementById("kpiTrainAcc").textContent = `${meta.metrics.train_accuracy.toFixed(2)}%`;
  document.getElementById("kpiTrainLossSub").textContent = `Train Loss: ${meta.metrics.train_loss.toFixed(4)}`;
  document.getElementById("kpiSplitInfo").textContent = `Train ${meta.dataset_stats.train_count} / Test ${meta.dataset_stats.test_count}`;
  document.getElementById("kpiTensorShape").textContent = `[${meta.dataset_stats.tensor_shape.join(", ")}]`;

  // Interactive SVG curves
  renderLineChart("accuracySvgWrap", meta.history.accuracy, meta.history.val_accuracy, "#38bdf8", "#34d399", [0, 1], true);
  renderLineChart("lossSvgWrap", meta.history.loss, meta.history.val_loss, "#f472b6", "#fbbf24", null, false);

  // Interactive Confusion Matrix
  renderConfusionMatrix(meta.confusion_matrix, meta.class_names);

  // Classification Report table
  renderReportTable(meta.classification_report, meta.class_names);

  // Refresh Matplotlib PNG images with cache-buster
  const ts = Date.now();
  document.getElementById("imgAccLoss").src = `/outputs/${meta.plots.accuracy_loss}?t=${ts}`;
  document.getElementById("imgConfMat").src = `/outputs/${meta.plots.confusion_matrix}?t=${ts}`;
  document.getElementById("imgSamples").src = `/outputs/${meta.plots.sample_predictions}?t=${ts}`;

  // Quick test images (from held-out test set)
  renderQuickTestSamples(data.dataset, meta);
}

function renderLineChart(containerId, seriesA, seriesB, colorA, colorB, fixedYRange, isPercent) {
  const wrap = document.getElementById(containerId);
  if (!seriesA || !seriesA.length) {
    wrap.innerHTML = `<div class="empty-cell">No training history yet</div>`;
    return;
  }

  const width = 520;
  const height = 220;
  const pad = { top: 16, right: 18, bottom: 30, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const allVals = [...seriesA, ...seriesB];
  const minY = fixedYRange ? fixedYRange[0] : Math.max(0, Math.min(...allVals) * 0.9);
  const maxY = fixedYRange ? fixedYRange[1] : Math.max(...allVals) * 1.1 || 1;
  const spanY = maxY - minY || 1;
  const n = seriesA.length;

  const xPos = (i) => pad.left + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yPos = (v) => pad.top + plotH - ((v - minY) / spanY) * plotH;

  const buildPath = (arr) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"} ${xPos(i).toFixed(1)} ${yPos(v).toFixed(1)}`).join(" ");

  let gridLines = "";
  for (let t = 0; t <= 4; t++) {
    const val = minY + (spanY * t) / 4;
    const y = yPos(val);
    const label = isPercent ? `${Math.round(val * 100)}%` : val.toFixed(2);
    gridLines += `
      <line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.16)" stroke-dasharray="4 4" />
      <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="11">${label}</text>
    `;
  }

  const lastA = seriesA[n - 1];
  const lastB = seriesB[n - 1];
  const dotsA = seriesA
    .map((v, i) => `<circle cx="${xPos(i)}" cy="${yPos(v)}" r="3.2" fill="${colorA}"><title>Epoch ${i + 1} Train: ${isPercent ? (v * 100).toFixed(1) + "%" : v.toFixed(4)}</title></circle>`)
    .join("");
  const dotsB = seriesB
    .map((v, i) => `<circle cx="${xPos(i)}" cy="${yPos(v)}" r="3.2" fill="${colorB}"><title>Epoch ${i + 1} Val: ${isPercent ? (v * 100).toFixed(1) + "%" : v.toFixed(4)}</title></circle>`)
    .join("");

  wrap.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="100%">
      ${gridLines}
      <text x="${pad.left}" y="${height - 8}" fill="#94a3b8" font-size="11">Epoch 1</text>
      <text x="${width - pad.right}" y="${height - 8}" text-anchor="end" fill="#94a3b8" font-size="11">Epoch ${n}</text>
      <path d="${buildPath(seriesA)}" fill="none" stroke="${colorA}" stroke-width="2.6" stroke-linecap="round" />
      <path d="${buildPath(seriesB)}" fill="none" stroke="${colorB}" stroke-width="2.6" stroke-linecap="round" />
      ${dotsA}
      ${dotsB}
      <text x="${width - pad.right}" y="14" text-anchor="end" fill="${colorB}" font-size="11" font-weight="700">
        Latest Val: ${isPercent ? (lastB * 100).toFixed(1) + "%" : lastB.toFixed(3)} (Train: ${isPercent ? (lastA * 100).toFixed(1) + "%" : lastA.toFixed(3)})
      </text>
    </svg>
  `;
}

function renderConfusionMatrix(cm, classNames) {
  const container = document.getElementById("confusionMatrixContainer");
  if (!cm || !classNames) {
    container.innerHTML = `<div class="empty-cell">Train model to view confusion matrix</div>`;
    return;
  }

  const k = classNames.length;
  const maxVal = Math.max(1, ...cm.flat());
  const grid = document.createElement("div");
  grid.className = "cm-grid";
  grid.style.gridTemplateColumns = `88px repeat(${k}, 1fr)`;

  // Header corner + predicted class headers
  grid.innerHTML = `<div></div>` + classNames.map((c) => `<div class="cm-header-cell">${c}</div>`).join("");

  cm.forEach((row, i) => {
    const rowLabel = document.createElement("div");
    rowLabel.className = "cm-row-label";
    rowLabel.textContent = classNames[i];
    grid.appendChild(rowLabel);

    row.forEach((val, j) => {
      const cell = document.createElement("div");
      cell.className = "cm-cell";
      const ratio = val / maxVal;
      const isDiag = i === j;
      const bg = isDiag
        ? `rgba(52, 211, 153, ${0.14 + ratio * 0.56})`
        : val > 0
        ? `rgba(251, 113, 133, ${0.15 + ratio * 0.45})`
        : `rgba(15, 23, 42, 0.7)`;
      cell.style.background = bg;
      cell.innerHTML = `${val}<small>${isDiag ? "Match" : "Err"}</small>`;
      grid.appendChild(cell);
    });
  });

  container.innerHTML = "";
  container.appendChild(grid);
}

function renderReportTable(report, classNames) {
  const tbody = document.getElementById("reportTableBody");
  if (!report || !classNames) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No report available</td></tr>`;
    return;
  }

  const rows = classNames.map((cls) => {
    const row = report[cls] || { precision: 0, recall: 0, "f1-score": 0, support: 0 };
    return `
      <tr>
        <td><strong>${getEmoji(cls)} ${cls}</strong></td>
        <td class="mono">${(row.precision * 100).toFixed(1)}%</td>
        <td class="mono">${(row.recall * 100).toFixed(1)}%</td>
        <td class="mono text-emerald">${(row["f1-score"] * 100).toFixed(1)}%</td>
        <td class="mono">${row.support}</td>
      </tr>
    `;
  });

  if (report["weighted avg"]) {
    const w = report["weighted avg"];
    rows.push(`
      <tr>
        <td><strong>Weighted Avg</strong></td>
        <td class="mono">${(w.precision * 100).toFixed(1)}%</td>
        <td class="mono">${(w.recall * 100).toFixed(1)}%</td>
        <td class="mono text-cyan">${(w["f1-score"] * 100).toFixed(1)}%</td>
        <td class="mono">${w.support}</td>
      </tr>
    `);
  }

  tbody.innerHTML = rows.join("");
}

function renderQuickTestSamples(dataset, metadata) {
  const grid = document.getElementById("quickTestGrid");
  grid.innerHTML = "";

  let sampleItems = [];
  if (metadata && metadata.test_predictions && metadata.test_predictions.length) {
    // Pick up to 2 test images per class so user gets balanced test buttons
    const perClass = {};
    metadata.test_predictions.forEach((item) => {
      perClass[item.true_label] = perClass[item.true_label] || [];
      if (perClass[item.true_label].length < 2) {
        perClass[item.true_label].push(item);
      }
    });
    sampleItems = Object.values(perClass).flat().slice(0, 6);
  } else if (dataset && dataset.classes) {
    dataset.classes.forEach((cls) => {
      cls.samples.slice(0, 2).forEach((p) => {
        sampleItems.push({ path: p, true_label: cls.name });
      });
    });
  }

  sampleItems.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-thumb";
    const imgUrl = `/dataset_image/${encodeURIComponent(item.path).replace(/%2F/g, "/")}`;
    btn.innerHTML = `<img src="${imgUrl}" alt="${item.true_label}" /><span>${item.true_label}</span>`;
    btn.addEventListener("click", () => predictSamplePath(item.path, imgUrl));
    grid.appendChild(btn);
  });
}

async function startTraining(e) {
  e.preventDefault();
  const trainBtn = document.getElementById("trainBtn");
  trainBtn.disabled = true;

  const payload = {
    img_size: Number(document.getElementById("imgSizeSelect").value),
    batch_size: Number(document.getElementById("batchSizeSelect").value),
    test_size: Number(document.getElementById("testSizeRange").value) / 100,
    epochs: Number(document.getElementById("epochsRange").value),
    learning_rate: Number(document.getElementById("lrSelect").value),
  };

  try {
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Unable to start training");
    showToast("CNN training started...");
    startTrainingPoller();
  } catch (err) {
    trainBtn.disabled = false;
    showToast(err.message);
  }
}

function startTrainingPoller() {
  clearInterval(state.pollTimer);
  const trainBtn = document.getElementById("trainBtn");
  trainBtn.disabled = true;

  const poll = async () => {
    const res = await fetch("/api/train/status");
    const status = await res.json();

    const pct = status.total_epochs ? Math.round((status.current_epoch / status.total_epochs) * 100) : 0;
    document.getElementById("trainingStatusText").textContent = status.message;
    document.getElementById("trainingEpochBadge").textContent = `${status.current_epoch} / ${status.total_epochs}`;
    document.getElementById("trainingProgressFill").style.width = `${pct}%`;

    if (status.epoch_history && status.epoch_history.length) {
      const latest = status.epoch_history[status.epoch_history.length - 1];
      document.getElementById("liveTrainAcc").textContent = `${(latest.accuracy * 100).toFixed(1)}%`;
      document.getElementById("liveValAcc").textContent = `${(latest.val_accuracy * 100).toFixed(1)}%`;
      document.getElementById("liveTrainLoss").textContent = latest.loss.toFixed(4);
      document.getElementById("liveValLoss").textContent = latest.val_loss.toFixed(4);

      // Update curves live while training!
      renderLineChart(
        "accuracySvgWrap",
        status.epoch_history.map((h) => h.accuracy),
        status.epoch_history.map((h) => h.val_accuracy),
        "#38bdf8",
        "#34d399",
        [0, 1],
        true
      );
      renderLineChart(
        "lossSvgWrap",
        status.epoch_history.map((h) => h.loss),
        status.epoch_history.map((h) => h.val_loss),
        "#f472b6",
        "#fbbf24",
        null,
        false
      );
    }

    if (status.status === "completed") {
      clearInterval(state.pollTimer);
      trainBtn.disabled = false;
      showToast(status.message);
      await fetchState();
    } else if (status.status === "error") {
      clearInterval(state.pollTimer);
      trainBtn.disabled = false;
      showToast(status.message || "Training failed");
    }
  };

  poll();
  state.pollTimer = setInterval(poll, 700);
}

function renderPredictionResult(result, previewSrc) {
  const preview = document.getElementById("predictPreviewImg");
  const placeholder = document.getElementById("predictPlaceholder");
  const details = document.getElementById("resultDetails");

  preview.src = previewSrc;
  preview.hidden = false;
  placeholder.hidden = true;
  details.hidden = false;

  document.getElementById("predictedClassLabel").innerHTML = `${getEmoji(result.predicted_class)} ${result.predicted_class}`;
  document.getElementById("predictedConfidence").textContent = `${result.confidence.toFixed(2)}%`;

  const bars = document.getElementById("probBarsContainer");
  bars.innerHTML = result.ranked_predictions
    .map(
      (item, idx) => `
      <div class="prob-row">
        <div class="prob-row-top">
          <span>${getEmoji(item.category)} ${item.category}</span>
          <span class="mono">${item.probability.toFixed(2)}%</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill ${idx === 0 ? "top" : ""}" style="width: ${item.probability}%"></div>
        </div>
      </div>`
    )
    .join("");

  document.getElementById("tensorTraceInfo").textContent =
    `Input: ${result.source_name} (${result.original_size[0]}x${result.original_size[1]}) -> Resized & Normalized: [${result.preprocessed_shape.join(", ")}] in [0.0, 1.0]`;
}

async function predictFile(file) {
  const formData = new FormData();
  formData.append("file", file);
  const previewUrl = URL.createObjectURL(file);

  const res = await fetch("/api/predict", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Prediction failed");
    return;
  }
  renderPredictionResult(data, previewUrl);
}

async function predictSamplePath(samplePath, previewUrl) {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sample_path: samplePath }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Prediction failed");
    return;
  }
  renderPredictionResult(data, previewUrl);
}

function wireEvents() {
  document.getElementById("testSizeRange").addEventListener("input", (e) => {
    document.getElementById("testSizeLabel").textContent = `${e.target.value}%`;
  });

  document.getElementById("epochsRange").addEventListener("input", (e) => {
    document.getElementById("epochsLabel").textContent = e.target.value;
  });

  document.getElementById("trainForm").addEventListener("submit", startTraining);

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Upload custom zip
  document.getElementById("zipUploadInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch("/api/dataset/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Upload failed");
      return;
    }
    showToast(`Loaded dataset: ${file.name}`);
    await fetchState();
  });

  document.getElementById("resetDatasetBtn").addEventListener("click", async () => {
    const res = await fetch("/api/dataset/reset", { method: "POST" });
    if (res.ok) {
      showToast("Restored built-in cats_dogs_flowers.zip");
      await fetchState();
    }
  });

  // Dropzone for new image prediction
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("predictFileInput");

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) predictFile(e.target.files[0]);
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files[0]) predictFile(e.dataTransfer.files[0]);
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  wireEvents();
  try {
    await fetchState();
  } catch (err) {
    showToast(err.message);
  }
});
