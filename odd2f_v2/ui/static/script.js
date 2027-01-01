const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const browseBtn = document.getElementById("browseBtn");
const compareV1 = document.getElementById("compareV1");
const loadingBar = document.getElementById("loadingBar");
const errorBox = document.getElementById("errorBox");
const resultsSection = document.getElementById("resultsSection");
const historySection = document.getElementById("historySection");
const historyList = document.getElementById("historyList");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

const sessionHistory = [];

browseBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});
dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) analyzeFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
  });
});
dropzone.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files && files.length) analyzeFile(files[0]);
});

// Clipboard paste support (Ctrl+V)
document.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const blob = item.getAsFile();
      if (blob) {
        const named = new File([blob], "pasted_image.png", { type: blob.type });
        analyzeFile(named);
        break;
      }
    }
  }
});

clearHistoryBtn.addEventListener("click", () => {
  sessionHistory.length = 0;
  renderHistory();
});

async function analyzeFile(file) {
  errorBox.classList.add("hidden");
  loadingBar.classList.remove("hidden");

  const form = new FormData();
  form.append("image", file);
  form.append("include_v1", compareV1.checked ? "1" : "0");

  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed.");

    renderResult(data);
    sessionHistory.unshift(data);
    if (sessionHistory.length > 10) sessionHistory.pop();
    renderHistory();
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  } finally {
    loadingBar.classList.add("hidden");
  }
}

function renderResult(data) {
  resultsSection.classList.remove("hidden");
  const p = data.models.primary;
  const verdictCard = document.getElementById("verdictCard");
  verdictCard.classList.toggle("is-fake", p.verdict === "FAKE");
  verdictCard.classList.toggle("is-real", p.verdict === "REAL");

  document.getElementById("verdictLabel").textContent =
    p.verdict === "FAKE" ? "SYNTHETIC (FAKE)" : "AUTHENTIC (REAL)";
  document.getElementById("verdictConf").textContent = `${p.confidence.toFixed(2)}%`;
  document.getElementById("probFakeBar").style.width = `${p.prob_fake}%`;
  document.getElementById("fakePctText").textContent = `Synthetic (Fake): ${p.prob_fake.toFixed(2)}%`;
  document.getElementById("realPctText").textContent = `Authentic (Real): ${p.prob_real.toFixed(2)}%`;

  document.getElementById("metaFile").textContent = data.filename;
  document.getElementById("metaRes").textContent = data.resolution;
  document.getElementById("metaFmt").textContent = data.format;
  document.getElementById("metaLat").textContent = `${data.latency_ms} ms`;
  document.getElementById("metaDev").textContent = data.device;

  document.getElementById("visOriginal").src = data.visuals.original;
  document.getElementById("visAttention").src = data.visuals.attention;
  document.getElementById("visDiffEla").src = data.visuals.diff_ela;
  document.getElementById("visBoundary").src = data.visuals.boundary;

  document.getElementById("statGate").textContent = data.stats.reliability_gate.toFixed(4);
  document.getElementById("statQ95").textContent = data.stats.ela_q95_mean.toFixed(4);
  document.getElementById("statSlope").textContent = data.stats.ela_slope_mean.toFixed(4);

  const grid = document.getElementById("compareGrid");
  grid.innerHTML = "";
  const order = ["primary", "gated", "v1"];
  for (const key of order) {
    const m = data.models[key];
    if (!m) continue;
    const card = document.createElement("div");
    card.className = "cmp-card";
    const badgeCls = m.verdict === "FAKE" ? "badge-fake" : "badge-real";
    card.innerHTML = `
      <h4>${m.name}</h4>
      <div class="cmp-sub">${m.subtitle}</div>
      <div class="cmp-verdict">
        <span class="badge ${badgeCls}">${m.verdict}</span>
        <span class="cmp-conf">${m.confidence.toFixed(2)}%</span>
      </div>
      <div class="cmp-bar"><div style="width:${m.prob_fake}%"></div></div>
      <div class="cmp-foot">
        <span>Fake: ${m.prob_fake.toFixed(1)}%</span>
        <span>Real: ${m.prob_real.toFixed(1)}%</span>
      </div>
    `;
    grid.appendChild(card);
  }
}

function renderHistory() {
  if (!sessionHistory.length) {
    historySection.classList.add("hidden");
    return;
  }
  historySection.classList.remove("hidden");
  historyList.innerHTML = "";
  sessionHistory.forEach((item) => {
    const p = item.models.primary;
    const el = document.createElement("div");
    el.className = "hist-item";
    const badgeCls = p.verdict === "FAKE" ? "badge-fake" : "badge-real";
    el.innerHTML = `
      <img src="${item.visuals.original}" alt="thumb" />
      <div class="hist-meta">
        <span class="badge ${badgeCls}">${p.verdict}</span>
        <strong>${p.confidence.toFixed(1)}%</strong>
      </div>
    `;
    el.addEventListener("click", () => renderResult(item));
    historyList.appendChild(el);
  });
}

