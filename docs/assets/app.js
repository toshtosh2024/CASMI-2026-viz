/* CASMI 2026 Public EDA Interactive Visualization (ES Module, Plotly-only) */

const DATA_FILES = [
  "findings",
  "meta",
  "overview",
  "overlap",
  "chemistry",
  "chemspace",
  "neighbors",
  "acquisition",
  "spectra",
  "crosslib",
];

const SECTION_LABELS = {
  "sec-findings": "所見",
  "sec-overview": "1. 概要",
  "sec-overlap": "2. 構造の重なり",
  "sec-chemistry": "3. 化学特性",
  "sec-chemspace": "4. 化学空間",
  "sec-neighbors": "5. 最近傍類似度",
  "sec-acquisition": "6. 取得条件",
  "sec-spectra": "7. スペクトル特性",
  "sec-crosslib": "8. ライブラリ間類似度",
  "sec-meta": "実行メタ情報",
};

const FALLBACK_COLORS = [
  "#E63946", "#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#8B5CF6",
  "#EC4899", "#14B8A6", "#F97316", "#84CC16", "#A855F7", "#6B7280",
];

const CATEGORICAL_PALETTE = [
  "#2563EB", "#E63946", "#10B981", "#F59E0B", "#8B5CF6", "#0EA5E9",
  "#EC4899", "#14B8A6", "#F97316", "#84CC16", "#6366F1", "#D946EF",
  "#06B6D4", "#EAB308", "#FB7185", "#22C55E", "#A855F7", "#0284C7",
  "#EA580C", "#65A30D", "#64748B",
];

const PLOT_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
};

const state = {
  data: {},
  allLibs: [],
  trainLibs: [],
  libColors: {},
  defaultVisible: new Set(),
  visibleLibs: new Set(),
  scaleMode: "rate", // "rate" | "count"
  overlapMode: "shared", // "shared" | "jaccard"
  vkLibA: "",
  vkLibB: "",
  chemDescKey: "np_score",
  chemspaceColor: "lib",
  neighborsRef: "all_train",
  acqAdductMode: "hidden", // "hidden" | "top20"
  acqPpmMode: "positive",
  specMode: "positive",
  specNlTopN: 25,
  specDiagTopN: 25,
  mdLibA: "",
  mdLibB: "",
  crossAdductMode: "all_adducts",
};

const darkMedia = window.matchMedia("(prefers-color-scheme: dark)");
let _webglSupported = null;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function isDark() {
  return darkMedia.matches;
}

function isNarrow() {
  return window.innerWidth <= 520;
}

function hasWebGL() {
  if (_webglSupported !== null) return _webglSupported;
  try {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
    _webglSupported = Boolean(gl);
  } catch {
    _webglSupported = false;
  }
  return _webglSupported;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtInt(n) {
  return Number.isFinite(n) ? Math.round(n).toLocaleString("ja-JP") : "-";
}

function fmtPct(r, digits = 1) {
  return Number.isFinite(r) ? `${(r * 100).toFixed(digits)}%` : "-";
}

function fmtNum(v, digits = 2) {
  return Number.isFinite(v) ? Number(v).toFixed(digits) : "-";
}

function libColor(lib) {
  return state.libColors[lib] || "#64748B";
}

function hexToRgba(hex, alpha) {
  if (!hex || !hex.startsWith("#") || hex.length !== 7) {
    return `rgba(100, 116, 139, ${alpha})`;
  }
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function binCenters(edges) {
  const out = [];
  for (let i = 0; i < edges.length - 1; i++) {
    out.push((edges[i] + edges[i + 1]) / 2);
  }
  return out;
}

function selectedLibs(sourceLibs) {
  return (sourceLibs || []).filter((l) => state.visibleLibs.has(l));
}

function yValuesFromHist(hist) {
  if (!hist) return [];
  if (state.scaleMode === "count") return hist.counts || [];
  return (hist.rates || []).map((v) => v * 100);
}

function yAxisLabelRateOrCount(unitLabel = "") {
  if (state.scaleMode === "count") {
    return unitLabel ? `件数 (${unitLabel})` : "件数";
  }
  return "割合 (%)";
}

function yHoverSuffix() {
  return state.scaleMode === "count" ? "%{y:,}" : "%{y:.2f}%";
}

// Explicit Blue (negative = B > A) -> neutral -> Red (positive = A > B)
function divergingDiffColorscale() {
  const mid = isDark() ? "#222933" : "#f1f5f9";
  return [
    [0.0, "#1d4ed8"],
    [0.25, "#60a5fa"],
    [0.5, mid],
    [0.75, "#f87171"],
    [1.0, "#dc2626"],
  ];
}

// Explicit sequential density scale (avoids pitch-black lowest bin on dark mode)
function sequentialDensityColorscale() {
  if (isDark()) {
    return [
      [0.0, "#1e3a5f"],
      [0.25, "#2563eb"],
      [0.55, "#06b6d4"],
      [0.8, "#f59e0b"],
      [1.0, "#fef08a"],
    ];
  }
  return [
    [0.0, "#e0f2fe"],
    [0.25, "#7dd3fc"],
    [0.55, "#0284c7"],
    [0.8, "#1d4ed8"],
    [1.0, "#1e1b4b"],
  ];
}

function buildDiffMatrix(zA, zB) {
  let maxAbs = 0;
  const z = zA.map((row, r) =>
    row.map((vA, c) => {
      const vB = zB[r]?.[c] ?? 0;
      if (vA === 0 && vB === 0) return null;
      const diff = (vA - vB) * 100;
      if (Math.abs(diff) < 1e-12) return null;
      if (Math.abs(diff) > maxAbs) maxAbs = Math.abs(diff);
      return diff;
    })
  );
  return { z, maxAbs };
}

function compactColorbar(title) {
  return isNarrow()
    ? { title: { text: title, font: { size: 10 } }, thickness: 11, len: 0.78 }
    : { title: { text: title, font: { size: 11 } }, thickness: 15 };
}

function formatComboLabels(patterns, maxLen = 40) {
  const fullLabels = [];
  const displayLabels = [];
  const seen = new Map();
  for (const raw of patterns) {
    const full = String(raw ?? "").replace(/ \+ /g, " · ");
    fullLabels.push(full);
    let disp = full.length > maxLen ? `${full.slice(0, maxLen - 1)}…` : full;
    const count = seen.get(disp) || 0;
    seen.set(disp, count + 1);
    if (count > 0) {
      disp += "\u200B".repeat(count);
    }
    displayLabels.push(disp);
  }
  return { displayLabels, fullLabels };
}

function baseLayout(overrides = {}) {
  const dark = isDark();
  const narrow = isNarrow();
  const fg = dark ? "#e6edf3" : "#161c24";
  const muted = dark ? "#9aa5b4" : "#556171";
  const grid = dark ? "#2a313c" : "#e5eaf0";
  const zero = dark ? "#444c56" : "#cbd5e1";
  const showLegend = Boolean(overrides.showlegend);

  const base = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: fg, size: narrow ? 10.5 : 11.5 },
    margin: {
      t: showLegend ? 44 : 20,
      r: narrow ? 10 : 16,
      b: 48,
      l: narrow ? 46 : 54,
    },
    hovermode: "closest",
    showlegend: showLegend,
    legend: {
      orientation: "h",
      yanchor: "bottom",
      y: 1.02,
      xanchor: "left",
      x: 0,
      font: { size: narrow ? 10 : 11, color: fg },
    },
    xaxis: {
      gridcolor: grid,
      zerolinecolor: zero,
      tickfont: { color: muted },
      title: { font: { color: fg, size: narrow ? 11 : 12 } },
      automargin: true,
    },
    yaxis: {
      gridcolor: grid,
      zerolinecolor: zero,
      tickfont: { color: muted },
      title: { font: { color: fg, size: narrow ? 11 : 12 } },
      automargin: true,
    },
  };

  return {
    ...base,
    ...overrides,
    showlegend: showLegend,
    margin: { ...base.margin, ...(overrides.margin || {}) },
    legend: showLegend ? { ...base.legend, ...(overrides.legend || {}) } : undefined,
    xaxis: { ...base.xaxis, ...(overrides.xaxis || {}) },
    yaxis: { ...base.yaxis, ...(overrides.yaxis || {}) },
  };
}

function showNoData(elOrId, msg = "データなし") {
  const el = typeof elOrId === "string" ? document.getElementById(elOrId) : elOrId;
  if (!el) return;
  try {
    if (window.Plotly) window.Plotly.purge(el);
  } catch {
    // ignore
  }
  el.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
}

function renderPlot(id, traces, layout) {
  const el = document.getElementById(id);
  if (!el) return;
  if (!window.Plotly) {
    showNoData(el, "Plotly の読み込みに失敗しました");
    return;
  }
  if (!traces || traces.length === 0) {
    showNoData(el, "表示対象のデータがありません（上部でライブラリを選択してください）");
    return;
  }
  if (!el._fullLayout) {
    el.innerHTML = "";
  }
  window.Plotly.react(el, traces, layout, PLOT_CONFIG);
}

async function fetchJson(name) {
  try {
    const resp = await fetch(`data/${name}.json`, { cache: "no-store" });
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Section 0: Findings (shown only when data/findings.json exists)
// ---------------------------------------------------------------------------

function renderFindings() {
  const section = document.getElementById("sec-findings");
  const tocLink = document.getElementById("toc-findings");
  const bodyEl = document.getElementById("findings-body");
  const updatedEl = document.getElementById("findings-updated");
  if (!section || !bodyEl) return;

  const findings = state.data.findings;
  const items = Array.isArray(findings?.items) ? findings.items : [];
  if (!findings || items.length === 0) {
    section.classList.add("hidden");
    tocLink?.classList.add("hidden");
    return;
  }

  section.classList.remove("hidden");
  tocLink?.classList.remove("hidden");
  if (updatedEl) {
    updatedEl.textContent = findings.updated ? `更新: ${String(findings.updated)}` : "";
  }

  bodyEl.innerHTML = "";
  for (const item of items) {
    const card = document.createElement("article");
    card.className = "finding-card";

    if (item?.title) {
      const h3 = document.createElement("h3");
      h3.className = "finding-title";
      h3.textContent = String(item.title);
      card.appendChild(h3);
    }

    const lines = String(item?.body ?? "")
      .split(/\r?\n/)
      .filter((line) => line.trim().length > 0);
    for (const line of lines) {
      const p = document.createElement("p");
      p.className = "finding-para";
      p.textContent = line;
      card.appendChild(p);
    }

    const secId = typeof item?.section === "string" ? item.section.trim() : "";
    if (/^[a-zA-Z0-9_-]+$/.test(secId)) {
      const a = document.createElement("a");
      a.className = "finding-link";
      a.href = `#${secId}`;
      const label = SECTION_LABELS[secId] || secId;
      a.textContent = `→ 該当セクションを見る (${label})`;
      card.appendChild(a);
    }

    bodyEl.appendChild(card);
  }
}

// ---------------------------------------------------------------------------
// Global UI initialization & controls
// ---------------------------------------------------------------------------

function buildLibraryCheckboxes() {
  const container = document.getElementById("lib-checkboxes");
  if (!container) return;
  container.innerHTML = "";
  state.allLibs.forEach((lib) => {
    const label = document.createElement("label");
    label.className = "lib-pill";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = lib;
    cb.checked = state.visibleLibs.has(lib);
    cb.addEventListener("change", () => {
      if (cb.checked) state.visibleLibs.add(lib);
      else state.visibleLibs.delete(lib);
      updateLibCountLabel();
      renderAllDataSections();
    });
    const dot = document.createElement("span");
    dot.className = "swatch";
    dot.style.background = libColor(lib);
    const txt = document.createElement("span");
    txt.textContent = lib;
    label.append(cb, dot, txt);
    container.appendChild(label);
  });
  updateLibCountLabel();
}

function syncCheckboxDOM() {
  document.querySelectorAll("#lib-checkboxes input[type=checkbox]").forEach((cb) => {
    cb.checked = state.visibleLibs.has(cb.value);
  });
  updateLibCountLabel();
}

function updateLibCountLabel() {
  const el = document.getElementById("visible-lib-count");
  if (el) {
    el.textContent = `(${state.visibleLibs.size} / ${state.allLibs.length} 選択中)`;
  }
}

function wireSegmented(containerId, onSelect) {
  const root = document.getElementById(containerId);
  if (!root) return;
  root.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      root.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      onSelect(btn.dataset.val);
    });
  });
}

function wireGlobalControls() {
  document.getElementById("btn-libs-default")?.addEventListener("click", () => {
    state.visibleLibs = new Set(state.defaultVisible);
    syncCheckboxDOM();
    renderAllDataSections();
  });
  document.getElementById("btn-libs-all")?.addEventListener("click", () => {
    state.visibleLibs = new Set(state.allLibs);
    syncCheckboxDOM();
    renderAllDataSections();
  });
  document.getElementById("btn-libs-clear")?.addEventListener("click", () => {
    state.visibleLibs.clear();
    syncCheckboxDOM();
    renderAllDataSections();
  });

  document.querySelectorAll("[data-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-scale]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.scaleMode = btn.dataset.scale;
      renderAllDataSections();
    });
  });

  wireSegmented("overlap-matrix-mode", (v) => {
    state.overlapMode = v;
    renderOverlap();
  });
  wireSegmented("acq-adduct-mode", (v) => {
    state.acqAdductMode = v;
    renderAcquisition();
  });
  wireSegmented("acq-ppm-mode", (v) => {
    state.acqPpmMode = v;
    renderAcquisition();
  });
  wireSegmented("spec-ion-mode", (v) => {
    state.specMode = v;
    renderSpectra();
  });
  wireSegmented("crosslib-adduct-mode", (v) => {
    state.crossAdductMode = v;
    renderCrosslib();
  });

  document.getElementById("vk-lib-a")?.addEventListener("change", (e) => {
    state.vkLibA = e.target.value;
    renderVanKrevelen();
  });
  document.getElementById("vk-lib-b")?.addEventListener("change", (e) => {
    state.vkLibB = e.target.value;
    renderVanKrevelen();
  });
  document.getElementById("chem-desc-select")?.addEventListener("change", (e) => {
    state.chemDescKey = e.target.value;
    renderChemDescriptor();
  });
  document.getElementById("chemspace-color-mode")?.addEventListener("change", (e) => {
    state.chemspaceColor = e.target.value;
    renderChemspace();
  });
  document.getElementById("neighbors-ref-select")?.addEventListener("change", (e) => {
    state.neighborsRef = e.target.value;
    renderNeighbors();
  });
  document.getElementById("spec-nl-topn")?.addEventListener("change", (e) => {
    state.specNlTopN = Number(e.target.value);
    renderSpectraHeatmaps();
  });
  document.getElementById("spec-diag-topn")?.addEventListener("change", (e) => {
    state.specDiagTopN = Number(e.target.value);
    renderSpectraHeatmaps();
  });
  document.getElementById("md-lib-a")?.addEventListener("change", (e) => {
    state.mdLibA = e.target.value;
    renderMassDefect();
  });
  document.getElementById("md-lib-b")?.addEventListener("change", (e) => {
    state.mdLibB = e.target.value;
    renderMassDefect();
  });

  darkMedia.addEventListener("change", () => renderAllDataSections());

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!window.Plotly) return;
      document.querySelectorAll(".plot-box").forEach((el) => {
        if (el._fullLayout) {
          window.Plotly.Plots.resize(el);
        }
      });
    }, 150);
  });
}

function populateSelectOptions() {
  const chem = state.data.chemistry;
  if (chem && chem.libs && chem.libs.length) {
    const selA = document.getElementById("vk-lib-a");
    const selB = document.getElementById("vk-lib-b");
    if (selA && selB) {
      selA.innerHTML = chem.libs
        .map((l) => `<option value="${escapeHtml(l)}">${escapeHtml(l)}</option>`)
        .join("");
      selB.innerHTML =
        `<option value="">なし（単体表示）</option>` +
        chem.libs.map((l) => `<option value="${escapeHtml(l)}">${escapeHtml(l)}</option>`).join("");
      state.vkLibA = chem.libs.includes("enveda-np-examples") ? "enveda-np-examples" : chem.libs[0];
      state.vkLibB = chem.libs.includes("enveda-180") ? "enveda-180" : "";
      selA.value = state.vkLibA;
      selB.value = state.vkLibB;
    }

    const descSel = document.getElementById("chem-desc-select");
    if (descSel && chem.descriptors) {
      const keys = Object.keys(chem.descriptors);
      descSel.innerHTML = keys
        .map(
          (k) =>
            `<option value="${escapeHtml(k)}">${escapeHtml(chem.descriptors[k].label)}</option>`
        )
        .join("");
      state.chemDescKey = keys.includes("np_score")
        ? "np_score"
        : keys.includes("fsp3")
          ? "fsp3"
          : keys[0] || "";
      descSel.value = state.chemDescKey;
    }
  }

  const cs = state.data.chemspace;
  const csSel = document.getElementById("chemspace-color-mode");
  if (cs && csSel && !cs.has_np_score) {
    const opt = csSel.querySelector('option[value="np_score"]');
    if (opt) opt.remove();
  }

  const nb = state.data.neighbors;
  const nbSel = document.getElementById("neighbors-ref-select");
  if (nb && nbSel && nb.ref_sets) {
    nbSel.innerHTML = nb.ref_sets
      .map((r) => {
        const lbl = (nb.ref_labels && nb.ref_labels[r]) || r;
        const sz = nb.ref_sizes ? ` (${fmtInt(nb.ref_sizes[r])} keys)` : "";
        return `<option value="${escapeHtml(r)}">${escapeHtml(lbl + sz)}</option>`;
      })
      .join("");
    state.neighborsRef = nb.ref_sets.includes("all_train") ? "all_train" : nb.ref_sets[0];
    nbSel.value = state.neighborsRef;
  }

  const sp = state.data.spectra;
  if (sp && sp.libs && sp.libs.length) {
    const mdA = document.getElementById("md-lib-a");
    const mdB = document.getElementById("md-lib-b");
    if (mdA && mdB) {
      mdA.innerHTML = sp.libs
        .map((l) => `<option value="${escapeHtml(l)}">${escapeHtml(l)}</option>`)
        .join("");
      mdB.innerHTML =
        `<option value="">なし（単体表示）</option>` +
        sp.libs.map((l) => `<option value="${escapeHtml(l)}">${escapeHtml(l)}</option>`).join("");
      state.mdLibA = sp.libs.includes("enveda-np-examples") ? "enveda-np-examples" : sp.libs[0];
      state.mdLibB = "";
      mdA.value = state.mdLibA;
      mdB.value = state.mdLibB;
    }
  }
}

// ---------------------------------------------------------------------------
// Section 1: Overview
// ---------------------------------------------------------------------------

function renderOverview() {
  const ov = state.data.overview;
  if (!ov) {
    showNoData("overview-body", "overview.json が見つからないか生成に失敗しました（データなし）");
    return;
  }

  const meta = state.data.meta;
  const ht = meta?.hidden_test;
  const kpiWrap = document.getElementById("overview-kpis");
  if (kpiWrap) {
    kpiWrap.innerHTML = `
      <div class="kpi-box">
        <div class="kpi-label">train 総スペクトル数</div>
        <div class="kpi-value">${fmtInt(ov.train_total?.n_spectra)}</div>
        <div class="kpi-sub">${(ov.libs || []).length} ライブラリ</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-label">ユニーク構造数 (metric_key)</div>
        <div class="kpi-value">${fmtInt(ov.train_total?.n_metric_keys)}</div>
        <div class="kpi-sub">normalized_smiles: ${fmtInt(ov.train_total?.n_normalized_smiles)}</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-label">test(example)</div>
        <div class="kpi-value">${fmtInt(ov.test_example?.n_spectra)} 本</div>
        <div class="kpi-sub">${fmtInt(ov.test_example?.n_molecules)} 分子 / 中央値 ${fmtNum(ov.test_example?.spectra_per_mol_median, 1)} 本</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-label">hidden test（既知仕様）</div>
        <div class="kpi-value">約 ${fmtInt(ht?.n_molecules_approx ?? 400)} 分子</div>
        <div class="kpi-sub">約 ${fmtInt(ht?.n_spectra_approx ?? 1500)} 本 / ${escapeHtml(ht?.instrument ?? "timsTOF")} / ${fmtInt(ht?.monoisotopic_mass_min ?? 157)}–${fmtInt(ht?.monoisotopic_mass_max ?? 1159)} Da</div>
      </div>
    `;
  }

  // Table
  const visTrain = selectedLibs(ov.libs);
  const showTest = state.visibleLibs.has("test(example)") && ov.test_example;
  const tableWrap = document.getElementById("overview-table-wrap");
  if (tableWrap) {
    const rowsHtml = [];
    for (const lib of visTrain) {
      const d = ov.by_lib[lib];
      if (!d) continue;
      const topInst = (d.instrument_type_top8 || [])
        .slice(0, 2)
        .map((x) => `${x.label} (${fmtPct(x.rate, 0)})`)
        .join(", ");
      rowsHtml.push(`
        <tr>
          <td><span class="lib-cell"><span class="swatch" style="background:${libColor(lib)}"></span>${escapeHtml(lib)}</span></td>
          <td>${fmtInt(d.n_spectra)}</td>
          <td>${fmtInt(d.n_normalized_smiles)}</td>
          <td>${fmtInt(d.n_metric_keys)}</td>
          <td>${fmtNum(d.spectra_per_key_median, 1)} / ${fmtNum(d.spectra_per_key_mean, 1)}</td>
          <td>${fmtPct(d.timstof_rate, 1)}</td>
          <td>${fmtPct(d.base_peak_intensity_null_rate, 1)}</td>
          <td class="left">${escapeHtml(topInst || "-")}</td>
        </tr>
      `);
    }
    if (showTest) {
      const t = ov.test_example;
      const topInst = (t.instrument_type_top8 || [])
        .slice(0, 2)
        .map((x) => `${x.label} (${fmtPct(x.rate, 0)})`)
        .join(", ");
      rowsHtml.push(`
        <tr>
          <td><span class="lib-cell"><span class="swatch" style="background:${libColor("test(example)")}"></span>test(example)</span></td>
          <td>${fmtInt(t.n_spectra)}</td>
          <td>-</td>
          <td>${fmtInt(t.n_molecules)} (mol)</td>
          <td>${fmtNum(t.spectra_per_mol_median, 1)} / ${fmtNum(t.spectra_per_mol_mean, 1)}</td>
          <td>${fmtPct(t.timstof_rate, 1)}</td>
          <td>${fmtPct(t.base_peak_intensity_null_rate, 1)}</td>
          <td class="left">${escapeHtml(topInst || "-")}</td>
        </tr>
      `);
    }

    if (rowsHtml.length === 0) {
      tableWrap.innerHTML = `<div class="empty-state">表示ライブラリを選択してください</div>`;
    } else {
      tableWrap.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>ライブラリ</th>
              <th>スペクトル数</th>
              <th>SMILES 数</th>
              <th>metric_key 数</th>
              <th>本/構造 (中央値/平均)</th>
              <th>timsTOF 割合</th>
              <th>BPI 欠損率</th>
              <th class="left">主な instrument_type</th>
            </tr>
          </thead>
          <tbody>${rowsHtml.join("")}</tbody>
        </table>
      `;
    }
  }

  // Scale log bar chart (non-library series: spectra vs structures -> top legend)
  const barLibs = [...visTrain, ...(showTest ? ["test(example)"] : [])];
  if (barLibs.length === 0) {
    showNoData("plot-overview-scale", "ライブラリを選択してください");
    showNoData("plot-overview-spk", "ライブラリを選択してください");
    return;
  }
  const specVals = barLibs.map((l) =>
    l === "test(example)" ? ov.test_example.n_spectra : ov.by_lib[l]?.n_spectra || 0
  );
  const keyVals = barLibs.map((l) =>
    l === "test(example)" ? ov.test_example.n_molecules : ov.by_lib[l]?.n_metric_keys || 0
  );

  renderPlot(
    "plot-overview-scale",
    [
      {
        type: "bar",
        name: "スペクトル数",
        x: barLibs,
        y: specVals,
        marker: { color: barLibs.map((l) => libColor(l)) },
        hovertemplate: "<b>%{x}</b><br>スペクトル数: %{y:,}<extra></extra>",
      },
      {
        type: "bar",
        name: "構造数 (metric_key / molecule)",
        x: barLibs,
        y: keyVals,
        marker: {
          color: barLibs.map((l) => hexToRgba(libColor(l), 0.42)),
          line: { color: barLibs.map((l) => libColor(l)), width: 1.5 },
        },
        hovertemplate: "<b>%{x}</b><br>構造数: %{y:,}<extra></extra>",
      },
    ],
    baseLayout({
      showlegend: true,
      barmode: "group",
      yaxis: { title: "件数 (log 軸)", type: "log" },
      xaxis: { type: "category", tickangle: -28 },
    })
  );

  // Spectra per key distribution: category axis + grouped bars by library
  const bins = ov.spectra_per_key_bins || [];
  const spkTraces = barLibs.map((lib) => {
    const src = lib === "test(example)" ? ov.test_example : ov.by_lib[lib];
    const counts = lib === "test(example)" ? src?.spectra_per_mol_counts : src?.spectra_per_key_counts;
    const rates = lib === "test(example)" ? src?.spectra_per_mol_rates : src?.spectra_per_key_rates;
    const y = state.scaleMode === "count" ? counts || [] : (rates || []).map((v) => v * 100);
    return {
      type: "bar",
      name: lib,
      x: bins,
      y,
      marker: { color: libColor(lib) },
      hovertemplate: `<b>${escapeHtml(lib)}</b><br>本数: %{x}<br>${yHoverSuffix()}<extra></extra>`,
    };
  });
  renderPlot(
    "plot-overview-spk",
    spkTraces,
    baseLayout({
      showlegend: false,
      barmode: "group",
      xaxis: {
        type: "category",
        categoryorder: "array",
        categoryarray: bins,
        title: "1 構造あたりスペクトル数 (本)",
      },
      yaxis: { title: yAxisLabelRateOrCount("構造") },
    })
  );
}

// ---------------------------------------------------------------------------
// Section 2: Overlap
// ---------------------------------------------------------------------------

function renderOverlap() {
  const ov = state.data.overlap;
  if (!ov) {
    showNoData("overlap-body", "overlap.json が見つからないか生成に失敗しました（データなし）");
    return;
  }

  const allTrain = ov.libs || [];
  const vis = selectedLibs(allTrain);
  const idxMap = new Map(allTrain.map((l, i) => [l, i]));

  if (vis.length === 0) {
    showNoData("plot-overlap-matrix", "train ライブラリを選択してください");
    showNoData("plot-overlap-unique", "train ライブラリを選択してください");
    showNoData("plot-overlap-npex", "train ライブラリを選択してください");
    showNoData("plot-overlap-mult", "train ライブラリを選択してください");
    return;
  }

  const isJac = state.overlapMode === "jaccard";
  const srcMat = isJac ? ov.jaccard : ov.shared_counts;
  const z = vis.map((la) => {
    const ia = idxMap.get(la);
    return vis.map((lb) => srcMat[ia][idxMap.get(lb)]);
  });
  const text = z.map((row) => row.map((v) => (isJac ? fmtNum(v, 3) : fmtInt(v))));

  renderPlot(
    "plot-overlap-matrix",
    [
      {
        type: "heatmap",
        x: vis,
        y: vis,
        z: isJac ? z : z.map((r) => r.map((v) => Math.log10(v + 1))),
        text,
        texttemplate: !isNarrow() && vis.length <= 9 ? "%{text}" : undefined,
        customdata: z,
        hovertemplate: isJac
          ? "%{y} × %{x}<br>Jaccard: %{customdata:.4f}<extra></extra>"
          : "%{y} × %{x}<br>共有 key 数: %{customdata:,}<extra></extra>",
        colorscale: isDark() ? "Viridis" : "Blues",
        colorbar: compactColorbar(isJac ? "Jaccard" : "log10(n+1)"),
      },
    ],
    baseLayout({
      margin: { t: 16, r: 16, b: 70, l: isNarrow() ? 16 : 110 },
      xaxis: { type: "category", tickangle: -32 },
      yaxis: { type: "category", autorange: "reversed", automargin: true },
    })
  );

  // Unique-only bar chart
  const uVals = vis.map((l) => {
    const u = ov.unique_only?.[l];
    if (!u) return 0;
    return state.scaleMode === "count" ? u.count : u.rate * 100;
  });
  renderPlot(
    "plot-overlap-unique",
    [
      {
        type: "bar",
        x: vis,
        y: uVals,
        marker: { color: vis.map((l) => libColor(l)) },
        hovertemplate:
          state.scaleMode === "count"
            ? "<b>%{x}</b><br>固有 key 数: %{y:,}<extra></extra>"
            : "<b>%{x}</b><br>固有 key 割合: %{y:.1f}%<extra></extra>",
      },
    ],
    baseLayout({
      showlegend: false,
      xaxis: { type: "category", tickangle: -28 },
      yaxis: { title: yAxisLabelRateOrCount("metric_key") },
    })
  );

  // npex coverage bar chart
  const nc = ov.npex_coverage;
  const descEl = document.getElementById("desc-overlap-npex");
  if (descEl && nc) {
    descEl.innerHTML =
      `<code>enveda-np-examples</code> の ${fmtInt(nc.npex_total)} 構造が他の各ライブラリに含まれる割合です。` +
      ` いずれかの他ライブラリに含まれる割合: <strong>${fmtPct(nc.in_any_other_rate, 1)}</strong> (${fmtInt(nc.in_any_other_count)} 件)、` +
      `公開ライブラリ（<code>enveda-180</code> 以外）に含まれる割合: <strong>${fmtPct(nc.in_public_any_rate, 1)}</strong> (${fmtInt(nc.in_public_any_count)} 件)。`;
  }
  const otherVis = vis.filter((l) => l !== "enveda-np-examples" && nc?.by_lib?.[l]);
  if (otherVis.length === 0) {
    showNoData("plot-overlap-npex", "比較対象となる他ライブラリを選択してください");
  } else {
    const nv = otherVis.map((l) =>
      state.scaleMode === "count" ? nc.by_lib[l].count : nc.by_lib[l].rate * 100
    );
    renderPlot(
      "plot-overlap-npex",
      [
        {
          type: "bar",
          x: otherVis,
          y: nv,
          marker: { color: otherVis.map((l) => libColor(l)) },
          hovertemplate:
            state.scaleMode === "count"
              ? "<b>%{x}</b><br>一致構造数: %{y:,}<extra></extra>"
              : "<b>%{x}</b><br>npex 含有率: %{y:.1f}%<extra></extra>",
        },
      ],
      baseLayout({
        showlegend: false,
        xaxis: { type: "category", tickangle: -28 },
        yaxis: { title: state.scaleMode === "count" ? "一致 metric_key 数" : "npex 構造の含有率 (%)" },
      })
    );
  }

  // Multiplicity stacked bar (non-library categories -> top legend)
  const mbins = ov.multiplicity_bins || [];
  const multTraces = mbins.map((b, bi) => ({
    type: "bar",
    name: `${b} lib`,
    x: vis,
    y: vis.map((l) => {
      const m = ov.multiplicity_by_lib?.[l];
      if (!m) return 0;
      return state.scaleMode === "count" ? m.counts[bi] : m.rates[bi] * 100;
    }),
    marker: { color: CATEGORICAL_PALETTE[bi % CATEGORICAL_PALETTE.length] },
    hovertemplate: `<b>%{x}</b> (${b} lib)<br>${yHoverSuffix()}<extra></extra>`,
  }));
  renderPlot(
    "plot-overlap-mult",
    multTraces,
    baseLayout({
      showlegend: true,
      barmode: "stack",
      xaxis: { type: "category", tickangle: -28 },
      yaxis: { title: yAxisLabelRateOrCount("metric_key") },
    })
  );
}

// ---------------------------------------------------------------------------
// Section 3: Chemistry
// ---------------------------------------------------------------------------

function renderVanKrevelen() {
  const chem = state.data.chemistry;
  if (!chem || !chem.van_krevelen) return;
  const vk = chem.van_krevelen;
  const x = binCenters(vk.oc_edges);
  const y = binCenters(vk.hc_edges);
  const zA = vk.by_lib?.[state.vkLibA];
  if (!zA) {
    showNoData("plot-chem-vk", "ライブラリを選択してください");
    return;
  }

  const isDiff = Boolean(state.vkLibB && vk.by_lib?.[state.vkLibB]);
  let trace;

  if (isDiff) {
    const { z, maxAbs } = buildDiffMatrix(zA, vk.by_lib[state.vkLibB]);
    const bound = maxAbs > 0 ? maxAbs : 1;
    trace = {
      type: "heatmap",
      x,
      y,
      z,
      colorscale: divergingDiffColorscale(),
      zmid: 0,
      zmin: -bound,
      zmax: bound,
      zsmooth: false,
      hovertemplate: `O/C: %{x:.2f}<br>H/C: %{y:.2f}<br>${escapeHtml(state.vkLibA)} − ${escapeHtml(state.vkLibB)}: %{z:+.3f}%pt<extra></extra>`,
      colorbar: compactColorbar("差分 (%pt)"),
    };
  } else {
    const z = zA.map((row) => row.map((v) => (v > 0 ? v * 100 : null)));
    trace = {
      type: "heatmap",
      x,
      y,
      z,
      colorscale: sequentialDensityColorscale(),
      zsmooth: false,
      hovertemplate: "O/C: %{x:.2f}<br>H/C: %{y:.2f}<br>割合: %{z:.3f}%<extra></extra>",
      colorbar: compactColorbar("割合 (%)"),
    };
  }

  renderPlot(
    "plot-chem-vk",
    [trace],
    baseLayout({
      margin: { t: 16, r: 14, b: 48, l: 50 },
      xaxis: { title: "O/C 比", range: [0, 1.5] },
      yaxis: { title: "H/C 比", range: [0, 3.0] },
    })
  );
}

function renderChemDescriptor() {
  const chem = state.data.chemistry;
  if (!chem || !chem.descriptors) return;
  const spec = chem.descriptors[state.chemDescKey];
  if (!spec) {
    showNoData("plot-chem-descriptor", "記述子データがありません");
    return;
  }
  const vis = selectedLibs(chem.libs);
  const x = binCenters(spec.edges);
  const traces = vis.map((lib) => {
    const h = spec.by_lib?.[lib];
    const med = h?.quantiles?.p50;
    const medTxt = Number.isFinite(med) ? ` (中央値 ${fmtNum(med, 2)})` : "";
    return {
      type: "scatter",
      mode: "lines",
      name: lib,
      x,
      y: yValuesFromHist(h),
      line: { color: libColor(lib), width: lib === "enveda-np-examples" ? 3 : 1.8 },
      hovertemplate: `<b>${escapeHtml(lib)}</b>${escapeHtml(medTxt)}<br>${escapeHtml(spec.label)}: %{x:.2f}<br>${yHoverSuffix()}<extra></extra>`,
    };
  });
  renderPlot(
    "plot-chem-descriptor",
    traces,
    baseLayout({
      showlegend: false,
      xaxis: { title: `${spec.label} (${spec.unit})` },
      yaxis: { title: yAxisLabelRateOrCount("metric_key") },
    })
  );
}

function renderChemistry() {
  const chem = state.data.chemistry;
  if (!chem) {
    showNoData("chemistry-body", "chemistry.json が見つからないか生成に失敗しました（データなし）");
    return;
  }
  const vis = selectedLibs(chem.libs);
  const ht = state.data.meta?.hidden_test;

  // 3a. ExactMolWt with hidden test band + median line
  const mw = chem.descriptors?.exact_mol_wt;
  if (mw && vis.length > 0) {
    const x = binCenters(mw.edges);
    const traces = vis.map((lib) => {
      const h = mw.by_lib?.[lib];
      const med = h?.quantiles?.p50;
      const medTxt = Number.isFinite(med) ? ` (中央値 ${fmtNum(med, 0)} Da)` : "";
      return {
        type: "scatter",
        mode: "lines",
        name: lib,
        x,
        y: yValuesFromHist(h),
        line: { color: libColor(lib), width: lib === "enveda-np-examples" ? 3 : 1.8 },
        hovertemplate: `<b>${escapeHtml(lib)}</b>${escapeHtml(medTxt)}<br>質量: %{x:.1f} Da<br>${yHoverSuffix()}<extra></extra>`,
      };
    });

    const htMin = ht?.monoisotopic_mass_min ?? 157;
    const htMax = ht?.monoisotopic_mass_max ?? 1159;
    const htMed = ht?.monoisotopic_mass_median ?? 348;

    renderPlot(
      "plot-chem-mass",
      traces,
      baseLayout({
        showlegend: false,
        margin: { t: 28 },
        xaxis: { title: "単同位体質量 ExactMolWt (Da)" },
        yaxis: { title: yAxisLabelRateOrCount("metric_key") },
        shapes: [
          {
            type: "rect",
            xref: "x",
            yref: "paper",
            x0: htMin,
            x1: htMax,
            y0: 0,
            y1: 1,
            fillcolor: isDark() ? "rgba(148, 163, 184, 0.14)" : "rgba(100, 116, 139, 0.12)",
            line: { width: 0 },
          },
          {
            type: "line",
            xref: "x",
            yref: "paper",
            x0: htMed,
            x1: htMed,
            y0: 0,
            y1: 1,
            line: { color: isDark() ? "#f8fafc" : "#1e293b", width: 2, dash: "dash" },
          },
        ],
        annotations: [
          {
            x: htMed,
            y: 1.03,
            xref: "x",
            yref: "paper",
            text: `hidden test 中央値 (${htMed} Da)`,
            showarrow: false,
            font: { size: 11 },
          },
        ],
      })
    );
  } else {
    showNoData("plot-chem-mass", "ライブラリを選択してください");
  }

  // 3b. Van Krevelen
  renderVanKrevelen();

  // 3c. Element presence grouped bars
  const elems = chem.elements || [];
  const elemTraces = vis.map((lib) => ({
    type: "bar",
    name: lib,
    x: elems,
    y:
      state.scaleMode === "count"
        ? chem.element_counts_by_lib?.[lib] || []
        : (chem.element_rates_by_lib?.[lib] || []).map((v) => v * 100),
    marker: { color: libColor(lib) },
    hovertemplate: `<b>${escapeHtml(lib)}</b><br>元素: %{x}<br>${yHoverSuffix()}<extra></extra>`,
  }));
  renderPlot(
    "plot-chem-elements",
    elemTraces,
    baseLayout({
      showlegend: false,
      barmode: "group",
      xaxis: { type: "category", title: "含有元素" },
      yaxis: { title: state.scaleMode === "count" ? "含有構造数 (metric_key)" : "含有構造の割合 (%)" },
    })
  );

  // 3d. Descriptor distribution
  renderChemDescriptor();

  // 3e. Substructure SMARTS heatmap
  const smarts = chem.smarts || [];
  if (vis.length === 0 || smarts.length === 0) {
    showNoData("plot-chem-smarts", "ライブラリを選択してください");
  } else {
    const yLabels = smarts.map((s) => s.label);
    const z = smarts.map((_, si) =>
      vis.map((lib) => {
        if (state.scaleMode === "count") return chem.smarts_counts_by_lib?.[lib]?.[si] ?? 0;
        return (chem.smarts_rates_by_lib?.[lib]?.[si] ?? 0) * 100;
      })
    );
    const custom = smarts.map((s, si) =>
      vis.map((lib) => [
        s.smarts,
        chem.smarts_counts_by_lib?.[lib]?.[si] ?? 0,
        (chem.smarts_rates_by_lib?.[lib]?.[si] ?? 0) * 100,
      ])
    );

    renderPlot(
      "plot-chem-smarts",
      [
        {
          type: "heatmap",
          x: vis,
          y: yLabels,
          z,
          customdata: custom,
          colorscale: isDark() ? "Viridis" : "YlGnBu",
          colorbar: compactColorbar(state.scaleMode === "count" ? "件数" : "割合 (%)"),
          hovertemplate:
            "%{y}<br>ライブラリ: %{x}<br>含有率: %{customdata[2]:.2f}% (%{customdata[1]:,} 件)" +
            "<br>SMARTS: %{customdata[0]}<extra></extra>",
        },
      ],
      baseLayout({
        margin: { t: 16, r: 16, b: 70, l: isNarrow() ? 16 : 195 },
        xaxis: { type: "category", tickangle: -28 },
        yaxis: { type: "category", autorange: "reversed", automargin: true, tickfont: { size: 10.5 } },
      })
    );
  }
}

// ---------------------------------------------------------------------------
// Section 4: Chemical Space (WebGL with automatic SVG scatter fallback)
// ---------------------------------------------------------------------------

function renderChemspace() {
  const cs = state.data.chemspace;
  if (!cs || !cs.points) {
    showNoData("chemspace-body", "chemspace.json が見つからないか生成に失敗しました（データなし）");
    return;
  }

  const titleEl = document.getElementById("chemspace-title");
  if (titleEl) {
    const mLabel = cs.method ? cs.method.toUpperCase() : "N/A";
    const glTag = hasWebGL() ? "" : ", SVG 描画";
    titleEl.textContent = `2D 化学空間マップ（${mLabel}, 全 ${fmtInt(cs.n_points)} 構造${glTag}）`;
  }

  const csLibs = cs.libs || [];
  let visMask = 0;
  csLibs.forEach((lib, idx) => {
    if (state.visibleLibs.has(lib)) visMask |= 1 << idx;
  });

  if (visMask === 0) {
    showNoData("plot-chemspace", "train ライブラリを選択してください");
    return;
  }

  const traceType = hasWebGL() ? "scattergl" : "scatter";
  const pts = cs.points;
  const n = cs.n_points || 0;
  const hasNp = Boolean(cs.has_np_score && pts.np_score);

  if (state.chemspaceColor === "lib") {
    const drawOrder = csLibs
      .map((lib, idx) => ({ lib, idx }))
      .filter(({ lib }) => state.visibleLibs.has(lib))
      .sort((a, b) => {
        if (a.lib === "enveda-np-examples") return 1;
        if (b.lib === "enveda-np-examples") return -1;
        return 0;
      });

    const byIdx = new Map(drawOrder.map((d) => [d.idx, { x: [], y: [], cd: [] }]));
    const visibleIdxList = csLibs
      .map((lib, idx) => (state.visibleLibs.has(lib) ? idx : -1))
      .filter((i) => i >= 0);

    for (let i = 0; i < n; i++) {
      const m = pts.lib_mask[i];
      if ((m & visMask) === 0) continue;
      let targetIdx = pts.lib_idx[i];
      if (!byIdx.has(targetIdx)) {
        targetIdx = visibleIdxList.find((idx) => (m & (1 << idx)) !== 0);
      }
      if (targetIdx === undefined) continue;
      const bucket = byIdx.get(targetIdx);
      bucket.x.push(pts.x[i]);
      bucket.y.push(pts.y[i]);
      bucket.cd.push([pts.mass[i], hasNp ? pts.np_score[i] : null, pts.n_rings[i]]);
    }

    const traces = drawOrder
      .map(({ lib, idx }) => {
        const b = byIdx.get(idx);
        if (!b || b.x.length === 0) return null;
        const isNpex = lib === "enveda-np-examples";
        return {
          type: traceType,
          mode: "markers",
          name: lib,
          x: b.x,
          y: b.y,
          customdata: b.cd,
          marker: {
            color: libColor(lib),
            size: isNpex ? 7 : 4,
            opacity: isNpex ? 0.95 : 0.55,
            line: isNpex ? { color: isDark() ? "#ffffff" : "#111827", width: 1 } : undefined,
          },
          hovertemplate: hasNp
            ? `<b>${escapeHtml(lib)}</b><br>質量: %{customdata[0]:.1f} Da<br>NP score: %{customdata[1]:.2f}<br>環の数: %{customdata[2]}<extra></extra>`
            : `<b>${escapeHtml(lib)}</b><br>質量: %{customdata[0]:.1f} Da<br>環の数: %{customdata[2]}<extra></extra>`,
        };
      })
      .filter(Boolean);

    renderPlot(
      "plot-chemspace",
      traces,
      baseLayout({
        showlegend: false,
        xaxis: { title: `${(cs.method || "dim").toUpperCase()} 1` },
        yaxis: { title: `${(cs.method || "dim").toUpperCase()} 2` },
      })
    );
  } else {
    const xs = [];
    const ys = [];
    const csVals = [];
    const cd = [];
    const mode = state.chemspaceColor;
    for (let i = 0; i < n; i++) {
      if ((pts.lib_mask[i] & visMask) === 0) continue;
      const cv =
        mode === "np_score" && hasNp
          ? pts.np_score[i]
          : mode === "n_rings"
            ? pts.n_rings[i]
            : pts.mass[i];
      if (cv === null || cv === undefined) continue;
      xs.push(pts.x[i]);
      ys.push(pts.y[i]);
      csVals.push(cv);
      cd.push([pts.mass[i], hasNp ? pts.np_score[i] : null, pts.n_rings[i]]);
    }
    if (xs.length === 0) {
      showNoData("plot-chemspace", "選択条件に一致するデータがありません");
      return;
    }
    const cbTitle =
      mode === "np_score" ? "NP score" : mode === "n_rings" ? "環の数" : "質量 (Da)";
    const markerSpec = {
      color: csVals,
      colorscale: mode === "np_score" ? divergingDiffColorscale() : "Viridis",
      size: 4.5,
      opacity: 0.72,
      colorbar: compactColorbar(cbTitle),
    };
    if (mode === "np_score") {
      markerSpec.cmid = 0;
    }
    renderPlot(
      "plot-chemspace",
      [
        {
          type: traceType,
          mode: "markers",
          x: xs,
          y: ys,
          customdata: cd,
          marker: markerSpec,
          hovertemplate: hasNp
            ? "質量: %{customdata[0]:.1f} Da<br>NP score: %{customdata[1]:.2f}<br>環の数: %{customdata[2]}<extra></extra>"
            : "質量: %{customdata[0]:.1f} Da<br>環の数: %{customdata[2]}<extra></extra>",
        },
      ],
      baseLayout({
        showlegend: false,
        xaxis: { title: `${(cs.method || "dim").toUpperCase()} 1` },
        yaxis: { title: `${(cs.method || "dim").toUpperCase()} 2` },
      })
    );
  }
}

// ---------------------------------------------------------------------------
// Section 5: Nearest Neighbors
// ---------------------------------------------------------------------------

function renderNeighbors() {
  const nb = state.data.neighbors;
  if (!nb) {
    showNoData("neighbors-body", "neighbors.json が見つからないか生成に失敗しました（データなし）");
    return;
  }

  const badgeWrap = document.getElementById("neighbors-npex-badges");
  if (badgeWrap) {
    const e180 = nb.npex_exact_in_enveda180;
    const pub = nb.npex_exact_in_public;
    badgeWrap.innerHTML = `
      <span class="info-badge">npex 同一 key ∈ enveda-180: <strong>${fmtInt(e180?.count)} / ${fmtInt(e180?.total)} (${fmtPct(e180?.rate, 1)})</strong></span>
      <span class="info-badge">npex 同一 key ∈ 公開ライブラリ: <strong>${fmtInt(pub?.count)} / ${fmtInt(pub?.total)} (${fmtPct(pub?.rate, 1)})</strong></span>
    `;
  }

  const vis = selectedLibs(nb.libs);
  const refData = nb.by_ref?.[state.neighborsRef];
  if (!refData || vis.length === 0) {
    showNoData("plot-neighbors-dist", "train ライブラリを選択してください");
    showNoData("plot-neighbors-rates", "train ライブラリを選択してください");
    return;
  }

  const x = binCenters(nb.edges);
  const distTraces = vis.map((lib) => {
    const d = refData[lib];
    const med = d?.quantiles?.p50;
    const medTxt = Number.isFinite(med) ? ` (中央値 ${fmtNum(med, 2)})` : "";
    return {
      type: "scatter",
      mode: "lines+markers",
      name: lib,
      x,
      y: yValuesFromHist(d),
      line: { color: libColor(lib), width: lib === "enveda-np-examples" ? 3 : 1.8 },
      marker: { size: lib === "enveda-np-examples" ? 6 : 4 },
      hovertemplate: `<b>${escapeHtml(lib)}</b>${escapeHtml(medTxt)}<br>Tanimoto: %{x:.2f}<br>${yHoverSuffix()}<extra></extra>`,
    };
  });

  renderPlot(
    "plot-neighbors-dist",
    distTraces,
    baseLayout({
      showlegend: false,
      xaxis: { title: "最大 Tanimoto 類似度 (Morgan r2, 2048 bit)", range: [0, 1] },
      yaxis: { title: yAxisLabelRateOrCount("構造") },
      shapes: [0.7, 0.85].map((vx) => ({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: vx,
        x1: vx,
        y0: 0,
        y1: 1,
        line: { color: isDark() ? "#94a3b8" : "#475569", width: 1.4, dash: "dot" },
      })),
    })
  );

  // Non-library series (T >= 0.70 vs T >= 0.85) -> top horizontal legend
  renderPlot(
    "plot-neighbors-rates",
    [
      {
        type: "bar",
        name: "T ≥ 0.70",
        x: vis,
        y: vis.map((l) => (refData[l]?.ge_070_rate ?? 0) * 100),
        marker: { color: vis.map((l) => libColor(l)) },
        hovertemplate: "<b>%{x}</b><br>T ≥ 0.70: %{y:.1f}%<extra></extra>",
      },
      {
        type: "bar",
        name: "T ≥ 0.85",
        x: vis,
        y: vis.map((l) => (refData[l]?.ge_085_rate ?? 0) * 100),
        marker: {
          color: vis.map((l) => hexToRgba(libColor(l), 0.45)),
          line: { color: vis.map((l) => libColor(l)), width: 1.5 },
        },
        hovertemplate: "<b>%{x}</b><br>T ≥ 0.85: %{y:.1f}%<extra></extra>",
      },
    ],
    baseLayout({
      showlegend: true,
      barmode: "group",
      xaxis: { type: "category", tickangle: -28 },
      yaxis: { title: "該当構造の割合 (%)", range: [0, 105] },
    })
  );
}

// ---------------------------------------------------------------------------
// Section 6: Acquisition Conditions
// ---------------------------------------------------------------------------

function renderStackedCategory(plotId, visLibs, cats, byLib) {
  if (!visLibs.length) {
    showNoData(plotId, "ライブラリを選択してください");
    return;
  }
  const traces = cats.map((cat, ci) => ({
    type: "bar",
    name: cat,
    x: visLibs,
    y: visLibs.map((l) => {
      const d = byLib?.[l];
      if (!d) return 0;
      return state.scaleMode === "count" ? d.counts[ci] : d.rates[ci] * 100;
    }),
    marker: { color: CATEGORICAL_PALETTE[ci % CATEGORICAL_PALETTE.length] },
    hovertemplate: `<b>%{x}</b><br>${escapeHtml(cat)}: ${yHoverSuffix()}<extra></extra>`,
  }));
  renderPlot(
    plotId,
    traces,
    baseLayout({
      showlegend: true,
      barmode: "stack",
      xaxis: { type: "category", tickangle: -28 },
      yaxis: { title: yAxisLabelRateOrCount("スペクトル") },
    })
  );
}

function renderLineHistOverlay(plotId, visLibs, edges, byLib, xTitle) {
  const x = binCenters(edges);
  const traces = visLibs
    .map((lib) => {
      const h = byLib?.[lib];
      if (!h || !h.n) return null;
      return {
        type: "scatter",
        mode: "lines",
        name: lib,
        x,
        y: yValuesFromHist(h),
        line: { color: libColor(lib), width: lib === "enveda-np-examples" ? 3 : 1.8 },
        hovertemplate: `<b>${escapeHtml(lib)}</b><br>%{x:.2f}<br>${yHoverSuffix()}<extra></extra>`,
      };
    })
    .filter(Boolean);
  renderPlot(
    plotId,
    traces,
    baseLayout({
      showlegend: false,
      xaxis: { title: xTitle },
      yaxis: { title: yAxisLabelRateOrCount("スペクトル") },
    })
  );
}

function renderAcquisition() {
  const acq = state.data.acquisition;
  if (!acq) {
    showNoData("acquisition-body", "acquisition.json が見つからないか生成に失敗しました（データなし）");
    return;
  }

  const visAll = selectedLibs(acq.libs);
  const visTrain = selectedLibs(acq.train_libs);

  if (state.acqAdductMode === "hidden") {
    renderStackedCategory(
      "plot-acq-adduct",
      visAll,
      acq.adduct_hidden_categories || [],
      acq.adduct_hidden_by_lib
    );
  } else {
    renderStackedCategory(
      "plot-acq-adduct",
      visAll,
      acq.adduct_top20_categories || [],
      acq.adduct_top20_by_lib
    );
  }

  renderStackedCategory(
    "plot-acq-ionmode",
    visAll,
    acq.ionization_mode_categories || [],
    acq.ionization_mode_by_lib
  );
  renderStackedCategory(
    "plot-acq-cecount",
    visAll,
    acq.ce_count_categories || [],
    acq.ce_count_by_lib
  );
  renderLineHistOverlay(
    "plot-acq-singlece",
    visAll,
    acq.single_ce_edges || [],
    acq.single_ce_by_lib,
    "単一衝突エネルギー CE (eV)"
  );
  renderStackedCategory(
    "plot-acq-ceunits",
    visAll,
    acq.ce_unit_categories || [],
    acq.ce_units_by_lib
  );
  renderLineHistOverlay(
    "plot-acq-peaks",
    visAll,
    acq.log_peaks_edges || [],
    acq.log_peaks_by_lib,
    "log10(ピーク数)"
  );
  renderLineHistOverlay(
    "plot-acq-bpi",
    visAll,
    acq.log_bpi_edges || [],
    acq.log_bpi_by_lib,
    "log10(base_peak_intensity)"
  );
  renderLineHistOverlay(
    "plot-acq-pmz",
    visAll,
    acq.precursor_mz_edges || [],
    acq.precursor_mz_by_lib,
    "precursor_mz (Da)"
  );

  const ppmByLib = acq.ppm_error_by_mode?.[state.acqPpmMode] || {};
  renderLineHistOverlay(
    "plot-acq-ppm",
    visTrain,
    acq.ppm_error_edges || [],
    ppmByLib,
    `precursor_error_ppm (${state.acqPpmMode}, ppm)`
  );

  // Delta m vs precursor_mz (median + IQR ribbon + electron mass dashed lines)
  const dmByLib = acq.delta_m_by_mode?.[state.acqPpmMode] || {};
  const dmX = binCenters(acq.delta_m_mz_edges || []);
  const dmTraces = [];
  const dmVals = []; // for a robust y range (a few sparse bins hold ±100 Da outliers)
  for (const lib of visTrain) {
    const d = dmByLib[lib];
    if (!d || !d.n_total) continue;
    const validIdx = dmX
      .map((_, i) => i)
      .filter((i) => d.p50[i] !== null && d.p25[i] !== null && d.p75[i] !== null);
    if (!validIdx.length) continue;

    const vx = validIdx.map((i) => dmX[i]);
    const vp25 = validIdx.map((i) => d.p25[i]);
    const vp50 = validIdx.map((i) => d.p50[i]);
    const vp75 = validIdx.map((i) => d.p75[i]);
    const col = libColor(lib);
    for (const v of [...vp25, ...vp75]) if (Math.abs(v) <= 0.02) dmVals.push(v);

    dmTraces.push({
      type: "scatter",
      mode: "lines",
      x: [...vx, ...vx.slice().reverse()],
      y: [...vp75, ...vp25.slice().reverse()],
      fill: "toself",
      fillcolor: hexToRgba(col, 0.14),
      line: { color: "transparent" },
      showlegend: false,
      hoverinfo: "skip",
    });
    dmTraces.push({
      type: "scatter",
      mode: "lines+markers",
      name: lib,
      x: vx,
      y: vp50,
      line: { color: col, width: lib === "enveda-np-examples" ? 3 : 2 },
      marker: { size: 4 },
      hovertemplate: `<b>${escapeHtml(lib)}</b><br>m/z: %{x:.0f} Da<br>Δm 中央値: %{y:.6f} Da<extra></extra>`,
    });
  }

  const me = acq.electron_mass_da ?? 0.0005486;
  const dmLo = Math.min(-me, ...dmVals);
  const dmHi = Math.max(me, ...dmVals);
  const dmPad = (dmHi - dmLo) * 0.08;
  renderPlot(
    "plot-acq-deltam",
    dmTraces,
    baseLayout({
      showlegend: false,
      xaxis: { title: "precursor_mz (Da, 50 Da bin)" },
      yaxis: {
        title: `Δm (Da, ${state.acqPpmMode})`,
        range: [dmLo - dmPad, dmHi + dmPad],
        tickformat: ".4f",
      },
      shapes: [me, -me].map((yv) => ({
        type: "line",
        xref: "paper",
        yref: "y",
        x0: 0,
        x1: 1,
        y0: yv,
        y1: yv,
        line: { color: isDark() ? "#f87171" : "#dc2626", width: 1.2, dash: "dash" },
      })),
    })
  );
}

// ---------------------------------------------------------------------------
// Section 7: Spectra Characteristics
// ---------------------------------------------------------------------------

function renderSpectraHeatmaps() {
  const sp = state.data.spectra;
  if (!sp) return;
  const mData = sp.by_mode?.[state.specMode];
  const vis = selectedLibs(sp.libs);
  if (!mData || !vis.length) {
    showNoData("plot-spec-nl", "データがありません");
    showNoData("plot-spec-diag", "データがありません");
    return;
  }

  // Neutral loss heatmap (known losses first, then NMS-filtered unknowns)
  const nlU = mData.neutral_loss_union;
  const nlItems = (nlU?.items || []).slice(0, state.specNlTopN);
  if (!nlItems.length) {
    showNoData("plot-spec-nl", "このイオン化モードの Neutral Loss データがありません");
  } else {
    const yLbl = nlItems.map((it) =>
      it.name ? `${it.mz.toFixed(2)} (${it.name})` : `${it.mz.toFixed(2)} Da`
    );
    const z = nlItems.map((_, ri) =>
      vis.map((lib) => (nlU.rates_by_lib?.[lib]?.[ri] ?? 0) * 100)
    );
    const custom = nlItems.map((it) =>
      vis.map(() => (it.known ? `${it.mz.toFixed(4)} Da (既知: ${it.name})` : `${it.mz.toFixed(2)} Da`))
    );
    renderPlot(
      "plot-spec-nl",
      [
        {
          type: "heatmap",
          x: vis,
          y: yLbl,
          z,
          customdata: custom,
          colorscale: isDark() ? "Inferno" : "YlOrRd",
          colorbar: compactColorbar("出現率 (%)"),
          hovertemplate: "Loss: %{customdata}<br>ライブラリ: %{x}<br>含むスペクトル割合: %{z:.2f}%<extra></extra>",
        },
      ],
      baseLayout({
        margin: { t: 16, r: 16, b: 70, l: isNarrow() ? 16 : 175 },
        xaxis: { type: "category", tickangle: -28 },
        yaxis: { type: "category", autorange: "reversed", automargin: true, tickfont: { size: 10.5 } },
      })
    );
  }

  // Diagnostic ions heatmap (NMS-filtered)
  const dgU = mData.diag_ion_union;
  const dgItems = (dgU?.items || []).slice(0, state.specDiagTopN);
  if (!dgItems.length) {
    showNoData("plot-spec-diag", "このイオン化モードの診断イオンデータがありません");
  } else {
    const yLbl = dgItems.map((it) => `m/z ${it.mz.toFixed(2)}`);
    const z = dgItems.map((_, ri) =>
      vis.map((lib) => (dgU.rates_by_lib?.[lib]?.[ri] ?? 0) * 100)
    );
    renderPlot(
      "plot-spec-diag",
      [
        {
          type: "heatmap",
          x: vis,
          y: yLbl,
          z,
          colorscale: isDark() ? "Viridis" : "YlGnBu",
          colorbar: compactColorbar("出現率 (%)"),
          hovertemplate: "%{y}<br>ライブラリ: %{x}<br>含むスペクトル割合: %{z:.2f}%<extra></extra>",
        },
      ],
      baseLayout({
        margin: { t: 16, r: 16, b: 70, l: isNarrow() ? 16 : 95 },
        xaxis: { type: "category", tickangle: -28 },
        yaxis: { type: "category", autorange: "reversed", automargin: true, tickfont: { size: 10.5 } },
      })
    );
  }
}

function renderMassDefect() {
  const sp = state.data.spectra;
  if (!sp) return;
  const mData = sp.by_mode?.[state.specMode];
  const edges = sp.mass_defect_edges;
  if (!mData || !edges) {
    showNoData("plot-spec-md", "データがありません");
    return;
  }
  const dA = mData.by_lib?.[state.mdLibA];
  if (!dA || !dA.n_spectra || !dA.mass_defect_2d) {
    showNoData("plot-spec-md", `${state.mdLibA} (${state.specMode}) のデータがありません`);
    return;
  }

  const x = binCenters(edges.mz);
  const y = binCenters(edges.defect);
  const zA = dA.mass_defect_2d;
  const dB = state.mdLibB ? mData.by_lib?.[state.mdLibB] : null;
  const isDiff = Boolean(dB && dB.n_spectra && dB.mass_defect_2d);

  let trace;
  if (isDiff) {
    const { z, maxAbs } = buildDiffMatrix(zA, dB.mass_defect_2d);
    const bound = maxAbs > 0 ? maxAbs : 1;
    trace = {
      type: "heatmap",
      x,
      y,
      z,
      colorscale: divergingDiffColorscale(),
      zmid: 0,
      zmin: -bound,
      zmax: bound,
      zsmooth: false,
      hovertemplate: `m/z: %{x:.0f} Da<br>defect: %{y:.2f} Da<br>${escapeHtml(state.mdLibA)} − ${escapeHtml(state.mdLibB)}: %{z:+.3f}%pt<extra></extra>`,
      colorbar: compactColorbar("差分 (%pt)"),
    };
  } else {
    const z = zA.map((row) => row.map((v) => (v > 0 ? v * 100 : null)));
    trace = {
      type: "heatmap",
      x,
      y,
      z,
      colorscale: sequentialDensityColorscale(),
      zsmooth: false,
      hovertemplate: "m/z: %{x:.0f} Da<br>defect: %{y:.2f} Da<br>強度割合: %{z:.3f}%<extra></extra>",
      colorbar: compactColorbar("強度割合 (%)"),
    };
  }

  renderPlot(
    "plot-spec-md",
    [trace],
    baseLayout({
      margin: { t: 16, r: 14, b: 48, l: 54 },
      xaxis: { title: "フラグメント m/z (Da)" },
      yaxis: { title: "Mass Defect (m/z − round(m/z), Da)", range: [-0.5, 0.5] },
    })
  );
}

function renderSpectra() {
  const sp = state.data.spectra;
  if (!sp) {
    showNoData("spectra-body", "spectra.json が見つからないか生成に失敗しました（データなし）");
    return;
  }
  const mData = sp.by_mode?.[state.specMode];
  const vis = selectedLibs(sp.libs);
  const activeVis = vis.filter((l) => (mData?.by_lib?.[l]?.n_spectra || 0) > 0);

  if (!mData || !activeVis.length) {
    [
      "plot-spec-entropy",
      "plot-spec-pk001",
      "plot-spec-cum90",
      "plot-spec-precrate",
      "plot-spec-precint",
      "plot-spec-maxratio",
      "plot-spec-nl",
      "plot-spec-diag",
      "plot-spec-md",
      "plot-spec-ce-ent",
      "plot-spec-ce-pk",
    ].forEach((id) => showNoData(id, `${state.specMode} モードの表示データがありません`));
    return;
  }

  const byLib = mData.by_lib;
  const pickField = (field) => Object.fromEntries(activeVis.map((l) => [l, byLib[l]?.[field]]));

  renderLineHistOverlay(
    "plot-spec-entropy",
    activeVis,
    sp.hist_edges.entropy,
    pickField("entropy"),
    "スペクトルエントロピー (nats)"
  );
  renderLineHistOverlay(
    "plot-spec-pk001",
    activeVis,
    sp.hist_edges.n_peaks_ge001,
    pickField("n_peaks_ge001"),
    "ピーク数 (相対強度 ≥ 0.01)"
  );
  renderLineHistOverlay(
    "plot-spec-cum90",
    activeVis,
    sp.hist_edges.n_peaks_cum90,
    pickField("n_peaks_cum90"),
    "累積強度 90% 到達ピーク数"
  );

  renderPlot(
    "plot-spec-precrate",
    [
      {
        type: "bar",
        x: activeVis,
        y: activeVis.map((l) => (byLib[l]?.precursor_present_rate ?? 0) * 100),
        marker: { color: activeVis.map((l) => libColor(l)) },
        hovertemplate: "<b>%{x}</b><br>precursor ピーク存在率: %{y:.1f}%<extra></extra>",
      },
    ],
    baseLayout({
      showlegend: false,
      xaxis: { type: "category", tickangle: -28 },
      yaxis: { title: "存在率 (%)", range: [0, 105] },
    })
  );

  renderLineHistOverlay(
    "plot-spec-precint",
    activeVis,
    sp.hist_edges.precursor_rel_int,
    pickField("precursor_rel_int"),
    "precursor ピーク相対強度"
  );
  renderLineHistOverlay(
    "plot-spec-maxratio",
    activeVis,
    sp.hist_edges.max_frag_ratio,
    pickField("max_frag_ratio"),
    "最大フラグメント m/z / precursor_mz"
  );

  renderSpectraHeatmaps();
  renderMassDefect();

  // CE bands: category axis + grouped bars by library
  const bands = sp.ce_bands || [];
  const ceEntTraces = activeVis.map((lib) => ({
    type: "bar",
    name: lib,
    x: bands,
    y: bands.map((b) => byLib[lib]?.ce_band_stats?.[b]?.entropy_median ?? null),
    marker: { color: libColor(lib) },
    hovertemplate: `<b>${escapeHtml(lib)}</b><br>CE 帯: %{x} eV<br>エントロピー中央値: %{y:.2f} nats<extra></extra>`,
  }));
  renderPlot(
    "plot-spec-ce-ent",
    ceEntTraces,
    baseLayout({
      showlegend: false,
      barmode: "group",
      xaxis: {
        type: "category",
        categoryorder: "array",
        categoryarray: bands,
        title: "単一 CE 帯 (eV)",
      },
      yaxis: { title: "スペクトルエントロピー中央値 (nats)" },
    })
  );

  const cePkTraces = activeVis.map((lib) => ({
    type: "bar",
    name: lib,
    x: bands,
    y: bands.map((b) => byLib[lib]?.ce_band_stats?.[b]?.n_peaks_ge001_median ?? null),
    marker: { color: libColor(lib) },
    hovertemplate: `<b>${escapeHtml(lib)}</b><br>CE 帯: %{x} eV<br>ピーク数中央値: %{y:.1f}<extra></extra>`,
  }));
  renderPlot(
    "plot-spec-ce-pk",
    cePkTraces,
    baseLayout({
      showlegend: false,
      barmode: "group",
      xaxis: {
        type: "category",
        categoryorder: "array",
        categoryarray: bands,
        title: "単一 CE 帯 (eV)",
      },
      yaxis: { title: "ピーク数 (強度 ≥ 0.01) 中央値" },
    })
  );
}

// ---------------------------------------------------------------------------
// Section 8: Cross-Library Cosine Similarity
// ---------------------------------------------------------------------------

function renderCrosslib() {
  const cl = state.data.crosslib;
  if (!cl) {
    showNoData("crosslib-body", "crosslib.json が見つからないか生成に失敗しました（データなし）");
    return;
  }

  const mode = state.crossAdductMode;
  const visPartners = selectedLibs(cl.partner_libs || []);
  const vsLib = cl.npex_vs_lib?.[mode] || {};

  const boxTraces = [];
  for (const lib of visPartners) {
    const d = vsLib[lib];
    const q = d?.quantiles;
    if (!d || !d.n_spectra || !q || q.p50 === null) continue;
    const col = libColor(lib);
    boxTraces.push({
      type: "box",
      name: `${lib} (n=${d.n_spectra})`,
      x: [lib],
      q1: [q.p25],
      median: [q.p50],
      q3: [q.p75],
      lowerfence: [q.p5],
      upperfence: [q.p95],
      marker: { color: col },
      line: { color: col, width: 2 },
      fillcolor: hexToRgba(col, 0.28),
      boxpoints: false,
    });
  }

  const baseNpex = cl.within_lib_baseline?.npex_same_adduct;
  if (baseNpex?.n_pairs && baseNpex.quantiles?.p50 !== null) {
    const col = libColor("enveda-np-examples");
    boxTraces.push({
      type: "box",
      name: `参考: npex 内 (n=${baseNpex.n_pairs})`,
      x: ["参考: npex 内"],
      q1: [baseNpex.quantiles.p25],
      median: [baseNpex.quantiles.p50],
      q3: [baseNpex.quantiles.p75],
      lowerfence: [baseNpex.quantiles.p5],
      upperfence: [baseNpex.quantiles.p95],
      marker: { color: col },
      line: { color: col, width: 2.5 },
      fillcolor: hexToRgba(col, 0.2),
      boxpoints: false,
    });
  }
  const baseE180 = cl.within_lib_baseline?.enveda180_same_adduct;
  if (baseE180?.n_pairs && baseE180.quantiles?.p50 !== null) {
    const col = libColor("enveda-180");
    boxTraces.push({
      type: "box",
      name: `参考: enveda-180 内 (n=${baseE180.n_pairs})`,
      x: ["参考: e180 内"],
      q1: [baseE180.quantiles.p25],
      median: [baseE180.quantiles.p50],
      q3: [baseE180.quantiles.p75],
      lowerfence: [baseE180.quantiles.p5],
      upperfence: [baseE180.quantiles.p95],
      marker: { color: col },
      line: { color: col, width: 2.5 },
      fillcolor: hexToRgba(col, 0.2),
      boxpoints: false,
    });
  }

  renderPlot(
    "plot-cross-box",
    boxTraces,
    baseLayout({
      showlegend: false,
      xaxis: { type: "category", tickangle: -28 },
      yaxis: { title: "最大 cosine 類似度", range: [0, 1.05] },
    })
  );

  // |ΔCE| band median cosine (explicit category x-axis)
  const dceBands = cl.delta_ce_bands || [];
  const dceData = cl.delta_ce?.[mode];
  const dceTraces = [];
  if (dceData?.overall) {
    const ov = dceData.overall;
    const validB = dceBands.filter((b) => ov[b]?.p50 !== null && ov[b]?.n_pairs > 0);
    if (validB.length) {
      dceTraces.push({
        type: "scatter",
        mode: "lines",
        x: [...validB, ...validB.slice().reverse()],
        y: [
          ...validB.map((b) => ov[b].p75),
          ...validB.slice().reverse().map((b) => ov[b].p25),
        ],
        fill: "toself",
        fillcolor: isDark() ? "rgba(226, 232, 240, 0.14)" : "rgba(30, 41, 59, 0.10)",
        line: { color: "transparent" },
        showlegend: false,
        hoverinfo: "skip",
      });
      dceTraces.push({
        type: "scatter",
        mode: "lines+markers",
        name: "全体合算",
        x: validB,
        y: validB.map((b) => ov[b].p50),
        line: { color: isDark() ? "#f8fafc" : "#0f172a", width: 3 },
        marker: { size: 7 },
        hovertemplate: "<b>全体合算</b><br>|ΔCE|: %{x} eV<br>cosine 中央値: %{y:.3f}<extra></extra>",
      });
    }
  }
  for (const lib of visPartners) {
    const bl = dceData?.by_lib?.[lib];
    if (!bl) continue;
    const ys = dceBands.map((b) => (bl[b]?.n_pairs > 0 ? bl[b].p50 : null));
    if (ys.every((v) => v === null)) continue;
    dceTraces.push({
      type: "scatter",
      mode: "lines+markers",
      name: lib,
      x: dceBands,
      y: ys,
      line: { color: libColor(lib), width: 1.8 },
      marker: { size: 5 },
      connectgaps: false,
      hovertemplate: `<b>${escapeHtml(lib)}</b><br>|ΔCE|: %{x} eV<br>cosine 中央値: %{y:.3f}<extra></extra>`,
    });
  }
  renderPlot(
    "plot-cross-dce",
    dceTraces,
    baseLayout({
      showlegend: false,
      xaxis: {
        type: "category",
        categoryorder: "array",
        categoryarray: dceBands,
        title: "|ΔCE| 帯 (eV)",
      },
      yaxis: { title: "cosine 類似度 中央値", range: [0, 1.05] },
    })
  );

  // npex composition (category bar for spectra per key; clean truncated horizontal bars for combos)
  const comp = cl.npex_composition;
  const compDesc = document.getElementById("desc-cross-comp");
  if (compDesc && comp) {
    compDesc.innerHTML =
      `<code>enveda-np-examples</code>（${fmtInt(comp.n_keys)} 構造・${fmtInt(comp.n_spectra)} スペクトル）の分子あたり本数` +
      `（最小 ${fmtInt(comp.spectra_per_key_min)}、中央値 ${fmtNum(comp.spectra_per_key_median, 1)}、最大 ${fmtInt(comp.spectra_per_key_max)} 本）と、adduct / CE 組み合わせ上位 15 パターンです。`;
  }

  if (comp && comp.n_keys > 0) {
    const npexCol = libColor("enveda-np-examples");
    const npexBins = comp.spectra_per_key_bins || [];
    renderPlot(
      "plot-cross-spk",
      [
        {
          type: "bar",
          x: npexBins,
          y:
            state.scaleMode === "count"
              ? comp.spectra_per_key_counts
              : comp.spectra_per_key_rates.map((v) => v * 100),
          marker: { color: npexCol },
          hovertemplate: `<b>enveda-np-examples</b><br>本数: %{x}<br>${yHoverSuffix()}<extra></extra>`,
        },
      ],
      baseLayout({
        showlegend: false,
        title: { text: "1 分子あたりスペクトル数", font: { size: 12.5 } },
        margin: { t: 34, r: 14, b: 48, l: 50 },
        xaxis: {
          type: "category",
          categoryorder: "array",
          categoryarray: npexBins,
          title: "本数 / metric_key",
        },
        yaxis: { title: yAxisLabelRateOrCount("構造") },
      })
    );

    const adTop = comp.adduct_combos_top15 || [];
    const adFmt = formatComboLabels(
      adTop.map((x) => x.pattern),
      isNarrow() ? 28 : 40
    );
    renderPlot(
      "plot-cross-adcombo",
      [
        {
          type: "bar",
          orientation: "h",
          y: adFmt.displayLabels,
          x: adTop.map((x) => (state.scaleMode === "count" ? x.count : x.rate * 100)),
          customdata: adFmt.fullLabels,
          marker: { color: "#2563EB" },
          hovertemplate:
            state.scaleMode === "count"
              ? "%{customdata}<br>構造数: %{x:,}<extra></extra>"
              : "%{customdata}<br>割合: %{x:.1f}%<extra></extra>",
        },
      ],
      baseLayout({
        showlegend: false,
        title: { text: "adduct 組み合わせ (上位 15)", font: { size: 12.5 } },
        margin: { t: 34, r: 16, b: 44, l: 16 },
        xaxis: { title: yAxisLabelRateOrCount("構造") },
        yaxis: {
          type: "category",
          autorange: "reversed",
          automargin: true,
          tickfont: { size: 10.5 },
        },
      })
    );

    const ceTop = comp.ce_combos_top15 || [];
    const ceFmt = formatComboLabels(
      ceTop.map((x) => x.pattern),
      isNarrow() ? 28 : 40
    );
    renderPlot(
      "plot-cross-cecombo",
      [
        {
          type: "bar",
          orientation: "h",
          y: ceFmt.displayLabels,
          x: ceTop.map((x) => (state.scaleMode === "count" ? x.count : x.rate * 100)),
          customdata: ceFmt.fullLabels,
          marker: { color: "#10B981" },
          hovertemplate:
            state.scaleMode === "count"
              ? "%{customdata}<br>構造数: %{x:,}<extra></extra>"
              : "%{customdata}<br>割合: %{x:.1f}%<extra></extra>",
        },
      ],
      baseLayout({
        showlegend: false,
        title: { text: "CE 組み合わせ (上位 15)", font: { size: 12.5 } },
        margin: { t: 34, r: 16, b: 44, l: 16 },
        xaxis: { title: yAxisLabelRateOrCount("構造") },
        yaxis: {
          type: "category",
          autorange: "reversed",
          automargin: true,
          tickfont: { size: 10.5 },
        },
      })
    );
  } else {
    showNoData("plot-cross-spk", "npex データなし");
    showNoData("plot-cross-adcombo", "npex データなし");
    showNoData("plot-cross-cecombo", "npex データなし");
  }
}

// ---------------------------------------------------------------------------
// Footer: Meta Info
// ---------------------------------------------------------------------------

function renderMeta() {
  const meta = state.data.meta;
  const wrap = document.getElementById("meta-body");
  if (!wrap) return;
  if (!meta) {
    showNoData(wrap, "meta.json が見つかりません（データなし）");
    return;
  }

  const stageRows = Object.entries(meta.stage_seconds || {})
    .map(([k, v]) => `<li><span>${escapeHtml(k)}</span><strong>${fmtNum(v, 2)} s</strong></li>`)
    .join("");
  const sampRows = Object.entries(meta.sample_counts?.spectra_sampled_by_lib || {})
    .map(([k, v]) => `<li><span>${escapeHtml(k)}</span><strong>${fmtInt(v)}</strong></li>`)
    .join("");

  const errs = meta.errors || [];
  const errHtml =
    errs.length === 0
      ? `<div class="status-ok">エラーなし（全段正常完了）</div>`
      : errs
          .map(
            (e) =>
              `<div class="status-err"><strong>${escapeHtml(e.stage)}</strong>: ${escapeHtml(e.error)}</div>`
          )
          .join("");

  wrap.innerHTML = `
    <div class="meta-grid">
      <div class="meta-box">
        <h4>実行情報</h4>
        <ul class="meta-list">
          <li><span>生成日時 (UTC)</span><strong>${escapeHtml(meta.generated_at || "-")}</strong></li>
          <li><span>総所要時間</span><strong>${fmtNum(meta.total_seconds, 1)} s</strong></li>
          <li><span>RDKit</span><strong>${escapeHtml(meta.rdkit_version || "-")}</strong></li>
          <li><span>2D 埋め込み手法</span><strong>${escapeHtml(meta.embedding_method || "-")}</strong></li>
          <li><span>NP-likeness score</span><strong>${meta.np_score_available ? "有効" : "省略"}</strong></li>
          <li><span>quick モード</span><strong>${meta.quick_mode ? "ON (サンプル確認用)" : "OFF (本番フル)"}</strong></li>
        </ul>
      </div>
      <div class="meta-box">
        <h4>段ごとの所要時間</h4>
        <ul class="meta-list">${stageRows || "<li>-</li>"}</ul>
      </div>
      <div class="meta-box">
        <h4>スペクトルサンプル数 (Stage 7)</h4>
        <ul class="meta-list">${sampRows || "<li>-</li>"}</ul>
      </div>
      <div class="meta-box">
        <h4>エラー記録</h4>
        ${errHtml}
      </div>
    </div>
  `;
}

// ---------------------------------------------------------------------------
// Orchestration
// ---------------------------------------------------------------------------

function renderAllDataSections() {
  renderOverview();
  renderOverlap();
  renderChemistry();
  renderChemspace();
  renderNeighbors();
  renderAcquisition();
  renderSpectra();
  renderCrosslib();
}

async function init() {
  const entries = await Promise.all(
    DATA_FILES.map(async (name) => [name, await fetchJson(name)])
  );
  for (const [name, payload] of entries) {
    state.data[name] = payload;
  }

  renderFindings();

  const meta = state.data.meta;
  const banner = document.getElementById("global-banner");

  if (!meta) {
    if (banner) {
      banner.classList.remove("hidden");
      banner.classList.add("warn");
      banner.innerHTML =
        "<code>docs/data/meta.json</code> が見つかりません。ローカル確認用データを作るには " +
        "<code>uv run python scripts/make_sample_data.py</code> を実行してください。";
    }
  } else {
    state.trainLibs = meta.libs || [];
    state.allLibs = meta.all_libs || meta.libs || [];
    state.libColors = { ...(meta.lib_colors || {}) };
    const defVis = meta.default_visible_libs?.length ? meta.default_visible_libs : state.allLibs;
    state.defaultVisible = new Set(defVis);
    state.visibleLibs = new Set(defVis);

    if (meta.quick_mode && banner) {
      banner.classList.remove("hidden");
      banner.innerHTML =
        "現在表示中のデータは <code>--quick</code> モードで生成されたサンプル（または縮小集計）です。実データへ置き換えるには Kaggle 出力 JSON を <code>docs/data/</code> に配置してください。";
    }
  }

  // Fallback lib list if meta.json missing but overview/acquisition exists
  if (state.allLibs.length === 0) {
    const inferred = state.data.acquisition?.libs || state.data.overview?.libs || [];
    state.allLibs = inferred;
    state.trainLibs = inferred.filter((l) => l !== "test(example)");
    state.defaultVisible = new Set(inferred);
    state.visibleLibs = new Set(inferred);
  }

  // Guarantee identical fixed color between top library chips and every chart
  state.allLibs.forEach((lib, i) => {
    if (!state.libColors[lib]) {
      state.libColors[lib] = FALLBACK_COLORS[i % FALLBACK_COLORS.length];
    }
  });

  buildLibraryCheckboxes();
  populateSelectOptions();
  wireGlobalControls();
  renderAllDataSections();
  renderMeta();
}

init();
