let APP_DATA = null;
let INDIA_GEO_LATLON = null;
let REGIME_MAP = {};
let LEAFLET_MAP = null;
let GEO_LAYER = null;
let PIN_LAYER = null;
let MAP_OVERLAY = "regime"; // "regime" or "exposure"

let DRAWER_CHART = null;
let TREND_CHART = null;
let CENTROID_CHART = null;
let PCA_CHART = null;
let SIL_CHART = null;
let HIDDEN_CHART = null;

const PRESETS = {
  rajasthan: { tmean: 35.4, tmax: 43.2, app: 42.1, rh: 24, wind: 3.1, wb: 20.4 },
  westbengal: { tmean: 31.5, tmax: 37.2, app: 44.8, rh: 76, wind: 2.1, wb: 27.4 },
  maharashtra: { tmean: 31.8, tmax: 38.4, app: 40.9, rh: 52, wind: 2.4, wb: 23.8 },
  himachal: { tmean: 11.2, tmax: 17.5, app: 15.8, rh: 58, wind: 2.2, wb: 7.4 },
};

const GEO_NAME_ALIAS = {
  "Andaman and Nicobar": "Andaman and Nicobar Islands",
  "Arunanchal Pradesh": "Arunachal Pradesh",
  "NCT of Delhi": "Delhi",
  "Dadara and Nagar Havelli": "Dadra and Nagar Haveli and Daman and Diu",
  "Daman and Diu": "Dadra and Nagar Haveli and Daman and Diu",
};

const TAB_HEADINGS = {
  overview: "India Satellite Heat Stress Regime & Population Exposure Map",
  regimes: "Discovered Regimes, 2D PCA Cluster Plot & Silhouette Analysis",
  outcomes: "Health-Outcome Separation & Fixed 40°C Baseline Gap",
  simulator: "Live 7-Day City Forecast & Early Warning Classifier",
  explorer: "State-Year Regime & Mortality Explorer (2013–2022)",
};

function regimeColor(name) {
  return REGIME_MAP[name]?.color || "#0284c7";
}

function exposureColor(rate) {
  if (rate === null || rate === undefined || Number.isNaN(rate)) return "#94a3b8";
  if (rate >= 0.4) return "#991b1b";
  if (rate >= 0.15) return "#dc2626";
  if (rate >= 0.05) return "#ea580c";
  if (rate >= 0.01) return "#f59e0b";
  return "#0ea5e9";
}

function fmt(val, dec = 2) {
  if (val === null || val === undefined || Number.isNaN(val)) return "Missing";
  return Number(val).toFixed(dec);
}

// Vertical Sidebar Tab Switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const tabId = btn.dataset.tab;
    document.getElementById(`tab-${tabId}`).classList.add("active");
    document.getElementById("page-heading").textContent = TAB_HEADINGS[tabId] || "";
    if (tabId === "overview" && LEAFLET_MAP) {
      setTimeout(() => LEAFLET_MAP.invalidateSize(), 120);
    }
  });
});

async function init() {
  const [dataRes, geoRes] = await Promise.all([
    fetch("/api/data"),
    fetch("/india_states_latlon.geojson"),
  ]);
  APP_DATA = await dataRes.json();
  INDIA_GEO_LATLON = await geoRes.json();

  APP_DATA.regimes.forEach((r) => {
    REGIME_MAP[r.name] = r;
  });

  renderKPIs();
  populateSelectors();
  initSatelliteMap();
  renderAnnualTrend();
  renderRegimeCards();
  renderPcaScatter();
  renderSilhouettePlot();
  renderCentroidChart();
  renderValidationTables();
  renderOutcomesAndBaseline();
  renderExplorerTable();

  const topState = [...APP_DATA.state_profiles].sort(
    (a, b) => (b.total_deaths_2013_2022 || 0) - (a.total_deaths_2013_2022 || 0)
  )[0];
  if (topState) selectStateDrawer(topState);

  runClassify();
  fetchSevenDayForecast();

  const urlTab = new URLSearchParams(window.location.search).get("tab");
  if (urlTab) {
    const targetBtn = document.querySelector(`.tab-btn[data-tab="${urlTab}"]`);
    if (targetBtn) targetBtn.click();
  }
}

function renderKPIs() {
  const v = APP_DATA.validation;
  const bc = v.baseline_comparison;
  const kpis = [
    {
      label: "Discovered Regimes",
      value: `k = ${v.selected_k}`,
      sub: `${v.daily_rows.toLocaleString()} daily rows`,
      color: "#0284c7",
    },
    {
      label: "Silhouette Score",
      value: v.k_sweep.find((r) => r.k === v.selected_k).silhouette.toFixed(4),
      sub: "Best separation (k = 3–6)",
      color: "#059669",
    },
    {
      label: "Stability (ARI)",
      value: v.stability.bootstrap_ari_mean.toFixed(3),
      sub: `Temporal split: ${v.stability.temporal_split_ari.toFixed(3)}`,
      color: "#0284c7",
    },
    {
      label: "Outcome Separation",
      value: `H = ${v.outcome_separation.kruskal_wallis_deaths_H.toFixed(1)}`,
      sub: `p = ${v.outcome_separation.kruskal_wallis_deaths_p.toExponential(2)}`,
      color: "#ea580c",
    },
    {
      label: "Missed by 40°C Rule",
      value: `${bc.pct_high_stress_missed_by_40c}%`,
      sub: `${bc.high_stress_days_below_40c.toLocaleString()} days < 40°C`,
      color: "#dc2626",
    },
  ];

  document.getElementById("kpi-grid").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value" style="color:${k.color}">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
    )
    .join("");
}

function populateSelectors() {
  const years = [...new Set(APP_DATA.annual_trends.map((a) => a.year))];
  const mapSel = document.getElementById("map-year-select");
  const expSel = document.getElementById("exp-year");
  years.forEach((y) => {
    mapSel.insertAdjacentHTML("beforeend", `<option value="${y}">${y}</option>`);
    expSel.insertAdjacentHTML("beforeend", `<option value="${y}">${y}</option>`);
  });
  mapSel.addEventListener("change", updateSatelliteLayers);
  expSel.addEventListener("change", renderExplorerTable);
  document.getElementById("exp-search").addEventListener("input", renderExplorerTable);

  const fcSel = document.getElementById("forecast-state-select");
  APP_DATA.state_profiles.forEach((sp) => {
    const selected = sp.state_ut === "West Bengal" ? "selected" : "";
    fcSel.insertAdjacentHTML(
      "beforeend",
      `<option value="${sp.state_ut}" ${selected}>${sp.state_ut} (${sp.location})</option>`
    );
  });
}

function setMapOverlay(mode) {
  MAP_OVERLAY = mode;
  document.getElementById("ov-regime").classList.toggle("active", mode === "regime");
  document.getElementById("ov-exposure").classList.toggle("active", mode === "exposure");
  updateSatelliteLayers();
}

function initSatelliteMap() {
  LEAFLET_MAP = L.map("india-map", {
    zoomControl: true,
    minZoom: 3,
    maxZoom: 10,
  }).setView([22.2, 80.5], 4.5);

  // Local bundled + Esri Satellite Imagery (100% real satellite terrain, zero API key)
  L.tileLayer("/sat_tiles/{z}/{x}/{y}.jpg", {
    attribution: "Satellite Imagery &copy; Esri / Earthstar Geographics",
    minZoom: 3,
    maxZoom: 10,
  }).addTo(LEAFLET_MAP);

  PIN_LAYER = L.layerGroup().addTo(LEAFLET_MAP);
  updateSatelliteLayers();
}

function updateSatelliteLayers() {
  const legendEl = document.getElementById("map-legend");
  if (MAP_OVERLAY === "regime") {
    legendEl.innerHTML = APP_DATA.regimes
      .map(
        (r) =>
          `<span class="legend-item"><span class="dot" style="background:${r.color}"></span>${r.name}</span>`
      )
      .join("");
    document.getElementById("map-subtitle").textContent =
      "Esri Satellite Terrain + State Regime Overlay · Click any state or pin";
  } else {
    legendEl.innerHTML = [
      ["#0ea5e9", "< 0.01 / 100k (Low)"],
      ["#f59e0b", "0.01–0.05 / 100k"],
      ["#ea580c", "0.05–0.15 / 100k"],
      ["#dc2626", "0.15–0.40 / 100k"],
      ["#991b1b", "≥ 0.40 / 100k (Severe)"],
      ["#94a3b8", "Missing Pop/Death Boundary"],
    ]
      .map(
        ([c, lbl]) =>
          `<span class="legend-item"><span class="dot" style="background:${c}"></span>${lbl}</span>`
      )
      .join("");
    document.getElementById("map-subtitle").textContent =
      "Population Exposure Overlay (NCRB Heat Deaths per 100k, 2011 Census Denominator)";
  }

  if (!LEAFLET_MAP) return;
  if (GEO_LAYER) LEAFLET_MAP.removeLayer(GEO_LAYER);
  PIN_LAYER.clearLayers();

  const yr = document.getElementById("map-year-select").value;
  const stateByName = {};
  APP_DATA.state_profiles.forEach((sp) => {
    stateByName[sp.state_ut] = sp;
  });

  const getStateMetrics = (sp) => {
    let dom = sp.dominant_stress_regime;
    let deaths = sp.total_deaths_2013_2022;
    let rate = sp.mean_rate_per_100k;
    let highDays = sp.high_stress_days_10y;
    let rec = null;

    if (yr !== "all") {
      rec = APP_DATA.state_year_records.find(
        (r) => r.state_ut === sp.state_ut && String(r.year) === String(yr)
      );
      if (rec) {
        dom = rec.dominant_stress_regime;
        deaths = rec.heat_sun_stroke_deaths;
        rate = rec.heat_sun_stroke_deaths_per_100k_2011_population;
        highDays = rec.high_stress_days;
      }
    }
    return { dom, deaths, rate, highDays, rec };
  };

  GEO_LAYER = L.geoJSON(INDIA_GEO_LATLON, {
    style: (feat) => {
      const dsName = GEO_NAME_ALIAS[feat.properties.name] || feat.properties.name;
      const sp = stateByName[dsName];
      if (!sp) {
        return { fillColor: "#94a3b8", fillOpacity: 0.08, color: "#e0f2fe", weight: 1.5 };
      }
      const m = getStateMetrics(sp);
      const fillColor = MAP_OVERLAY === "regime" ? regimeColor(m.dom) : exposureColor(m.rate);
      return {
        fillColor,
        fillOpacity: MAP_OVERLAY === "regime" ? 0.14 : 0.36,
        color: "#e0f2fe",
        weight: 1.8,
        opacity: 0.95,
      };
    },
    onEachFeature: (feat, layer) => {
      const dsName = GEO_NAME_ALIAS[feat.properties.name] || feat.properties.name;
      const sp = stateByName[dsName];
      if (!sp) return;
      const m = getStateMetrics(sp);
      layer.bindTooltip(
        `<strong>${sp.state_ut}</strong> (${sp.location})<br/>Regime: <b>${m.dom}</b><br/>Deaths/100k: <b>${m.rate !== null && m.rate !== undefined ? Number(m.rate).toFixed(3) : "Missing"}</b><br/>NCRB Deaths: ${m.deaths ?? "Missing"}`
      );
      layer.on("mouseover", () => layer.setStyle({ fillOpacity: 0.42, weight: 3.0, color: "#38bdf8" }));
      layer.on("mouseout", () => GEO_LAYER.resetStyle(layer));
      layer.on("click", () => selectStateDrawer(sp, m.rec));
    },
  }).addTo(LEAFLET_MAP);

  const SHORT_STATE_LABEL = {
    "Andaman and Nicobar Islands": "Andaman & Nicobar",
    "Dadra and Nagar Haveli and Daman and Diu": "DNH & DD",
    "Jammu and Kashmir": "J&K",
    "Arunachal Pradesh": "Arunachal",
    "Himachal Pradesh": "Himachal",
    "Madhya Pradesh": "Madhya Pradesh",
    "Uttar Pradesh": "Uttar Pradesh",
    "Andhra Pradesh": "Andhra Pradesh",
  };

  // Add glowing state/city markers + light clickable state name labels on top of satellite terrain
  APP_DATA.state_profiles.forEach((sp) => {
    const m = getStateMetrics(sp);
    const fillColor = MAP_OVERLAY === "regime" ? regimeColor(m.dom) : exposureColor(m.rate);
    const radius = m.deaths ? Math.max(5.5, Math.min(12, 4.8 + Math.sqrt(m.deaths) * 0.18)) : 5;
    const pin = L.circleMarker([sp.latitude, sp.longitude], {
      radius,
      color: "#ffffff",
      weight: 1.8,
      fillColor,
      fillOpacity: 0.95,
    });
    pin.bindTooltip(
      `<strong>${sp.state_ut}</strong> — ${sp.location}<br/>Regime: <b>${m.dom}</b><br/>NCRB Deaths: <b>${m.deaths !== null && m.deaths !== undefined ? Number(m.deaths).toLocaleString() : "Missing"}</b><br/>Deaths/100k: ${m.rate !== null && m.rate !== undefined ? Number(m.rate).toFixed(3) : "Missing"}`
    );
    pin.on("click", () => selectStateDrawer(sp, m.rec));
    pin.addTo(PIN_LAYER);

    const lblText = SHORT_STATE_LABEL[sp.state_ut] || sp.state_ut;
    const labelMarker = L.marker([sp.latitude, sp.longitude], {
      icon: L.divIcon({
        className: "state-map-label",
        html: `<span>${lblText}</span>`,
        iconSize: null,
      }),
    });
    labelMarker.on("click", () => selectStateDrawer(sp, m.rec));
    labelMarker.addTo(PIN_LAYER);
  });
}

function selectStateDrawer(sp, yearRec = null) {
  const dom = yearRec ? yearRec.dominant_stress_regime : sp.dominant_stress_regime;
  const prof = REGIME_MAP[dom] || APP_DATA.regimes[0];

  document.getElementById("drawer-state-name").textContent = yearRec
    ? `${sp.state_ut} (${yearRec.year})`
    : `${sp.state_ut} (2013–2022)`;
  document.getElementById("drawer-state-loc").textContent = `Station: ${sp.location} (${sp.latitude}°, ${sp.longitude}°)`;

  const badge = document.getElementById("drawer-regime-badge");
  badge.textContent = dom;
  badge.style.background = prof.color;

  const deaths = yearRec ? yearRec.heat_sun_stroke_deaths : sp.total_deaths_2013_2022;
  const rate = yearRec ? yearRec.heat_sun_stroke_deaths_per_100k_2011_population : sp.mean_rate_per_100k;
  const d40 = yearRec ? yearRec.days_max_temp_at_least_40c : sp.days_ge_40c_10y;
  const hs = yearRec ? yearRec.high_stress_days : sp.high_stress_days_10y;

  document.getElementById("drawer-stats").innerHTML = `
    <div class="mini-stat"><div class="label">NCRB Heat Deaths</div><div class="val">${deaths !== null && deaths !== undefined ? deaths.toLocaleString() : "Missing"}</div></div>
    <div class="mini-stat"><div class="label">Deaths / 100k (2011 Pop)</div><div class="val">${rate !== null && rate !== undefined ? Number(rate).toFixed(3) : "Missing"}</div></div>
    <div class="mini-stat"><div class="label">High-Stress Regime Days</div><div class="val">${hs.toLocaleString()}</div></div>
    <div class="mini-stat"><div class="label">Days T_max ≥ 40°C (Baseline)</div><div class="val">${d40.toLocaleString()}</div></div>
  `;

  const labels = APP_DATA.regimes.map((r) => r.short_name);
  const values = APP_DATA.regimes.map((r) =>
    yearRec ? yearRec[`regime_${r.regime_id}_days`] : sp.regime_days_10y[r.name] || 0
  );
  const colors = APP_DATA.regimes.map((r) => r.color);

  if (DRAWER_CHART) DRAWER_CHART.destroy();
  DRAWER_CHART = new Chart(document.getElementById("drawer-regime-chart"), {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "Days", data: values, backgroundColor: colors, borderRadius: 6 }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#475569", font: { size: 11 } }, grid: { display: false } },
        y: { ticks: { color: "#475569" }, grid: { color: "#e2e8f0" } },
      },
    },
  });

  document.getElementById("drawer-advisory").innerHTML = `
    <strong>At-Risk Groups:</strong> ${prof.endangered_populations.join(" · ")}<br/>
    <strong>Action:</strong> ${prof.advisory}
  `;
}

function renderAnnualTrend() {
  const years = APP_DATA.annual_trends.map((a) => a.year);
  const deaths = APP_DATA.annual_trends.map((a) => a.total_deaths);
  const d40 = APP_DATA.annual_trends.map((a) => a.days_ge_40c);
  const hs = APP_DATA.annual_trends.map((a) => a.high_stress_days);

  TREND_CHART = new Chart(document.getElementById("annual-trend-chart"), {
    type: "bar",
    data: {
      labels: years,
      datasets: [
        {
          label: "NCRB Heat Deaths",
          data: deaths,
          type: "line",
          borderColor: "#dc2626",
          backgroundColor: "#dc2626",
          yAxisID: "y1",
          tension: 0.25,
          borderWidth: 2.5,
        },
        {
          label: "High-Stress Regime Days",
          data: hs,
          backgroundColor: "rgba(234, 88, 12, 0.72)",
          borderRadius: 4,
          yAxisID: "y",
        },
        {
          label: "Fixed ≥40°C Days (Baseline)",
          data: d40,
          backgroundColor: "rgba(2, 132, 199, 0.78)",
          borderRadius: 4,
          yAxisID: "y",
        },
      ],
    },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: "#0f172a" } } },
      scales: {
        x: { ticks: { color: "#475569" }, grid: { display: false } },
        y: { position: "left", ticks: { color: "#475569" }, grid: { color: "#e2e8f0" }, title: { display: true, text: "State-Days", color: "#475569" } },
        y1: { position: "right", ticks: { color: "#dc2626" }, grid: { display: false }, title: { display: true, text: "NCRB Deaths", color: "#dc2626" } },
      },
    },
  });
}

function renderRegimeCards() {
  document.getElementById("regime-cards").innerHTML = APP_DATA.regimes
    .map(
      (r) => `
      <div class="regime-card" style="border-top-color:${r.color}">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
          <h3 style="margin:0; font-size:15px;">${r.name}</h3>
          <span class="badge" style="background:${r.color}">${r.severity}</span>
        </div>
        <div class="card-sub" style="margin:4px 0 8px;">
          ${r.days_count.toLocaleString()} days (${r.days_pct}%) · Sil: ${r.cluster_silhouette} · Peak: ${r.peak_months.join(", ")}
        </div>
        <div style="font-size:12px; margin-bottom:8px;">
          <strong>Centroids:</strong> T_max ${r.centroids.temperature_2m_max}°C · App ${r.centroids.apparent_temperature_max}°C · RH ${r.centroids.relative_humidity_2m_mean}% · WB ${r.centroids.wet_bulb_temperature_2m_mean}°C
        </div>
        <div style="font-size:12px;"><strong>Top States:</strong> ${r.top_states.map((s) => s.state_ut).slice(0, 3).join(", ")}</div>
        <ul>${r.endangered_populations.map((p) => `<li>${p}</li>`).join("")}</ul>
        <div class="advisory-box" style="border-left-color:${r.color}">${r.advisory}</div>
      </div>`
    )
    .join("");
}

function renderPcaScatter() {
  const pv = APP_DATA.pca_visuals;
  if (!pv) return;
  document.getElementById("pca-subtitle").textContent =
    `PC1 (${pv.explained_variance_pct[0]}% var) vs. PC2 (${pv.explained_variance_pct[1]}% var) · ◆ Black Diamonds = Cluster Centroids`;

  const centroidDataset = {
    label: "Centroids (◆)",
    data: pv.centroids.map((c) => ({ x: c.x, y: c.y, meta: c })),
    backgroundColor: "#000000",
    borderColor: "#ffffff",
    borderWidth: 2.5,
    pointStyle: "rectRot",
    pointRadius: 9,
    pointHoverRadius: 12,
    order: -10,
  };

  const pointDatasets = APP_DATA.regimes.map((r, i) => ({
    label: r.short_name,
    data: pv.points
      .filter((p) => p.regime_id === r.regime_id)
      .map((p) => ({ x: p.x, y: p.y, meta: p })),
    backgroundColor: r.color + "77",
    pointRadius: 2.8,
    order: i + 1,
  }));

  const datasets = [centroidDataset, ...pointDatasets];

  const centroidLabelPlugin = {
    id: "centroidLabels",
    afterDatasetsDraw(chart) {
      const { ctx } = chart;
      const meta = chart.getDatasetMeta(0);
      if (!meta || meta.hidden) return;
      ctx.save();
      ctx.font = "bold 11px Inter, Segoe UI, sans-serif";
      ctx.textBaseline = "middle";
      meta.data.forEach((pt, idx) => {
        const c = pv.centroids[idx];
        if (!c) return;
        const label = c.short_name;
        const x = pt.x + 11;
        const y = pt.y;
        ctx.lineWidth = 3.5;
        ctx.strokeStyle = "rgba(255,255,255,0.95)";
        ctx.strokeText(label, x, y);
        ctx.fillStyle = "#000000";
        ctx.fillText(label, x, y);
      });
      ctx.restore();
    },
  };

  PCA_CHART = new Chart(document.getElementById("pca-scatter-chart"), {
    type: "scatter",
    data: { datasets },
    plugins: [centroidLabelPlugin],
    options: {
      plugins: {
        legend: { labels: { color: "#0f172a", boxWidth: 12, usePointStyle: true } },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const m = ctx.raw.meta;
              if (!m) return "";
              if (m.name) return `Centroid: ${m.name} (PC1=${m.x}, PC2=${m.y})`;
              return `${m.state_ut}: T_max ${m.tmax}°C, RH ${m.rh}%, WB ${m.wb}°C`;
            },
          },
        },
      },
      scales: {
        x: { title: { display: true, text: `PC1 (${pv.explained_variance_pct[0]}% variance)`, color: "#475569" }, ticks: { color: "#475569" }, grid: { color: "#e2e8f0" } },
        y: { title: { display: true, text: `PC2 (${pv.explained_variance_pct[1]}% variance)`, color: "#475569" }, ticks: { color: "#475569" }, grid: { color: "#e2e8f0" } },
      },
    },
  });
}

function renderSilhouettePlot() {
  const pv = APP_DATA.pca_visuals;
  if (!pv) return;
  document.getElementById("sil-subtitle").textContent =
    `Sorted silhouette profile per regime · Overall Mean = ${pv.overall_silhouette}`;

  const labels = [];
  const data = [];
  const colors = [];
  const meanLine = [];

  pv.silhouette_bands.forEach((band) => {
    band.sorted_values.forEach((val, idx) => {
      labels.push(idx === 15 ? `${band.short_name} (${band.mean})` : "");
      data.push(val);
      colors.push(band.color);
      meanLine.push(pv.overall_silhouette);
    });
  });

  SIL_CHART = new Chart(document.getElementById("silhouette-chart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Sample Silhouette", data, backgroundColor: colors, barPercentage: 1.0, categoryPercentage: 1.0 },
        { label: `Mean (${pv.overall_silhouette})`, data: meanLine, type: "line", borderColor: "#0f172a", borderDash: [5, 5], pointRadius: 0, borderWidth: 1.8 },
      ],
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { labels: { color: "#0f172a" } } },
      scales: {
        x: { min: -0.2, max: 0.85, ticks: { color: "#475569" }, grid: { color: "#e2e8f0" }, title: { display: true, text: "Silhouette Coefficient", color: "#475569" } },
        y: { ticks: { color: "#0f172a", autoSkip: false, font: { size: 11, weight: "bold" } }, grid: { display: false } },
      },
    },
  });
}

function renderCentroidChart() {
  const feats = APP_DATA.project.features;
  const labels = feats.map((f) => APP_DATA.project.feature_labels[f]);

  CENTROID_CHART = new Chart(document.getElementById("centroid-chart"), {
    type: "bar",
    data: {
      labels,
      datasets: APP_DATA.regimes.map((r) => ({
        label: r.short_name,
        data: feats.map((f) => r.centroids[f]),
        backgroundColor: r.color,
        borderRadius: 4,
      })),
    },
    options: {
      plugins: { legend: { labels: { color: "#0f172a" } } },
      scales: {
        x: { ticks: { color: "#475569", font: { size: 11 } }, grid: { display: false } },
        y: { ticks: { color: "#475569" }, grid: { color: "#e2e8f0" } },
      },
    },
  });
}

function renderValidationTables() {
  const v = APP_DATA.validation;
  document.getElementById("stability-banner").innerHTML = `
    <strong>Bootstrap Stability (10× 80%):</strong> ARI = <b>${v.stability.bootstrap_ari_mean}</b> (±${v.stability.bootstrap_ari_std})<br/>
    <strong>Temporal Split (2013–17 → 2018–22):</strong> ARI = <b>${v.stability.temporal_split_ari}</b>
  `;

  document.getElementById("k-sweep-table").innerHTML = `
    <thead><tr><th>k</th><th>Silhouette ↑</th><th>Calinski-Harabasz ↑</th><th>Davies-Bouldin ↓</th></tr></thead>
    <tbody>
      ${v.k_sweep
        .map(
          (r) => `<tr style="${r.k === v.selected_k ? "background:#e0f2fe;font-weight:700;" : ""}">
            <td>k=${r.k}${r.k === v.selected_k ? " (Selected)" : ""}</td>
            <td>${r.silhouette.toFixed(4)}</td>
            <td>${r.calinski_harabasz.toLocaleString()}</td>
            <td>${r.davies_bouldin.toFixed(4)}</td>
          </tr>`
        )
        .join("")}
    </tbody>
  `;

  document.getElementById("algo-table").innerHTML = `
    <thead><tr><th>Algorithm</th><th>Clusters</th><th>Noise %</th><th>Silhouette ↑</th><th>Davies-Bouldin ↓</th></tr></thead>
    <tbody>
      ${v.algorithm_comparison
        .map(
          (a) => `<tr>
            <td>${a.algorithm}</td>
            <td>${a.clusters_found}</td>
            <td>${a.noise_pct}%</td>
            <td>${a.silhouette !== null ? a.silhouette.toFixed(4) : "N/A"}</td>
            <td>${a.davies_bouldin !== null ? a.davies_bouldin.toFixed(4) : "N/A"}</td>
          </tr>`
        )
        .join("")}
    </tbody>
  `;
}

function renderOutcomesAndBaseline() {
  const os = APP_DATA.validation.outcome_separation;
  document.getElementById("kw-banner").innerHTML = `
    <strong>Kruskal-Wallis Outcome Separation:</strong><br/>
    • Deaths: <b>H = ${os.kruskal_wallis_deaths_H}</b>, <b>p = ${os.kruskal_wallis_deaths_p.toExponential(2)}</b> (n=${os.valid_death_state_years})<br/>
    • Deaths/100k: <b>H = ${os.kruskal_wallis_rates_H}</b>, <b>p = ${os.kruskal_wallis_rates_p.toExponential(2)}</b> (n=${os.valid_rate_state_years})
  `;

  document.getElementById("outcome-table").innerHTML = `
    <thead><tr><th>Regime</th><th>St-Yrs</th><th>Total Deaths</th><th>Mean Deaths</th><th>Rate/100k</th><th>Spearman ρ</th></tr></thead>
    <tbody>
      ${APP_DATA.outcome_by_regime
        .map(
          (o) => `<tr>
            <td><span class="dot" style="background:${o.color};margin-right:6px;"></span>${o.regime_name}</td>
            <td>${o.state_years_dominant}</td>
            <td>${o.total_deaths_when_dominant.toLocaleString()}</td>
            <td>${o.mean_deaths_when_dominant}</td>
            <td>${o.mean_rate_per_100k}</td>
            <td>${o.spearman_days_vs_deaths}</td>
          </tr>`
        )
        .join("")}
    </tbody>
  `;

  const bc = APP_DATA.validation.baseline_comparison;
  document.getElementById("baseline-banner").innerHTML = `
    • <b>${bc.pct_high_stress_missed_by_40c}%</b> (${bc.high_stress_days_below_40c.toLocaleString()} / ${bc.regime_high_stress_days_total.toLocaleString()}) of High-Stress days occurred <b>below 40°C</b>.<br/>
    • <b>${bc.hidden_fatal_state_years_count} state-years</b> had ≥10 deaths (<b>${bc.hidden_fatal_deaths_total.toLocaleString()} total</b>) with <b>0 days ≥ 40°C</b>.
  `;

  HIDDEN_CHART = new Chart(document.getElementById("hidden-fatal-chart"), {
    type: "bar",
    data: {
      labels: Object.keys(bc.hidden_fatal_top_states),
      datasets: [
        {
          label: "Deaths in Years with ZERO Days ≥ 40°C",
          data: Object.values(bc.hidden_fatal_top_states),
          backgroundColor: "#0284c7",
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { labels: { color: "#0f172a" } } },
      scales: {
        x: { ticks: { color: "#475569" }, grid: { color: "#e2e8f0" } },
        y: { ticks: { color: "#0f172a" }, grid: { display: false } },
      },
    },
  });
}

async function fetchSevenDayForecast() {
  const st = document.getElementById("forecast-state-select").value || "West Bengal";
  const statusEl = document.getElementById("forecast-status");
  const cardsEl = document.getElementById("forecast-cards");
  statusEl.textContent = `Fetching 7-day forecast for ${st}...`;

  try {
    const res = await fetch(`/api/forecast?state=${encodeURIComponent(st)}`);
    const data = await res.json();
    if (data.error) {
      statusEl.textContent = `Forecast unavailable: ${data.error}`;
      cardsEl.innerHTML = "";
      return;
    }
    statusEl.textContent = `Showing 7-day live forecast for ${data.state_ut} (${data.location}: ${data.latitude}°, ${data.longitude}°) — ${data.source}`;
    cardsEl.innerHTML = data.days
      .map(
        (d) => `
        <div class="forecast-day" style="border-top-color:${d.color}">
          <div style="font-weight:700;">${d.date}</div>
          <div style="margin:4px 0;"><span class="badge" style="background:${d.color}">${d.regime_name}</span></div>
          <div>T_max: <b>${d.temperature_2m_max}°C</b> · App: ${d.apparent_temperature_max}°C</div>
          <div>RH: ${d.relative_humidity_2m_mean}% · WB: ${d.wet_bulb_temperature_2m_mean}°C</div>
          <div style="margin-top:4px; color:${d.baseline_40c_triggered ? "#dc2626" : "#0284c7"}; font-weight:600;">
            ${d.baseline_40c_triggered ? "40°C Rule: Triggered" : "40°C Rule: Silent (<40°C)"}
          </div>
        </div>`
      )
      .join("");
  } catch (err) {
    statusEl.textContent = `Forecast request error: ${err.message}`;
  }
}

function applyPreset(key) {
  const p = PRESETS[key];
  document.getElementById("in-tmean").value = p.tmean;
  document.getElementById("in-tmax").value = p.tmax;
  document.getElementById("in-app").value = p.app;
  document.getElementById("in-rh").value = p.rh;
  document.getElementById("in-wind").value = p.wind;
  document.getElementById("in-wb").value = p.wb;
  runClassify();
}

document.getElementById("sim-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runClassify();
});

async function runClassify() {
  const payload = {
    temperature_2m_mean: parseFloat(document.getElementById("in-tmean").value),
    temperature_2m_max: parseFloat(document.getElementById("in-tmax").value),
    apparent_temperature_max: parseFloat(document.getElementById("in-app").value),
    relative_humidity_2m_mean: parseFloat(document.getElementById("in-rh").value),
    wind_speed_10m_mean: parseFloat(document.getElementById("in-wind").value),
    wet_bulb_temperature_2m_mean: parseFloat(document.getElementById("in-wb").value),
  };

  const res = await fetch("/api/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const out = await res.json();
  if (out.error) return;

  const pr = out.predicted_regime;
  const badge = document.getElementById("sim-badge");
  badge.textContent = `${pr.name} (${out.confidence_pct}%)`;
  badge.style.background = pr.color;

  const zHtml = Object.entries(out.z_scores)
    .map(([f, z]) => {
      const pct = Math.min(100, Math.abs(z) * 33);
      const col = z >= 0 ? "#ea580c" : "#0284c7";
      return `
        <div class="z-bar-row">
          <div class="z-bar-label">${APP_DATA.project.feature_labels[f]}</div>
          <div class="z-bar-track"><div class="z-bar-fill" style="width:${pct}%;background:${col}"></div></div>
          <div style="width:46px;text-align:right;font-weight:700;">${z > 0 ? "+" : ""}${z}σ</div>
        </div>`;
    })
    .join("");

  document.getElementById("sim-output").innerHTML = `
    <div class="alert-banner" style="border-left:4px solid ${pr.color}">
      <div><strong>40°C Baseline Check:</strong> ${out.baseline_40c_triggered ? "🔴 Triggered (T_max ≥ 40°C)" : "⚪ Not Triggered (T_max < 40°C)"}</div>
      <div style="margin-top:4px;">${out.baseline_gap_note}</div>
    </div>
    <h3 style="font-size:13px; margin:10px 0 6px;">Feature Z-Scores (vs. All-India Mean)</h3>
    ${zHtml}
    <h3 style="font-size:13px; margin:12px 0 6px;">At-Risk Populations</h3>
    <ul style="margin:0 0 10px; padding-left:18px; color:var(--text-muted); font-size:12px;">
      ${pr.endangered_populations.map((p) => `<li>${p}</li>`).join("")}
    </ul>
    <div class="advisory-box" style="border-left-color:${pr.color}">
      <strong>Recommended Advisory:</strong> ${pr.advisory}
    </div>
  `;
}

function renderExplorerTable() {
  const q = document.getElementById("exp-search").value.trim().toLowerCase();
  const yr = document.getElementById("exp-year").value;
  const rows = APP_DATA.state_year_records.filter((r) => {
    const matchState = !q || r.state_ut.toLowerCase().includes(q) || r.location.toLowerCase().includes(q);
    const matchYear = yr === "all" || String(r.year) === String(yr);
    return matchState && matchYear;
  });

  document.getElementById("explorer-table").innerHTML = `
    <thead>
      <tr>
        <th>State / UT</th>
        <th>Year</th>
        <th>Dominant Regime</th>
        <th>High-Stress Days</th>
        <th>Days ≥ 40°C</th>
        <th>Mean Max °C</th>
        <th>Mean RH %</th>
        <th>Wet-Bulb °C</th>
        <th>NCRB Deaths</th>
        <th>Deaths / 100k</th>
      </tr>
    </thead>
    <tbody>
      ${rows
        .slice(0, 360)
        .map(
          (r) => `<tr>
            <td><strong>${r.state_ut}</strong></td>
            <td>${r.year}</td>
            <td><span class="dot" style="background:${regimeColor(r.dominant_stress_regime)};margin-right:6px;"></span>${r.dominant_stress_regime}</td>
            <td>${r.high_stress_days}</td>
            <td>${r.days_max_temp_at_least_40c}</td>
            <td>${fmt(r.mean_daily_max_temperature_c, 1)}</td>
            <td>${fmt(r.mean_relative_humidity_pct, 1)}</td>
            <td>${fmt(r.mean_wet_bulb_temperature_c, 1)}</td>
            <td>${r.heat_sun_stroke_deaths !== null ? r.heat_sun_stroke_deaths : "—"}</td>
            <td>${r.heat_sun_stroke_deaths_per_100k_2011_population !== null ? Number(r.heat_sun_stroke_deaths_per_100k_2011_population).toFixed(3) : "—"}</td>
          </tr>`
        )
        .join("")}
    </tbody>
  `;
}

init();
