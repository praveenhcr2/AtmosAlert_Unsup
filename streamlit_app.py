"""
AtmosAlert · SIH26083 — Streamlit Cloud Deployment
Renders the full AtmosAlert interactive dashboard (White & Sky-Blue theme,
vertical sidebar, Esri Satellite Map, PCA & Silhouette plots, Health & 40°C Baseline,
Live 7-Day Forecast & Scenario Classifier, State-Year Explorer & CSV Export)
with zero Streamlit radio buttons or dark-mode contrast glitches.
"""

import json
import math
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
WEB_DIR = BASE_DIR / "web"

st.set_page_config(
    page_title="AtmosAlert · SIH26083 Heat Stress Regime Atlas",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Force light full-bleed viewport & hide Streamlit chrome/padding
st.markdown(
    """
    <style>
      html, body, .stApp, [data-testid="stAppViewContainer"] {
        background-color: #f0f7ff !important;
        color: #0f172a !important;
      }
      header[data-testid="stHeader"], #MainMenu, footer,
      [data-testid="stToolbar"], [data-testid="stSidebar"],
      [data-testid="collapsedControl"] {
        display: none !important;
      }
      .block-container {
        padding: 0 !important;
        margin: 0 !important;
        max-width: 100% !important;
      }
      iframe {
        display: block;
        border: none !important;
        width: 100% !important;
        min-height: 100vh !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _utm44_to_latlon(easting: float, northing: float):
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    x, y = easting - 500000.0, northing
    mu = (y / k0) / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    phi1 = (
        mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
        + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
        + (151 * e1 ** 3 / 96) * math.sin(6 * mu)
        + (1097 * e1 ** 4 / 512) * math.sin(8 * mu)
    )
    C1, T1 = ep2 * math.cos(phi1) ** 2, math.tan(phi1) ** 2
    N1 = a / math.sqrt(1 - e2 * math.sin(phi1) ** 2)
    R1 = a * (1 - e2) / (1 - e2 * math.sin(phi1) ** 2) ** 1.5
    D = x / (N1 * k0)
    lat = phi1 - (N1 * math.tan(phi1) / R1) * (
        D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720
    )
    lon = math.radians(81.0) + (
        D - (1 + 2 * T1 + C1) * D ** 3 / 6
        + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120
    ) / math.cos(phi1)
    return [round(math.degrees(lon), 4), round(math.degrees(lat), 4)]


@st.cache_data
def build_standalone_html() -> str:
    data = json.loads((OUT_DIR / "dashboard_data.json").read_text(encoding="utf-8"))
    weights = json.loads((OUT_DIR / "model_weights.json").read_text(encoding="utf-8"))

    latlon_path = (
        WEB_DIR / "india_states_latlon.geojson"
        if (WEB_DIR / "india_states_latlon.geojson").exists()
        else BASE_DIR / "india_states_latlon.geojson"
    )
    utm_path = (
        WEB_DIR / "india_states.geojson"
        if (WEB_DIR / "india_states.geojson").exists()
        else BASE_DIR / "india_states.geojson"
    )

    if latlon_path.exists():
        geo = json.loads(latlon_path.read_text(encoding="utf-8"))
    elif utm_path.exists():
        raw_gj = json.loads(utm_path.read_text(encoding="utf-8"))
        tr = raw_gj["hc-transform"]["default"]
        scale = tr["scale"] * tr["jsonres"]
        xoff, yoff, mx, my = tr["xoffset"], tr["yoffset"], tr["jsonmarginX"], tr["jsonmarginY"]
        conv_ring = lambda ring: [_utm44_to_latlon((p[0] - mx) / scale + xoff, (p[1] - my) / scale + yoff) for p in ring]
        feats = []
        for feat in raw_gj.get("features", []):
            geom = feat["geometry"]
            coords = (
                [conv_ring(r) for r in geom["coordinates"]]
                if geom["type"] == "Polygon"
                else [[conv_ring(r) for r in poly] for poly in geom["coordinates"]]
            )
            feats.append({"type": "Feature", "properties": {"name": feat["properties"]["name"]}, "geometry": {"type": geom["type"], "coordinates": coords}})
        geo = {"type": "FeatureCollection", "features": feats}
    else:
        geo = {"type": "FeatureCollection", "features": []}

    data_json = json.dumps(data)
    weights_json = json.dumps(weights)
    geo_json = json.dumps(geo)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <style>
    :root {{
      --bg: #f0f7ff; --bg-elevated: #f8fafc; --bg-card: #ffffff;
      --border: #bae6fd; --border-subtle: #e2e8f0;
      --text: #0f172a; --text-muted: #475569;
      --accent: #0284c7; --accent-soft: #e0f2fe;
      --shadow: 0 2px 10px rgba(2, 132, 199, 0.07);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    .app-shell {{ display: flex; min-height: 100vh; }}
    .sidebar {{
      width: 255px; flex-shrink: 0; background: #ffffff;
      border-right: 2px solid var(--border);
      display: flex; flex-direction: column; justify-content: space-between;
      padding: 18px 14px; position: sticky; top: 0; height: 100vh; overflow-y: auto;
    }}
    .brand {{
      display: flex; align-items: center; gap: 11px;
      padding-bottom: 14px; border-bottom: 1px solid var(--border-subtle); margin-bottom: 14px;
    }}
    .brand-icon {{
      width: 40px; height: 40px; border-radius: 10px;
      background: linear-gradient(135deg, #0284c7, #38bdf8);
      display: grid; place-items: center; font-weight: 800; font-size: 16px; color: #ffffff;
      flex-shrink: 0; box-shadow: 0 4px 12px rgba(2, 132, 199, 0.28);
    }}
    .brand h1 {{ margin: 0; font-size: 16px; font-weight: 800; color: var(--text); line-height: 1.2; }}
    .brand-sub {{ font-size: 11px; color: var(--accent); font-weight: 600; margin-top: 2px; }}
    .nav-vertical {{ display: flex; flex-direction: column; gap: 6px; }}
    .tab-btn {{
      width: 100%; text-align: left; background: transparent;
      border: 1px solid transparent; color: var(--text-muted);
      padding: 10px 12px; border-radius: 10px; font-size: 13px; font-weight: 600;
      cursor: pointer; display: flex; align-items: center; gap: 9px; transition: 0.15s ease;
    }}
    .tab-btn:hover {{ background: var(--bg-elevated); color: var(--accent); }}
    .tab-btn.active {{
      background: var(--accent-soft); color: var(--accent);
      border-color: var(--border); box-shadow: 0 2px 6px rgba(2, 132, 199, 0.1);
    }}
    .sidebar-footer {{
      padding-top: 14px; border-top: 1px solid var(--border-subtle);
      display: flex; flex-direction: column; gap: 8px;
    }}
    .pill {{
      font-size: 11px; padding: 6px 10px; border-radius: 8px;
      background: var(--accent-soft); color: var(--accent);
      border: 1px solid var(--border); font-weight: 600; text-align: center;
    }}
    .main-area {{ flex: 1; min-width: 0; display: flex; flex-direction: column; }}
    .topbar-mini {{
      background: rgba(255, 255, 255, 0.94); border-bottom: 1px solid var(--border);
      padding: 12px 24px; display: flex; justify-content: space-between;
      align-items: center; gap: 12px; flex-wrap: wrap;
    }}
    .topbar-title {{ font-size: 15px; font-weight: 700; color: var(--text); }}
    .topbar-meta {{ font-size: 12px; color: var(--text-muted); }}
    .btn {{
      background: var(--bg-card); color: var(--accent); border: 1px solid var(--border);
      padding: 7px 13px; border-radius: 8px; font-size: 13px; font-weight: 600;
      cursor: pointer; text-decoration: none; display: inline-flex;
      align-items: center; justify-content: center; gap: 6px; transition: 0.15s ease;
    }}
    .btn:hover {{ background: var(--accent-soft); color: #0369a1; border-color: var(--accent); }}
    .btn-primary {{
      background: linear-gradient(135deg, #0284c7, #0ea5e9);
      border-color: #0284c7; color: #ffffff;
    }}
    .btn-primary:hover, .btn-primary:focus-visible {{
      background: linear-gradient(135deg, #0369a1, #0284c7);
      border-color: #0369a1; color: #ffffff;
    }}
    .state-map-label {{
      background: transparent; border: none; color: #f8fafc;
      font-size: 10px; font-weight: 700; letter-spacing: 0.02em; white-space: nowrap;
      text-shadow: 0 1px 3px rgba(0,0,0,0.95), 0 0 6px rgba(0,0,0,0.9);
      cursor: pointer; pointer-events: auto; transform: translate(-50%, -14px);
    }}
    .state-map-label:hover {{ color: #7dd3fc; }}
    .container {{ padding: 18px 22px 40px; max-width: 1320px; width: 100%; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 12px; margin-bottom: 18px;
    }}
    .kpi-card {{
      background: var(--bg-card); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px 16px; box-shadow: var(--shadow);
    }}
    .kpi-label {{ font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; font-weight: 700; }}
    .kpi-value {{ font-size: 24px; font-weight: 800; margin: 4px 0; }}
    .kpi-sub {{ font-size: 11px; color: var(--text-muted); }}
    .grid-2 {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 18px; margin-bottom: 18px; }}
    .grid-even {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 18px; margin-bottom: 18px; }}
    @media (max-width: 960px) {{
      .app-shell {{ flex-direction: column; }}
      .sidebar {{ width: 100%; height: auto; position: static; border-right: none; border-bottom: 2px solid var(--border); }}
      .nav-vertical {{ flex-direction: row; overflow-x: auto; }}
      .tab-btn {{ width: auto; white-space: nowrap; }}
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--bg-card); border: 1px solid var(--border);
      border-radius: 14px; padding: 18px; box-shadow: var(--shadow);
    }}
    .card-header {{
      display: flex; justify-content: space-between; align-items: center;
      gap: 10px; margin-bottom: 12px; flex-wrap: wrap;
    }}
    .card-title {{ margin: 0; font-size: 15px; font-weight: 700; color: var(--text); }}
    .card-sub {{ font-size: 12px; color: var(--text-muted); }}
    #india-map {{
      width: 100%; height: 480px; border-radius: 10px; background: #e0f2fe;
      border: 1px solid var(--border); overflow: hidden; position: relative;
    }}
    .segmented {{
      display: inline-flex; background: var(--bg-elevated);
      border: 1px solid var(--border); border-radius: 8px; padding: 2px; gap: 2px;
    }}
    .seg-btn {{
      border: none; background: transparent; color: var(--text-muted);
      padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .seg-btn.active {{ background: var(--accent); color: #ffffff; }}
    .regime-legend {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 10px; }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-muted); font-weight: 500; }}
    .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
    .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #ffffff; }}
    .state-drawer {{ display: flex; flex-direction: column; gap: 12px; }}
    .stat-row {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
    .mini-stat {{ background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: 8px; padding: 10px; }}
    .mini-stat .label {{ font-size: 11px; color: var(--text-muted); }}
    .mini-stat .val {{ font-size: 16px; font-weight: 700; color: var(--text); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border-subtle); text-align: left; }}
    th {{ color: var(--accent); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; background: var(--accent-soft); }}
    tr:hover td {{ background: #f0f9ff; }}
    .table-wrap {{ overflow-x: auto; max-height: 500px; border: 1px solid var(--border-subtle); border-radius: 10px; }}
    .regime-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 18px; }}
    .regime-card {{
      background: var(--bg-card); border: 1px solid var(--border);
      border-top: 4px solid var(--accent); border-radius: 12px; padding: 15px; box-shadow: var(--shadow);
    }}
    .regime-card ul {{ margin: 6px 0 10px; padding-left: 18px; font-size: 12px; color: var(--text-muted); }}
    .advisory-box {{
      background: var(--accent-soft); border-left: 4px solid var(--accent);
      padding: 10px 12px; border-radius: 6px; font-size: 12px; color: var(--text);
    }}
    .form-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
    .field label {{ display: block; font-size: 12px; color: var(--text-muted); font-weight: 600; margin-bottom: 4px; }}
    .field input, select {{
      width: 100%; padding: 8px 10px; border-radius: 8px;
      border: 1px solid var(--border); background: #ffffff; color: var(--text); font-size: 13px;
    }}
    .preset-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .alert-banner {{
      padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--accent-soft); color: var(--text); margin-bottom: 14px; font-size: 13px;
    }}
    .z-bar-row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 12px; }}
    .z-bar-label {{ width: 155px; color: var(--text-muted); }}
    .z-bar-track {{ flex: 1; height: 8px; background: var(--border-subtle); border-radius: 999px; overflow: hidden; }}
    .z-bar-fill {{ height: 100%; border-radius: 999px; }}
    .forecast-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 12px; }}
    .forecast-day {{
      background: var(--bg-elevated); border: 1px solid var(--border);
      border-top: 4px solid var(--accent); border-radius: 10px; padding: 10px 12px; font-size: 12px;
    }}
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar">
      <div>
        <div class="brand">
          <div class="brand-icon">AA</div>
          <div>
            <h1>AtmosAlert</h1>
            <div class="brand-sub">SIH26083 · MoES Atlas</div>
          </div>
        </div>
        <nav class="nav-vertical" role="tablist">
          <button class="tab-btn active" data-tab="overview">🛰️ India Satellite Map</button>
          <button class="tab-btn" data-tab="regimes">🔬 Regimes, PCA &amp; Silhouette</button>
          <button class="tab-btn" data-tab="outcomes">🏥 Health &amp; 40°C Baseline</button>
          <button class="tab-btn" data-tab="simulator">📡 7-Day Live Forecast</button>
          <button class="tab-btn" data-tab="explorer">📊 State-Year Data</button>
        </nav>
      </div>
      <div class="sidebar-footer">
        <div class="pill">36 States/UTs · 131,472 Days</div>
        <button type="button" class="btn btn-primary" onclick="exportStateYearCsv()">⬇ Export State-Year CSV</button>
      </div>
    </aside>

    <div class="main-area">
      <header class="topbar-mini">
        <div>
          <div class="topbar-title" id="page-heading">India Satellite Heat Stress Regime &amp; Population Exposure Map</div>
          <div class="topbar-meta">Smart India Hackathon 2026 · Ministry of Earth Sciences (MoES) · INT396 Unsupervised Learning</div>
        </div>
        <span class="pill">Zero GPS / Zero Map API Key Needed</span>
      </header>

      <main class="container">
        <section id="tab-overview" class="tab-panel active">
          <div class="kpi-grid" id="kpi-grid"></div>
          <div class="grid-2">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">India Satellite Regime &amp; Exposure Map</h2>
                  <div class="card-sub" id="map-subtitle">Esri Satellite Terrain + State Regime Overlay · Click any state or pin</div>
                </div>
                <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
                  <div class="segmented">
                    <button type="button" class="seg-btn active" id="ov-regime" onclick="setMapOverlay('regime')">Regime View</button>
                    <button type="button" class="seg-btn" id="ov-exposure" onclick="setMapOverlay('exposure')">Deaths / 100k Exposure</button>
                  </div>
                  <select id="map-year-select" style="width:auto;"><option value="all">2013–2022 (10-Yr)</option></select>
                </div>
              </div>
              <div id="india-map"></div>
              <div class="regime-legend" id="map-legend"></div>
            </div>

            <div class="card state-drawer">
              <div class="card-header">
                <div>
                  <h2 class="card-title" id="drawer-state-name">Select a State / UT</h2>
                  <div class="card-sub" id="drawer-state-loc">Click any state polygon or pin on the map</div>
                </div>
                <span class="badge" id="drawer-regime-badge" style="background:#0284c7;">—</span>
              </div>
              <div class="stat-row" id="drawer-stats"></div>
              <div><canvas id="drawer-regime-chart" height="175"></canvas></div>
              <div class="advisory-box" id="drawer-advisory">Click any state on the satellite map to view vulnerable populations and tailored advisories.</div>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title">National Annual Trend (2013–2022)</h2>
                <div class="card-sub">High-Stress Regime Days vs. Fixed ≥40°C Days &amp; NCRB Heat Deaths</div>
              </div>
            </div>
            <canvas id="annual-trend-chart" height="88"></canvas>
          </div>
        </section>

        <section id="tab-regimes" class="tab-panel">
          <div class="regime-cards" id="regime-cards"></div>
          <div class="grid-even">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">2D PCA Cluster Projection (5 Regimes)</h2>
                  <div class="card-sub" id="pca-subtitle">6 weather features projected into 2D space · ◆ Black Diamonds = Cluster Centroids</div>
                </div>
              </div>
              <canvas id="pca-scatter-chart" height="235"></canvas>
            </div>
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Per-Regime Silhouette Plot</h2>
                  <div class="card-sub" id="sil-subtitle">Silhouette distribution across quantiles per regime vs. overall mean</div>
                </div>
              </div>
              <canvas id="silhouette-chart" height="235"></canvas>
            </div>
          </div>
          <div class="grid-even">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Regime Centroids (6 Weather Features)</h2>
                  <div class="card-sub">Mean Temp, Max Temp, Apparent Temp, Humidity, Wind &amp; Wet-Bulb</div>
                </div>
              </div>
              <canvas id="centroid-chart" height="215"></canvas>
            </div>
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Clustering Quality &amp; Stability Metrics</h2>
                  <div class="card-sub">k-Sweep, Algorithm Comparison &amp; Adjusted Rand Index (ARI)</div>
                </div>
              </div>
              <div id="stability-banner" class="alert-banner"></div>
              <h3 style="font-size:13px; margin:8px 0 6px;">K-Means Sweep (k = 3 to 6)</h3>
              <div class="table-wrap" style="max-height:none; margin-bottom:12px;"><table id="k-sweep-table"></table></div>
              <h3 style="font-size:13px; margin:8px 0 6px;">Algorithm Comparison (Sample N = 15,120)</h3>
              <div class="table-wrap" style="max-height:none;"><table id="algo-table"></table></div>
            </div>
          </div>
        </section>

        <section id="tab-outcomes" class="tab-panel">
          <div class="grid-even">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Health-Outcome Separation per Regime</h2>
                  <div class="card-sub">Kruskal-Wallis test on NCRB heat/sun-stroke deaths &amp; per-100k rates</div>
                </div>
              </div>
              <div id="kw-banner" class="alert-banner"></div>
              <div class="table-wrap" style="max-height:none;"><table id="outcome-table"></table></div>
            </div>
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Mandatory Baseline: Fixed 40°C vs. Regimes</h2>
                  <div class="card-sub">Deaths in years where temperature never reached 40°C</div>
                </div>
              </div>
              <div id="baseline-banner" class="alert-banner"></div>
              <canvas id="hidden-fatal-chart" height="200"></canvas>
            </div>
          </div>
          <div class="card">
            <div class="card-header"><h2 class="card-title">Key Data Notes (ERA5 · NCRB · RBI 2011 Census)</h2></div>
            <ul style="font-size:13px; color:var(--text-muted); margin:0; padding-left:20px;">
              <li><strong>Weather Data:</strong> 131,472 daily ERA5 rows (1 representative point per State/UT, 2013–2022).</li>
              <li><strong>Missing Health/Pop Data:</strong> Pre-bifurcation AP/Telangana (2013 &amp; 2011 pop) and J&amp;K/Ladakh (2013–2019 &amp; 2011 pop) are kept as missing, not zero.</li>
              <li><strong>Baseline Scope:</strong> Fixed <code>T_max &gt;= 40.0°C</code> is a simplified single-threshold baseline (not full IMD criteria).</li>
            </ul>
          </div>
        </section>

        <section id="tab-simulator" class="tab-panel">
          <div class="card" style="margin-bottom:18px;">
            <div class="card-header">
              <div>
                <h2 class="card-title">Live 7-Day City Forecast Lookup (No GPS / Location Permission Needed)</h2>
                <div class="card-sub">Uses stored coordinates of the 36 State/UT cities via Open-Meteo and classifies all 7 upcoming days with K-Means (k=5)</div>
              </div>
              <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
                <select id="forecast-state-select" style="width:230px;"></select>
                <button type="button" class="btn btn-primary" onclick="fetchSevenDayForecast()">Fetch 7-Day Forecast</button>
              </div>
            </div>
            <div id="forecast-status" class="card-sub">Select a state/city and click Fetch 7-Day Forecast.</div>
            <div id="forecast-cards" class="forecast-grid"></div>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Manual Scenario Classifier</h2>
                  <div class="card-sub">Test custom weather values against the 5 regimes &amp; 40°C baseline</div>
                </div>
              </div>
              <div class="preset-row">
                <button type="button" class="btn" onclick="applyPreset('rajasthan')">🔥 Rajasthan Dry Heat</button>
                <button type="button" class="btn" onclick="applyPreset('westbengal')">💧 West Bengal Humid (&lt;40°C)</button>
                <button type="button" class="btn" onclick="applyPreset('maharashtra')">⚠️ Maharashtra Pre-Monsoon</button>
                <button type="button" class="btn" onclick="applyPreset('himachal')">❄️ Himachal Cool</button>
              </div>
              <form id="sim-form" class="form-grid">
                <div class="field"><label>Mean Temp (°C)</label><input type="number" step="0.1" id="in-tmean" value="31.5" required /></div>
                <div class="field"><label>Max Temp (°C)</label><input type="number" step="0.1" id="in-tmax" value="37.2" required /></div>
                <div class="field"><label>Apparent Max Temp (°C)</label><input type="number" step="0.1" id="in-app" value="44.8" required /></div>
                <div class="field"><label>Relative Humidity (%)</label><input type="number" step="1" id="in-rh" value="76" required /></div>
                <div class="field"><label>Wind Speed 10m (m/s)</label><input type="number" step="0.1" id="in-wind" value="2.1" required /></div>
                <div class="field"><label>Wet-Bulb Temp (°C)</label><input type="number" step="0.1" id="in-wb" value="27.4" required /></div>
                <div style="grid-column: 1 / -1; margin-top: 6px;">
                  <button type="submit" class="btn btn-primary">Classify Scenario &amp; Generate Advisory</button>
                </div>
              </form>
            </div>
            <div class="card" id="sim-result-card">
              <div class="card-header">
                <h2 class="card-title">Scenario Prediction &amp; Advisory</h2>
                <span class="badge" id="sim-badge">—</span>
              </div>
              <div id="sim-output" class="card-sub">Submit weather values or pick a preset.</div>
            </div>
          </div>
        </section>

        <section id="tab-explorer" class="tab-panel">
          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title">State-Year Regime &amp; Mortality Table (360 Records)</h2>
                <div class="card-sub">Filter by State/UT or Year (2013–2022)</div>
              </div>
              <div style="display:flex; gap:8px; flex-wrap:wrap;">
                <input type="text" id="exp-search" placeholder="Search state/UT..." style="padding:7px 10px; border-radius:8px; border:1px solid var(--border); background:#ffffff; color:var(--text);" />
                <select id="exp-year" style="width:auto;"><option value="all">All Years</option></select>
              </div>
            </div>
            <div class="table-wrap"><table id="explorer-table"></table></div>
          </div>
        </section>
      </main>
    </div>
  </div>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <script>
    const APP_DATA = {data_json};
    const MODEL_WEIGHTS = {weights_json};
    const INDIA_GEO_LATLON = {geo_json};
    const REGIME_MAP = {{}};
    APP_DATA.regimes.forEach((r) => {{ REGIME_MAP[r.name] = r; }});

    let LEAFLET_MAP = null, GEO_LAYER = null, PIN_LAYER = null, MAP_OVERLAY = "regime";
    let DRAWER_CHART = null, TREND_CHART = null, CENTROID_CHART = null, PCA_CHART = null, SIL_CHART = null, HIDDEN_CHART = null;

    const PRESETS = {{
      rajasthan: {{ tmean: 35.4, tmax: 43.2, app: 42.1, rh: 24, wind: 3.1, wb: 20.4 }},
      westbengal: {{ tmean: 31.5, tmax: 37.2, app: 44.8, rh: 76, wind: 2.1, wb: 27.4 }},
      maharashtra: {{ tmean: 31.8, tmax: 38.4, app: 40.9, rh: 52, wind: 2.4, wb: 23.8 }},
      himachal: {{ tmean: 11.2, tmax: 17.5, app: 15.8, rh: 58, wind: 2.2, wb: 7.4 }},
    }};
    const GEO_NAME_ALIAS = {{
      "Andaman and Nicobar": "Andaman and Nicobar Islands",
      "Arunanchal Pradesh": "Arunachal Pradesh",
      "NCT of Delhi": "Delhi",
      "Dadara and Nagar Havelli": "Dadra and Nagar Haveli and Daman and Diu",
      "Daman and Diu": "Dadra and Nagar Haveli and Daman and Diu",
    }};
    const TAB_HEADINGS = {{
      overview: "India Satellite Heat Stress Regime & Population Exposure Map",
      regimes: "Discovered Regimes, 2D PCA Cluster Plot & Silhouette Analysis",
      outcomes: "Health-Outcome Separation & Fixed 40°C Baseline Gap",
      simulator: "Live 7-Day City Forecast & Early Warning Classifier",
      explorer: "State-Year Regime & Mortality Explorer (2013–2022)",
    }};

    function regimeColor(name) {{ return REGIME_MAP[name]?.color || "#0284c7"; }}
    function exposureColor(rate) {{
      if (rate === null || rate === undefined || Number.isNaN(rate)) return "#94a3b8";
      if (rate >= 0.4) return "#991b1b";
      if (rate >= 0.15) return "#dc2626";
      if (rate >= 0.05) return "#ea580c";
      if (rate >= 0.01) return "#f59e0b";
      return "#0ea5e9";
    }}
    function fmt(val, dec = 2) {{
      if (val === null || val === undefined || Number.isNaN(val)) return "Missing";
      return Number(val).toFixed(dec);
    }}

    function classifyLocal(valsDict) {{
      const feats = MODEL_WEIGHTS.features;
      const z = feats.map((f, i) => (Number(valsDict[f]) - MODEL_WEIGHTS.scaler_mean[i]) / MODEL_WEIGHTS.scaler_scale[i]);
      const dists = MODEL_WEIGHTS.cluster_centers.map((c) => Math.hypot(...c.map((cv, i) => cv - z[i])));
      let cid = 0;
      dists.forEach((d, i) => {{ if (d < dists[cid]) cid = i; }});
      const inv = dists.map((d) => 1.0 / (d + 1e-6));
      const invSum = inv.reduce((a, b) => a + b, 0);
      const probs = inv.map((v) => v / invSum);
      const prof = MODEL_WEIGHTS.profiles[String(cid)];
      const tmax = Number(valsDict.temperature_2m_max);
      const baselineAlert = tmax >= 40.0;
      const z_scores = {{}};
      feats.forEach((f, i) => {{ z_scores[f] = Number(z[i].toFixed(2)); }});
      return {{
        predicted_regime: prof,
        confidence_pct: Number((probs[cid] * 100).toFixed(1)),
        baseline_40c_triggered: baselineAlert,
        baseline_gap_note: (!baselineAlert && (prof.severity === "Critical" || prof.severity === "High"))
          ? "Fixed 40°C baseline would NOT trigger a warning, even though multi-variate heat stress is elevated."
          : (baselineAlert ? "Both fixed 40°C baseline and Regime model trigger a warning." : "Below both 40°C baseline and high-stress regime thresholds."),
        z_scores,
      }};
    }}

    function exportStateYearCsv() {{
      const recs = APP_DATA.state_year_records;
      const cols = Object.keys(recs[0]);
      const lines = [cols.join(",")];
      recs.forEach((r) => {{
        lines.push(cols.map((c) => {{
          const v = r[c];
          if (v === null || v === undefined) return "";
          const s = String(v);
          return (s.includes(",") || s.includes('"')) ? '"' + s.replace(/"/g, '""') + '"' : s;
        }}).join(","));
      }});
      const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "sih26083_state_year_regimes.csv";
      a.click();
    }}

    document.querySelectorAll(".tab-btn").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        const tabId = btn.dataset.tab;
        document.getElementById(`tab-${{tabId}}`).classList.add("active");
        document.getElementById("page-heading").textContent = TAB_HEADINGS[tabId] || "";
        if (tabId === "overview" && LEAFLET_MAP) setTimeout(() => LEAFLET_MAP.invalidateSize(), 120);
      }});
    }});

    function renderKPIs() {{
      const v = APP_DATA.validation, bc = v.baseline_comparison;
      const kpis = [
        {{ label: "Discovered Regimes", value: `k = ${{v.selected_k}}`, sub: `${{v.daily_rows.toLocaleString()}} daily rows`, color: "#0284c7" }},
        {{ label: "Silhouette Score", value: v.k_sweep.find((r) => r.k === v.selected_k).silhouette.toFixed(4), sub: "Best separation (k = 3–6)", color: "#059669" }},
        {{ label: "Stability (ARI)", value: v.stability.bootstrap_ari_mean.toFixed(3), sub: `Temporal split: ${{v.stability.temporal_split_ari.toFixed(3)}}`, color: "#0284c7" }},
        {{ label: "Outcome Separation", value: `H = ${{v.outcome_separation.kruskal_wallis_deaths_H.toFixed(1)}}`, sub: `p = ${{v.outcome_separation.kruskal_wallis_deaths_p.toExponential(2)}}`, color: "#ea580c" }},
        {{ label: "Missed by 40°C Rule", value: `${{bc.pct_high_stress_missed_by_40c}}%`, sub: `${{bc.high_stress_days_below_40c.toLocaleString()}} days < 40°C`, color: "#dc2626" }},
      ];
      document.getElementById("kpi-grid").innerHTML = kpis.map((k) =>
        `<div class="kpi-card"><div class="kpi-label">${{k.label}}</div><div class="kpi-value" style="color:${{k.color}}">${{k.value}}</div><div class="kpi-sub">${{k.sub}}</div></div>`
      ).join("");
    }}

    function populateSelectors() {{
      const years = [...new Set(APP_DATA.annual_trends.map((a) => a.year))];
      const mapSel = document.getElementById("map-year-select");
      const expSel = document.getElementById("exp-year");
      years.forEach((y) => {{
        mapSel.insertAdjacentHTML("beforeend", `<option value="${{y}}">${{y}}</option>`);
        expSel.insertAdjacentHTML("beforeend", `<option value="${{y}}">${{y}}</option>`);
      }});
      mapSel.addEventListener("change", updateSatelliteLayers);
      expSel.addEventListener("change", renderExplorerTable);
      document.getElementById("exp-search").addEventListener("input", renderExplorerTable);

      const fcSel = document.getElementById("forecast-state-select");
      APP_DATA.state_profiles.forEach((sp) => {{
        const selected = sp.state_ut === "West Bengal" ? "selected" : "";
        fcSel.insertAdjacentHTML("beforeend", `<option value="${{sp.state_ut}}" ${{selected}}>${{sp.state_ut}} (${{sp.location}})</option>`);
      }});
    }}

    function setMapOverlay(mode) {{
      MAP_OVERLAY = mode;
      document.getElementById("ov-regime").classList.toggle("active", mode === "regime");
      document.getElementById("ov-exposure").classList.toggle("active", mode === "exposure");
      updateSatelliteLayers();
    }}

    function initSatelliteMap() {{
      LEAFLET_MAP = L.map("india-map", {{ zoomControl: true, minZoom: 3, maxZoom: 10 }}).setView([22.2, 80.5], 4.5);
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
        attribution: "Satellite Imagery &copy; Esri / Earthstar Geographics",
        minZoom: 3, maxZoom: 10,
      }}).addTo(LEAFLET_MAP);
      PIN_LAYER = L.layerGroup().addTo(LEAFLET_MAP);
      updateSatelliteLayers();
    }}

    function updateSatelliteLayers() {{
      const legendEl = document.getElementById("map-legend");
      if (MAP_OVERLAY === "regime") {{
        legendEl.innerHTML = APP_DATA.regimes.map((r) => `<span class="legend-item"><span class="dot" style="background:${{r.color}}"></span>${{r.name}}</span>`).join("");
        document.getElementById("map-subtitle").textContent = "Esri Satellite Terrain + State Regime Overlay · Click any state or pin";
      }} else {{
        legendEl.innerHTML = [["#0ea5e9","< 0.01 / 100k"],["#f59e0b","0.01–0.05 / 100k"],["#ea580c","0.05–0.15 / 100k"],["#dc2626","0.15–0.40 / 100k"],["#991b1b","≥ 0.40 / 100k"],["#94a3b8","Missing Boundary"]]
          .map(([c, lbl]) => `<span class="legend-item"><span class="dot" style="background:${{c}}"></span>${{lbl}}</span>`).join("");
        document.getElementById("map-subtitle").textContent = "Population Exposure Overlay (NCRB Heat Deaths per 100k, 2011 Census Denominator)";
      }}
      if (!LEAFLET_MAP) return;
      if (GEO_LAYER) LEAFLET_MAP.removeLayer(GEO_LAYER);
      PIN_LAYER.clearLayers();
      const yr = document.getElementById("map-year-select").value;
      const stateByName = {{}};
      APP_DATA.state_profiles.forEach((sp) => {{ stateByName[sp.state_ut] = sp; }});
      const getStateMetrics = (sp) => {{
        let dom = sp.dominant_stress_regime, deaths = sp.total_deaths_2013_2022, rate = sp.mean_rate_per_100k, highDays = sp.high_stress_days_10y, rec = null;
        if (yr !== "all") {{
          rec = APP_DATA.state_year_records.find((r) => r.state_ut === sp.state_ut && String(r.year) === String(yr));
          if (rec) {{ dom = rec.dominant_stress_regime; deaths = rec.heat_sun_stroke_deaths; rate = rec.heat_sun_stroke_deaths_per_100k_2011_population; highDays = rec.high_stress_days; }}
        }}
        return {{ dom, deaths, rate, highDays, rec }};
      }};

      if (INDIA_GEO_LATLON && INDIA_GEO_LATLON.features && INDIA_GEO_LATLON.features.length) {{
        GEO_LAYER = L.geoJSON(INDIA_GEO_LATLON, {{
          style: (feat) => {{
            const sp = stateByName[GEO_NAME_ALIAS[feat.properties.name] || feat.properties.name];
            if (!sp) return {{ fillColor: "#94a3b8", fillOpacity: 0.08, color: "#e0f2fe", weight: 1.5 }};
            const m = getStateMetrics(sp);
            return {{ fillColor: MAP_OVERLAY === "regime" ? regimeColor(m.dom) : exposureColor(m.rate), fillOpacity: MAP_OVERLAY === "regime" ? 0.14 : 0.36, color: "#e0f2fe", weight: 1.8, opacity: 0.95 }};
          }},
          onEachFeature: (feat, layer) => {{
            const sp = stateByName[GEO_NAME_ALIAS[feat.properties.name] || feat.properties.name];
            if (!sp) return;
            const m = getStateMetrics(sp);
            layer.bindTooltip(`<strong>${{sp.state_ut}}</strong> (${{sp.location}})<br/>Regime: <b>${{m.dom}}</b><br/>NCRB Deaths: <b>${{m.deaths !== null && m.deaths !== undefined ? Number(m.deaths).toLocaleString() : "Missing"}}</b><br/>Deaths/100k: ${{m.rate !== null && m.rate !== undefined ? Number(m.rate).toFixed(3) : "Missing"}}`);
            layer.on("mouseover", () => layer.setStyle({{ fillOpacity: 0.42, weight: 3.0, color: "#38bdf8" }}));
            layer.on("mouseout", () => GEO_LAYER.resetStyle(layer));
            layer.on("click", () => selectStateDrawer(sp, m.rec));
          }},
        }}).addTo(LEAFLET_MAP);
      }}

      const SHORT_LBL = {{ "Andaman and Nicobar Islands":"Andaman & Nicobar", "Dadra and Nagar Haveli and Daman and Diu":"DNH & DD", "Jammu and Kashmir":"J&K", "Arunachal Pradesh":"Arunachal", "Himachal Pradesh":"Himachal" }};
      APP_DATA.state_profiles.forEach((sp) => {{
        const m = getStateMetrics(sp);
        const fillColor = MAP_OVERLAY === "regime" ? regimeColor(m.dom) : exposureColor(m.rate);
        const radius = m.deaths ? Math.max(5.5, Math.min(12, 4.8 + Math.sqrt(m.deaths) * 0.18)) : 5;
        const pin = L.circleMarker([sp.latitude, sp.longitude], {{ radius, color: "#ffffff", weight: 1.8, fillColor, fillOpacity: 0.95 }});
        pin.bindTooltip(`<strong>${{sp.state_ut}}</strong> — ${{sp.location}}<br/>Regime: <b>${{m.dom}}</b><br/>NCRB Deaths: <b>${{m.deaths !== null && m.deaths !== undefined ? Number(m.deaths).toLocaleString() : "Missing"}}</b><br/>Deaths/100k: ${{m.rate !== null && m.rate !== undefined ? Number(m.rate).toFixed(3) : "Missing"}}`);
        pin.on("click", () => selectStateDrawer(sp, m.rec));
        pin.addTo(PIN_LAYER);

        const lblMarker = L.marker([sp.latitude, sp.longitude], {{
          icon: L.divIcon({{ className: "state-map-label", html: `<span>${{SHORT_LBL[sp.state_ut] || sp.state_ut}}</span>`, iconSize: null }})
        }});
        lblMarker.on("click", () => selectStateDrawer(sp, m.rec));
        lblMarker.addTo(PIN_LAYER);
      }});
    }}

    function selectStateDrawer(sp, yearRec = null) {{
      const dom = yearRec ? yearRec.dominant_stress_regime : sp.dominant_stress_regime;
      const prof = REGIME_MAP[dom] || APP_DATA.regimes[0];
      document.getElementById("drawer-state-name").textContent = yearRec ? `${{sp.state_ut}} (${{yearRec.year}})` : `${{sp.state_ut}} (2013–2022)`;
      document.getElementById("drawer-state-loc").textContent = `Station: ${{sp.location}} (${{sp.latitude}}°, ${{sp.longitude}}°)`;
      const badge = document.getElementById("drawer-regime-badge");
      badge.textContent = dom; badge.style.background = prof.color;
      const deaths = yearRec ? yearRec.heat_sun_stroke_deaths : sp.total_deaths_2013_2022;
      const rate = yearRec ? yearRec.heat_sun_stroke_deaths_per_100k_2011_population : sp.mean_rate_per_100k;
      const d40 = yearRec ? yearRec.days_max_temp_at_least_40c : sp.days_ge_40c_10y;
      const hs = yearRec ? yearRec.high_stress_days : sp.high_stress_days_10y;
      document.getElementById("drawer-stats").innerHTML = `
        <div class="mini-stat"><div class="label">NCRB Heat Deaths</div><div class="val">${{deaths !== null && deaths !== undefined ? deaths.toLocaleString() : "Missing"}}</div></div>
        <div class="mini-stat"><div class="label">Deaths / 100k (2011 Pop)</div><div class="val">${{rate !== null && rate !== undefined ? Number(rate).toFixed(3) : "Missing"}}</div></div>
        <div class="mini-stat"><div class="label">High-Stress Regime Days</div><div class="val">${{hs.toLocaleString()}}</div></div>
        <div class="mini-stat"><div class="label">Days T_max ≥ 40°C (Baseline)</div><div class="val">${{d40.toLocaleString()}}</div></div>
      `;
      const labels = APP_DATA.regimes.map((r) => r.short_name);
      const values = APP_DATA.regimes.map((r) => yearRec ? yearRec[`regime_${{r.regime_id}}_days`] : sp.regime_days_10y[r.name] || 0);
      const colors = APP_DATA.regimes.map((r) => r.color);
      if (DRAWER_CHART) DRAWER_CHART.destroy();
      DRAWER_CHART = new Chart(document.getElementById("drawer-regime-chart"), {{
        type: "bar",
        data: {{ labels, datasets: [{{ label: "Days", data: values, backgroundColor: colors, borderRadius: 6 }}] }},
        options: {{ plugins: {{ legend: {{ display: false }} }}, scales: {{ x: {{ ticks: {{ color: "#475569", font: {{ size: 11 }} }}, grid: {{ display: false }} }}, y: {{ ticks: {{ color: "#475569" }}, grid: {{ color: "#e2e8f0" }} }} }} }}
      }});
      document.getElementById("drawer-advisory").innerHTML = `<strong>At-Risk Groups:</strong> ${{prof.endangered_populations.join(" · ")}}<br/><strong>Action:</strong> ${{prof.advisory}}`;
    }}

    function renderAnnualTrend() {{
      const at = APP_DATA.annual_trends;
      TREND_CHART = new Chart(document.getElementById("annual-trend-chart"), {{
        type: "bar",
        data: {{
          labels: at.map((a) => a.year),
          datasets: [
            {{ label: "NCRB Heat Deaths", data: at.map((a) => a.total_deaths), type: "line", borderColor: "#dc2626", backgroundColor: "#dc2626", yAxisID: "y1", tension: 0.25, borderWidth: 2.5 }},
            {{ label: "High-Stress Regime Days", data: at.map((a) => a.high_stress_days), backgroundColor: "rgba(234,88,12,0.72)", borderRadius: 4, yAxisID: "y" }},
            {{ label: "Fixed ≥40°C Days (Baseline)", data: at.map((a) => a.days_ge_40c), backgroundColor: "rgba(2,132,199,0.78)", borderRadius: 4, yAxisID: "y" }},
          ],
        }},
        options: {{
          interaction: {{ mode: "index", intersect: false }},
          plugins: {{ legend: {{ labels: {{ color: "#0f172a" }} }} }},
          scales: {{
            x: {{ ticks: {{ color: "#475569" }}, grid: {{ display: false }} }},
            y: {{ position: "left", ticks: {{ color: "#475569" }}, grid: {{ color: "#e2e8f0" }}, title: {{ display: true, text: "State-Days", color: "#475569" }} }},
            y1: {{ position: "right", ticks: {{ color: "#dc2626" }}, grid: {{ display: false }}, title: {{ display: true, text: "NCRB Deaths", color: "#dc2626" }} }},
          }},
        }},
      }});
    }}

    function renderRegimeCards() {{
      document.getElementById("regime-cards").innerHTML = APP_DATA.regimes.map((r) => `
        <div class="regime-card" style="border-top-color:${{r.color}}">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <h3 style="margin:0; font-size:15px;">${{r.name}}</h3>
            <span class="badge" style="background:${{r.color}}">${{r.severity}}</span>
          </div>
          <div class="card-sub" style="margin:4px 0 8px;">${{r.days_count.toLocaleString()}} days (${{r.days_pct}}%) · Sil: ${{r.cluster_silhouette}} · Peak: ${{r.peak_months.join(", ")}}</div>
          <div style="font-size:12px; margin-bottom:8px;"><strong>Centroids:</strong> T_max ${{r.centroids.temperature_2m_max}}°C · App ${{r.centroids.apparent_temperature_max}}°C · RH ${{r.centroids.relative_humidity_2m_mean}}% · WB ${{r.centroids.wet_bulb_temperature_2m_mean}}°C</div>
          <div style="font-size:12px;"><strong>Top States:</strong> ${{r.top_states.map((s) => s.state_ut).slice(0, 3).join(", ")}}</div>
          <ul>${{r.endangered_populations.map((p) => `<li>${{p}}</li>`).join("")}}</ul>
          <div class="advisory-box" style="border-left-color:${{r.color}}">${{r.advisory}}</div>
        </div>`).join("");
    }}

    function renderPcaScatter() {{
      const pv = APP_DATA.pca_visuals;
      document.getElementById("pca-subtitle").textContent = `PC1 (${{pv.explained_variance_pct[0]}}% var) vs. PC2 (${{pv.explained_variance_pct[1]}}% var) · ◆ Black Diamonds = Cluster Centroids`;
      const centroidDataset = {{
        label: "Centroids (◆)", data: pv.centroids.map((c) => ({{ x: c.x, y: c.y, meta: c }})),
        backgroundColor: "#000000", borderColor: "#ffffff", borderWidth: 2.5,
        pointStyle: "rectRot", pointRadius: 9, pointHoverRadius: 12, order: -10,
      }};
      const pointDatasets = APP_DATA.regimes.map((r, i) => ({{
        label: r.short_name, data: pv.points.filter((p) => p.regime_id === r.regime_id).map((p) => ({{ x: p.x, y: p.y, meta: p }})),
        backgroundColor: r.color + "77", pointRadius: 2.8, order: i + 1,
      }}));
      const centroidLabelPlugin = {{
        id: "centroidLabels",
        afterDatasetsDraw(chart) {{
          const {{ ctx }} = chart; const meta = chart.getDatasetMeta(0);
          if (!meta || meta.hidden) return;
          ctx.save(); ctx.font = "bold 11px Inter, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
          meta.data.forEach((pt, idx) => {{
            const c = pv.centroids[idx]; if (!c) return;
            ctx.lineWidth = 3.5; ctx.strokeStyle = "rgba(255,255,255,0.95)"; ctx.strokeText(c.short_name, pt.x + 11, pt.y);
            ctx.fillStyle = "#000000"; ctx.fillText(c.short_name, pt.x + 11, pt.y);
          }});
          ctx.restore();
        }},
      }};
      PCA_CHART = new Chart(document.getElementById("pca-scatter-chart"), {{
        type: "scatter", data: {{ datasets: [centroidDataset, ...pointDatasets] }}, plugins: [centroidLabelPlugin],
        options: {{
          plugins: {{
            legend: {{ labels: {{ color: "#0f172a", boxWidth: 12, usePointStyle: true }} }},
            tooltip: {{ callbacks: {{ label: (ctx) => {{ const m = ctx.raw.meta; if (!m) return ""; return m.name ? `Centroid: ${{m.name}} (PC1=${{m.x}}, PC2=${{m.y}})` : `${{m.state_ut}}: T_max ${{m.tmax}}°C, RH ${{m.rh}}%, WB ${{m.wb}}°C`; }} }} }}
          }},
          scales: {{
            x: {{ title: {{ display: true, text: `PC1 (${{pv.explained_variance_pct[0]}}% variance)`, color: "#475569" }}, ticks: {{ color: "#475569" }}, grid: {{ color: "#e2e8f0" }} }},
            y: {{ title: {{ display: true, text: `PC2 (${{pv.explained_variance_pct[1]}}% variance)`, color: "#475569" }}, ticks: {{ color: "#475569" }}, grid: {{ color: "#e2e8f0" }} }},
          }},
        }},
      }});
    }}

    function renderSilhouettePlot() {{
      const pv = APP_DATA.pca_visuals;
      document.getElementById("sil-subtitle").textContent = `Sorted silhouette profile per regime · Overall Mean = ${{pv.overall_silhouette}}`;
      const labels = [], data = [], colors = [], meanLine = [];
      pv.silhouette_bands.forEach((band) => {{
        band.sorted_values.forEach((val, idx) => {{
          labels.push(idx === 15 ? `${{band.short_name}} (${{band.mean}})` : "");
          data.push(val); colors.push(band.color); meanLine.push(pv.overall_silhouette);
        }});
      }});
      SIL_CHART = new Chart(document.getElementById("silhouette-chart"), {{
        type: "bar",
        data: {{ labels, datasets: [
          {{ label: "Sample Silhouette", data, backgroundColor: colors, barPercentage: 1.0, categoryPercentage: 1.0 }},
          {{ label: `Mean (${{pv.overall_silhouette}})`, data: meanLine, type: "line", borderColor: "#0f172a", borderDash: [5, 5], pointRadius: 0, borderWidth: 1.8 }},
        ] }},
        options: {{ indexAxis: "y", plugins: {{ legend: {{ labels: {{ color: "#0f172a" }} }} }}, scales: {{ x: {{ min: -0.2, max: 0.85, ticks: {{ color: "#475569" }}, grid: {{ color: "#e2e8f0" }}, title: {{ display: true, text: "Silhouette Coefficient", color: "#475569" }} }}, y: {{ ticks: {{ color: "#0f172a", autoSkip: false, font: {{ size: 11, weight: "bold" }} }}, grid: {{ display: false }} }} }} }}
      }});
    }}

    function renderCentroidChart() {{
      const feats = APP_DATA.project.features;
      CENTROID_CHART = new Chart(document.getElementById("centroid-chart"), {{
        type: "bar",
        data: {{
          labels: feats.map((f) => APP_DATA.project.feature_labels[f]),
          datasets: APP_DATA.regimes.map((r) => ({{ label: r.short_name, data: feats.map((f) => r.centroids[f]), backgroundColor: r.color, borderRadius: 4 }})),
        }},
        options: {{ plugins: {{ legend: {{ labels: {{ color: "#0f172a" }} }} }}, scales: {{ x: {{ ticks: {{ color: "#475569", font: {{ size: 11 }} }}, grid: {{ display: false }} }}, y: {{ ticks: {{ color: "#475569" }}, grid: {{ color: "#e2e8f0" }} }} }} }}
      }});
    }}

    function renderValidationTables() {{
      const v = APP_DATA.validation;
      document.getElementById("stability-banner").innerHTML = `<strong>Bootstrap Stability (10× 80%):</strong> ARI = <b>${{v.stability.bootstrap_ari_mean}}</b> (±${{v.stability.bootstrap_ari_std}})<br/><strong>Temporal Split (2013–17 → 2018–22):</strong> ARI = <b>${{v.stability.temporal_split_ari}}</b>`;
      document.getElementById("k-sweep-table").innerHTML = `<thead><tr><th>k</th><th>Silhouette ↑</th><th>Calinski-Harabasz ↑</th><th>Davies-Bouldin ↓</th></tr></thead><tbody>${{v.k_sweep.map((r) => `<tr style="${{r.k === v.selected_k ? "background:#e0f2fe;font-weight:700;" : ""}}"><td>k=${{r.k}}${{r.k === v.selected_k ? " (Selected)" : ""}}</td><td>${{r.silhouette.toFixed(4)}}</td><td>${{r.calinski_harabasz.toLocaleString()}}</td><td>${{r.davies_bouldin.toFixed(4)}}</td></tr>`).join("")}}</tbody>`;
      document.getElementById("algo-table").innerHTML = `<thead><tr><th>Algorithm</th><th>Clusters</th><th>Noise %</th><th>Silhouette ↑</th><th>Davies-Bouldin ↓</th></tr></thead><tbody>${{v.algorithm_comparison.map((a) => `<tr><td>${{a.algorithm}}</td><td>${{a.clusters_found}}</td><td>${{a.noise_pct}}%</td><td>${{a.silhouette !== null ? a.silhouette.toFixed(4) : "N/A"}}</td><td>${{a.davies_bouldin !== null ? a.davies_bouldin.toFixed(4) : "N/A"}}</td></tr>`).join("")}}</tbody>`;
    }}

    function renderOutcomesAndBaseline() {{
      const os = APP_DATA.validation.outcome_separation;
      document.getElementById("kw-banner").innerHTML = `<strong>Kruskal-Wallis Outcome Separation:</strong><br/>• Deaths: <b>H = ${{os.kruskal_wallis_deaths_H}}</b>, <b>p = ${{os.kruskal_wallis_deaths_p.toExponential(2)}}</b> (n=${{os.valid_death_state_years}})<br/>• Deaths/100k: <b>H = ${{os.kruskal_wallis_rates_H}}</b>, <b>p = ${{os.kruskal_wallis_rates_p.toExponential(2)}}</b> (n=${{os.valid_rate_state_years}})`;
      document.getElementById("outcome-table").innerHTML = `<thead><tr><th>Regime</th><th>St-Yrs</th><th>Total Deaths</th><th>Mean Deaths</th><th>Rate/100k</th><th>Spearman ρ</th></tr></thead><tbody>${{APP_DATA.outcome_by_regime.map((o) => `<tr><td><span class="dot" style="background:${{o.color}};margin-right:6px;"></span>${{o.regime_name}}</td><td>${{o.state_years_dominant}}</td><td>${{o.total_deaths_when_dominant.toLocaleString()}}</td><td>${{o.mean_deaths_when_dominant}}</td><td>${{o.mean_rate_per_100k}}</td><td>${{o.spearman_days_vs_deaths}}</td></tr>`).join("")}}</tbody>`;
      const bc = APP_DATA.validation.baseline_comparison;
      document.getElementById("baseline-banner").innerHTML = `• <b>${{bc.pct_high_stress_missed_by_40c}}%</b> (${{bc.high_stress_days_below_40c.toLocaleString()}} / ${{bc.regime_high_stress_days_total.toLocaleString()}}) of High-Stress days occurred <b>below 40°C</b>.<br/>• <b>${{bc.hidden_fatal_state_years_count}} state-years</b> had ≥10 deaths (<b>${{bc.hidden_fatal_deaths_total.toLocaleString()}} total</b>) with <b>0 days ≥ 40°C</b>.`;
      HIDDEN_CHART = new Chart(document.getElementById("hidden-fatal-chart"), {{
        type: "bar",
        data: {{ labels: Object.keys(bc.hidden_fatal_top_states), datasets: [{{ label: "Deaths in Years with ZERO Days ≥ 40°C", data: Object.values(bc.hidden_fatal_top_states), backgroundColor: "#0284c7", borderRadius: 6 }}] }},
        options: {{ indexAxis: "y", plugins: {{ legend: {{ labels: {{ color: "#0f172a" }} }} }}, scales: {{ x: {{ ticks: {{ color: "#475569" }}, grid: {{ color: "#e2e8f0" }} }}, y: {{ ticks: {{ color: "#0f172a" }}, grid: {{ display: false }} }} }} }}
      }});
    }}

    async function fetchSevenDayForecast() {{
      const st = document.getElementById("forecast-state-select").value || "West Bengal";
      const sp = APP_DATA.state_profiles.find((s) => s.state_ut === st);
      const statusEl = document.getElementById("forecast-status");
      const cardsEl = document.getElementById("forecast-cards");
      statusEl.textContent = `Fetching 7-day forecast for ${{st}}...`;
      try {{
        const url = `https://api.open-meteo.com/v1/forecast?latitude=${{sp.latitude}}&longitude=${{sp.longitude}}&daily=temperature_2m_mean,temperature_2m_max,apparent_temperature_max,relative_humidity_2m_mean,wind_speed_10m_mean,wet_bulb_temperature_2m_mean&timezone=Asia%2FKolkata&forecast_days=7`;
        const res = await fetch(url);
        const daily = (await res.json()).daily;
        statusEl.textContent = `Showing 7-day live forecast for ${{sp.state_ut}} (${{sp.location}}: ${{sp.latitude}}°, ${{sp.longitude}}°) — Open-Meteo (No GPS/API Key Required)`;
        cardsEl.innerHTML = daily.time.map((dt, i) => {{
          const rv = {{}};
          MODEL_WEIGHTS.features.forEach((f) => {{ rv[f] = daily[f][i]; }});
          const cls = classifyLocal(rv);
          const pr = cls.predicted_regime;
          return `<div class="forecast-day" style="border-top-color:${{pr.color}}">
            <div style="font-weight:700;">${{dt}}</div>
            <div style="margin:4px 0;"><span class="badge" style="background:${{pr.color}}">${{pr.name}}</span></div>
            <div>T_max: <b>${{rv.temperature_2m_max.toFixed(1)}}°C</b> · App: ${{rv.apparent_temperature_max.toFixed(1)}}°C</div>
            <div>RH: ${{rv.relative_humidity_2m_mean.toFixed(0)}}% · WB: ${{rv.wet_bulb_temperature_2m_mean.toFixed(1)}}°C</div>
            <div style="margin-top:4px; color:${{cls.baseline_40c_triggered ? "#dc2626" : "#0284c7"}}; font-weight:600;">
              ${{cls.baseline_40c_triggered ? "40°C Rule: Triggered" : "40°C Rule: Silent (<40°C)"}}
            </div>
          </div>`;
        }}).join("");
      }} catch (err) {{
        statusEl.textContent = `Forecast unavailable: ${{err.message}}`;
      }}
    }}

    function applyPreset(key) {{
      const p = PRESETS[key];
      document.getElementById("in-tmean").value = p.tmean;
      document.getElementById("in-tmax").value = p.tmax;
      document.getElementById("in-app").value = p.app;
      document.getElementById("in-rh").value = p.rh;
      document.getElementById("in-wind").value = p.wind;
      document.getElementById("in-wb").value = p.wb;
      runClassify();
    }}

    document.getElementById("sim-form").addEventListener("submit", (e) => {{ e.preventDefault(); runClassify(); }});
    function runClassify() {{
      const out = classifyLocal({{
        temperature_2m_mean: document.getElementById("in-tmean").value,
        temperature_2m_max: document.getElementById("in-tmax").value,
        apparent_temperature_max: document.getElementById("in-app").value,
        relative_humidity_2m_mean: document.getElementById("in-rh").value,
        wind_speed_10m_mean: document.getElementById("in-wind").value,
        wet_bulb_temperature_2m_mean: document.getElementById("in-wb").value,
      }});
      const pr = out.predicted_regime;
      const badge = document.getElementById("sim-badge");
      badge.textContent = `${{pr.name}} (${{out.confidence_pct}}%)`;
      badge.style.background = pr.color;
      const zHtml = Object.entries(out.z_scores).map(([f, z]) => {{
        const pct = Math.min(100, Math.abs(z) * 33);
        const col = z >= 0 ? "#ea580c" : "#0284c7";
        return `<div class="z-bar-row"><div class="z-bar-label">${{APP_DATA.project.feature_labels[f]}}</div><div class="z-bar-track"><div class="z-bar-fill" style="width:${{pct}}%;background:${{col}}"></div></div><div style="width:46px;text-align:right;font-weight:700;">${{z > 0 ? "+" : ""}}${{z}}σ</div></div>`;
      }}).join("");
      document.getElementById("sim-output").innerHTML = `
        <div class="alert-banner" style="border-left:4px solid ${{pr.color}}">
          <div><strong>40°C Baseline Check:</strong> ${{out.baseline_40c_triggered ? "🔴 Triggered (T_max ≥ 40°C)" : "⚪ Not Triggered (T_max < 40°C)"}}</div>
          <div style="margin-top:4px;">${{out.baseline_gap_note}}</div>
        </div>
        <h3 style="font-size:13px; margin:10px 0 6px;">Feature Z-Scores (vs. All-India Mean)</h3>${{zHtml}}
        <h3 style="font-size:13px; margin:12px 0 6px;">At-Risk Populations</h3>
        <ul style="margin:0 0 10px; padding-left:18px; color:var(--text-muted); font-size:12px;">${{pr.endangered_populations.map((p) => `<li>${{p}}</li>`).join("")}}</ul>
        <div class="advisory-box" style="border-left-color:${{pr.color}}"><strong>Recommended Advisory:</strong> ${{pr.advisory}}</div>`;
    }}

    function renderExplorerTable() {{
      const q = document.getElementById("exp-search").value.trim().toLowerCase();
      const yr = document.getElementById("exp-year").value;
      const rows = APP_DATA.state_year_records.filter((r) => (!q || r.state_ut.toLowerCase().includes(q) || r.location.toLowerCase().includes(q)) && (yr === "all" || String(r.year) === String(yr)));
      document.getElementById("explorer-table").innerHTML = `
        <thead><tr><th>State / UT</th><th>Year</th><th>Dominant Regime</th><th>High-Stress Days</th><th>Days ≥ 40°C</th><th>Mean Max °C</th><th>Mean RH %</th><th>Wet-Bulb °C</th><th>NCRB Deaths</th><th>Deaths / 100k</th></tr></thead>
        <tbody>${{rows.slice(0, 360).map((r) => `<tr>
          <td><strong>${{r.state_ut}}</strong></td><td>${{r.year}}</td>
          <td><span class="dot" style="background:${{regimeColor(r.dominant_stress_regime)}};margin-right:6px;"></span>${{r.dominant_stress_regime}}</td>
          <td>${{r.high_stress_days}}</td><td>${{r.days_max_temp_at_least_40c}}</td>
          <td>${{fmt(r.mean_daily_max_temperature_c, 1)}}</td><td>${{fmt(r.mean_relative_humidity_pct, 1)}}</td><td>${{fmt(r.mean_wet_bulb_temperature_c, 1)}}</td>
          <td>${{r.heat_sun_stroke_deaths !== null ? r.heat_sun_stroke_deaths : "—"}}</td>
          <td>${{r.heat_sun_stroke_deaths_per_100k_2011_population !== null ? Number(r.heat_sun_stroke_deaths_per_100k_2011_population).toFixed(3) : "—"}}</td>
        </tr>`).join("")}}</tbody>`;
    }}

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
    const topState = [...APP_DATA.state_profiles].sort((a, b) => (b.total_deaths_2013_2022 || 0) - (a.total_deaths_2013_2022 || 0))[0];
    if (topState) selectStateDrawer(topState);
    runClassify();
    fetchSevenDayForecast();
  </script>
</body>
</html>"""


components.html(build_standalone_html(), height=960, scrolling=True)
