"""
AtmosAlert · SIH26083 — Streamlit Cloud Entrypoint
India Heat Stress Regime Discovery & Early Warning Dashboard
"""

import json
import math
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
WEB_DIR = BASE_DIR / "web"

st.set_page_config(
    page_title="AtmosAlert · SIH26083 Heat Stress Regime Atlas",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# White & Sky-Blue Theme Styling
st.markdown(
    """
    <style>
      .stApp { background-color: #f0f7ff; color: #0f172a; }
      section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 2px solid #bae6fd;
      }
      .kpi-box {
        background: #ffffff;
        border: 1px solid #bae6fd;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(2, 132, 199, 0.06);
      }
      .kpi-lbl { font-size: 11px; color: #475569; text-transform: uppercase; font-weight: 700; }
      .kpi-val { font-size: 24px; font-weight: 800; margin: 2px 0; }
      .kpi-sub { font-size: 11.5px; color: #475569; }
      .regime-card {
        background: #ffffff;
        border: 1px solid #bae6fd;
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(2, 132, 199, 0.06);
      }
      .adv-box {
        background: #e0f2fe;
        border-left: 4px solid #0284c7;
        padding: 10px 12px;
        border-radius: 6px;
        font-size: 13px;
        margin-top: 8px;
      }
      .stButton > button {
        background: linear-gradient(135deg, #0284c7, #0ea5e9);
        color: #ffffff;
        border: none;
        font-weight: 600;
        border-radius: 8px;
      }
      .stButton > button:hover {
        background: linear-gradient(135deg, #0369a1, #0284c7);
        color: #ffffff;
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
def load_assets():
    data = json.loads((OUT_DIR / "dashboard_data.json").read_text(encoding="utf-8"))
    weights = json.loads((OUT_DIR / "model_weights.json").read_text(encoding="utf-8"))

    latlon_path = WEB_DIR / "india_states_latlon.geojson"
    utm_path = WEB_DIR / "india_states.geojson"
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

    sy_df = pd.read_csv(OUT_DIR / "state_year_regimes.csv")
    return data, weights, geo, sy_df


DATA, WEIGHTS, GEOJSON, SY_DF = load_assets()
REGIME_BY_NAME = {r["name"]: r for r in DATA["regimes"]}
STATE_BY_NAME = {s["state_ut"]: s for s in DATA["state_profiles"]}
VAL = DATA["validation"]
BC = VAL["baseline_comparison"]
OS_M = VAL["outcome_separation"]


def classify_weather(vals_dict: dict) -> dict:
    feats = WEIGHTS["features"]
    x = np.array([float(vals_dict[f]) for f in feats], dtype=float)
    mean = np.array(WEIGHTS["scaler_mean"], dtype=float)
    scale = np.array(WEIGHTS["scaler_scale"], dtype=float)
    centers = np.array(WEIGHTS["cluster_centers"], dtype=float)

    z = (x - mean) / scale
    dists = np.linalg.norm(centers - z, axis=1)
    cid = int(np.argmin(dists))
    inv = 1.0 / (dists + 1e-6)
    probs = inv / inv.sum()

    prof = WEIGHTS["profiles"][str(cid)]
    tmax = float(vals_dict["temperature_2m_max"])
    return {
        "regime": prof,
        "confidence_pct": round(float(probs[cid] * 100), 1),
        "baseline_40c": tmax >= 40.0,
        "z_scores": {f: round(float(z[i]), 2) for i, f in enumerate(feats)},
    }


def render_leaflet_map_html(year_choice: str, overlay_mode: str) -> str:
    state_metrics = {}
    for sp in DATA["state_profiles"]:
        s = sp["state_ut"]
        if year_choice == "all":
            state_metrics[s] = {
                "dom": sp["dominant_stress_regime"],
                "deaths": sp["total_deaths_2013_2022"],
                "rate": sp["mean_rate_per_100k"],
                "high_days": sp["high_stress_days_10y"],
                "location": sp["location"],
                "lat": sp["latitude"],
                "lon": sp["longitude"],
            }
        else:
            rec = next(
                (r for r in DATA["state_year_records"] if r["state_ut"] == s and str(r["year"]) == str(year_choice)),
                None,
            )
            state_metrics[s] = {
                "dom": rec["dominant_stress_regime"] if rec else sp["dominant_stress_regime"],
                "deaths": rec["heat_sun_stroke_deaths"] if rec else None,
                "rate": rec["heat_sun_stroke_deaths_per_100k_2011_population"] if rec else None,
                "high_days": rec["high_stress_days"] if rec else 0,
                "location": sp["location"],
                "lat": sp["latitude"],
                "lon": sp["longitude"],
            }

    regime_colors = {r["name"]: r["color"] for r in DATA["regimes"]}
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        html, body, #map {{ height: 100%; width: 100%; margin: 0; border-radius: 10px; }}
        .state-map-label {{
          background: transparent; border: none; color: #f8fafc;
          font-size: 10px; font-weight: 700; white-space: nowrap;
          text-shadow: 0 1px 3px rgba(0,0,0,0.95), 0 0 6px rgba(0,0,0,0.9);
          transform: translate(-50%, -14px);
        }}
      </style>
    </head>
    <body>
      <div id="map"></div>
      <script>
        const GEO = {json.dumps(GEOJSON)};
        const METRICS = {json.dumps(state_metrics)};
        const RCOL = {json.dumps(regime_colors)};
        const OVERLAY = {json.dumps(overlay_mode)};
        const ALIAS = {{
          "Andaman and Nicobar": "Andaman and Nicobar Islands",
          "Arunanchal Pradesh": "Arunachal Pradesh",
          "NCT of Delhi": "Delhi",
          "Dadara and Nagar Havelli": "Dadra and Nagar Haveli and Daman and Diu",
          "Daman and Diu": "Dadra and Nagar Haveli and Daman and Diu"
        }};
        const SHORT_LBL = {{
          "Andaman and Nicobar Islands": "Andaman & Nicobar",
          "Dadra and Nagar Haveli and Daman and Diu": "DNH & DD",
          "Jammu and Kashmir": "J&K",
          "Arunachal Pradesh": "Arunachal",
          "Himachal Pradesh": "Himachal"
        }};
        function expColor(rate) {{
          if (rate === null || rate === undefined) return "#94a3b8";
          if (rate >= 0.4) return "#991b1b";
          if (rate >= 0.15) return "#dc2626";
          if (rate >= 0.05) return "#ea580c";
          if (rate >= 0.01) return "#f59e0b";
          return "#0ea5e9";
        }}

        const map = L.map("map", {{ minZoom: 3, maxZoom: 11 }}).setView([22.2, 80.5], 4.4);
        L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
          attribution: "Esri World Imagery"
        }}).addTo(map);

        L.geoJSON(GEO, {{
          style: (feat) => {{
            const s = ALIAS[feat.properties.name] || feat.properties.name;
            const m = METRICS[s];
            const col = m ? (OVERLAY === "regime" ? (RCOL[m.dom] || "#0284c7") : expColor(m.rate)) : "#94a3b8";
            return {{ fillColor: col, fillOpacity: OVERLAY === "regime" ? 0.14 : 0.36, color: "#e0f2fe", weight: 1.7 }};
          }},
          onEachFeature: (feat, layer) => {{
            const s = ALIAS[feat.properties.name] || feat.properties.name;
            const m = METRICS[s];
            if (!m) return;
            layer.bindTooltip(`<b>${{s}}</b> (${{m.location}})<br/>Regime: <b>${{m.dom}}</b><br/>NCRB Deaths: <b>${{m.deaths ?? "Missing"}}</b><br/>Deaths/100k: ${{m.rate !== null && m.rate !== undefined ? Number(m.rate).toFixed(3) : "Missing"}}`);
          }}
        }}).addTo(map);

        Object.entries(METRICS).forEach(([s, m]) => {{
          const col = OVERLAY === "regime" ? (RCOL[m.dom] || "#0284c7") : expColor(m.rate);
          const rad = m.deaths ? Math.max(5, Math.min(12, 4.5 + Math.sqrt(m.deaths)*0.18)) : 5;
          L.circleMarker([m.lat, m.lon], {{
            radius: rad, color: "#ffffff", weight: 1.6, fillColor: col, fillOpacity: 0.95
          }}).bindTooltip(`<b>${{s}}</b> — ${{m.location}}<br/>Regime: <b>${{m.dom}}</b><br/>NCRB Deaths: <b>${{m.deaths ?? "Missing"}}</b><br/>Deaths/100k: ${{m.rate !== null && m.rate !== undefined ? Number(m.rate).toFixed(3) : "Missing"}}`).addTo(map);

          L.marker([m.lat, m.lon], {{
            icon: L.divIcon({{ className: "state-map-label", html: `<span>${{SHORT_LBL[s] || s}}</span>`, iconSize: null }})
          }}).addTo(map);
        }});
      </script>
    </body>
    </html>
    """


# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("### 🌤️ AtmosAlert")
    st.caption("SIH26083 · Ministry of Earth Sciences (MoES)")
    st.divider()
    nav = st.radio(
        "Navigation",
        [
            "🛰️ India Satellite Map",
            "🔬 Regimes, PCA & Silhouette",
            "🏥 Health & 40°C Baseline",
            "📡 7-Day Live Forecast",
            "📊 State-Year Data",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.info("36 States/UTs · 131,472 Daily Rows · 2013–2022")
    st.download_button(
        "⬇ Export State-Year CSV",
        data=SY_DF.to_csv(index=False).encode("utf-8"),
        file_name="sih26083_state_year_regimes.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.title("AtmosAlert · India Heat Stress Regime Atlas")
st.caption("Smart India Hackathon 2026 (PS ID: SIH26083) | INT396 Unsupervised Learning | Rajana Praveen (12406920)")

# KPI STRIP
k1, k2, k3, k4, k5 = st.columns(5)
kpis = [
    (k1, "Discovered Regimes", f"k = {VAL['selected_k']}", f"{VAL['daily_rows']:,} daily rows", "#0284c7"),
    (k2, "Silhouette Score", f"{VAL['k_sweep'][2]['silhouette']:.4f}", "Best separation (k=3–6)", "#059669"),
    (k3, "Stability (ARI)", f"{VAL['stability']['bootstrap_ari_mean']:.3f}", f"Temporal: {VAL['stability']['temporal_split_ari']:.3f}", "#0284c7"),
    (k4, "Outcome Separation", f"H = {OS_M['kruskal_wallis_deaths_H']:.1f}", f"p = {OS_M['kruskal_wallis_deaths_p']:.2e}", "#ea580c"),
    (k5, "Missed by 40°C Rule", f"{BC['pct_high_stress_missed_by_40c']}%", f"{BC['high_stress_days_below_40c']:,} days < 40°C", "#dc2626"),
]
for col, lbl, val_s, sub_s, hex_c in kpis:
    with col:
        st.markdown(
            f"<div class='kpi-box'><div class='kpi-lbl'>{lbl}</div>"
            f"<div class='kpi-val' style='color:{hex_c}'>{val_s}</div>"
            f"<div class='kpi-sub'>{sub_s}</div></div>",
            unsafe_allow_html=True,
        )

st.write("")

# ==================== TAB 1: SATELLITE MAP ====================
if nav == "🛰️ India Satellite Map":
    c_left, c_right = st.columns([1.35, 1.0])

    with c_left:
        st.subheader("India Satellite Regime & Population Exposure Map")
        f1, f2 = st.columns(2)
        overlay_choice = f1.radio("Map Overlay", ["regime", "exposure"], format_func=lambda x: "Regime View" if x == "regime" else "Deaths / 100k Exposure", horizontal=True)
        year_opts = ["all"] + [str(a["year"]) for a in DATA["annual_trends"]]
        year_choice = f2.selectbox("Year", year_opts, format_func=lambda y: "2013–2022 (10-Yr)" if y == "all" else y)

        components.html(render_leaflet_map_html(year_choice, overlay_choice), height=500)

    with c_right:
        st.subheader("State / UT Profile Inspector")
        sel_state = st.selectbox("Select State / UT", sorted(STATE_BY_NAME.keys()), index=sorted(STATE_BY_NAME.keys()).index("Andhra Pradesh"))
        sp = STATE_BY_NAME[sel_state]

        if year_choice == "all":
            dom = sp["dominant_stress_regime"]
            deaths = sp["total_deaths_2013_2022"]
            rate = sp["mean_rate_per_100k"]
            hs = sp["high_stress_days_10y"]
            d40 = sp["days_ge_40c_10y"]
            counts = [sp["regime_days_10y"].get(r["name"], 0) for r in DATA["regimes"]]
        else:
            rec = next(r for r in DATA["state_year_records"] if r["state_ut"] == sel_state and str(r["year"]) == str(year_choice))
            dom = rec["dominant_stress_regime"]
            deaths = rec["heat_sun_stroke_deaths"]
            rate = rec["heat_sun_stroke_deaths_per_100k_2011_population"]
            hs = rec["high_stress_days"]
            d40 = rec["days_max_temp_at_least_40c"]
            counts = [rec[f"regime_{r['regime_id']}_days"] for r in DATA["regimes"]]

        prof = REGIME_BY_NAME[dom]
        st.markdown(f"**Dominant Stress Regime:** `{dom}` ({prof['severity']})")
        m1, m2 = st.columns(2)
        m1.metric("NCRB Heat Deaths", f"{int(deaths):,}" if deaths is not None else "Missing")
        m2.metric("Deaths / 100k (2011 Pop)", f"{rate:.3f}" if rate is not None else "Missing")
        m3, m4 = st.columns(2)
        m3.metric("High-Stress Regime Days", f"{int(hs):,}")
        m4.metric("Days T_max ≥ 40°C (Baseline)", f"{int(d40):,}")

        fig, ax = plt.subplots(figsize=(5.0, 2.7), dpi=160)
        ax.bar([r["short_name"] for r in DATA["regimes"]], counts, color=[r["color"] for r in DATA["regimes"]])
        ax.set_ylabel("Days", fontsize=9)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(
            f"<div class='adv-box'><b>At-Risk Groups:</b> {' · '.join(prof['endangered_populations'])}<br/>"
            f"<b>Recommended Action:</b> {prof['advisory']}</div>",
            unsafe_allow_html=True,
        )

    st.subheader("National Annual Trend (2013–2022)")
    at = DATA["annual_trends"]
    fig, ax1 = plt.subplots(figsize=(10, 3.2), dpi=160)
    x = np.arange(len(at))
    ax1.bar(x - 0.19, [a["high_stress_days"] for a in at], width=0.38, color="#f97316", alpha=0.8, label="High-Stress Regime Days")
    ax1.bar(x + 0.19, [a["days_ge_40c"] for a in at], width=0.38, color="#0284c7", alpha=0.85, label="Fixed ≥40°C Days (Baseline)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(a["year"]) for a in at])
    ax1.set_ylabel("State-Days")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(x, [a["total_deaths"] for a in at], color="#dc2626", marker="o", lw=2.2, label="NCRB Deaths")
    ax2.set_ylabel("NCRB Deaths", color="#dc2626")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ==================== TAB 2: REGIMES, PCA & SILHOUETTE ====================
elif nav == "🔬 Regimes, PCA & Silhouette":
    st.subheader("Discovered Heat Stress Regimes (k = 5)")
    cols = st.columns(5)
    for col, r in zip(cols, DATA["regimes"]):
        c = r["centroids"]
        with col:
            st.markdown(
                f"<div class='regime-card' style='border-top:4px solid {r['color']}'>"
                f"<b>{r['name']}</b><br/><small>{r['severity']} · {r['days_pct']}% · Sil {r['cluster_silhouette']}</small><hr style='margin:6px 0'/>"
                f"<small><b>T_max:</b> {c['temperature_2m_max']}°C<br/><b>App:</b> {c['apparent_temperature_max']}°C<br/>"
                f"<b>RH:</b> {c['relative_humidity_2m_mean']}%<br/><b>WB:</b> {c['wet_bulb_temperature_2m_mean']}°C<br/>"
                f"<b>Top:</b> {', '.join([s['state_ut'] for s in r['top_states'][:2]])}</small>"
                f"<div class='adv-box' style='border-left-color:{r['color']};font-size:11.5px'>{r['endangered_populations'][0]}</div></div>",
                unsafe_allow_html=True,
            )

    p1, p2 = st.columns(2)
    pv = DATA["pca_visuals"]
    with p1:
        st.subheader("2D PCA Cluster Projection (Black Diamonds = Centroids)")
        fig, ax = plt.subplots(figsize=(6, 4.3), dpi=180)
        for r in DATA["regimes"]:
            pts = [p for p in pv["points"] if p["regime_id"] == r["regime_id"]]
            ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], s=10, alpha=0.45, color=r["color"], label=r["short_name"])
        for c in pv["centroids"]:
            ax.scatter(c["x"], c["y"], s=130, marker="D", color="#000000", edgecolors="#ffffff", linewidths=1.4, zorder=10)
            ax.annotate(c["short_name"], (c["x"], c["y"]), xytext=(6, 3), textcoords="offset points", fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), zorder=11)
        ax.set_xlabel(f"PC1 ({pv['explained_variance_pct'][0]}% variance)")
        ax.set_ylabel(f"PC2 ({pv['explained_variance_pct'][1]}% variance)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with p2:
        st.subheader("Per-Regime Silhouette Profile")
        fig, ax = plt.subplots(figsize=(6, 4.3), dpi=180)
        y_pos = 0
        yticks, ylabels = [], []
        for band in pv["silhouette_bands"]:
            vals = band["sorted_values"]
            ys = np.arange(y_pos, y_pos + len(vals))
            ax.barh(ys, vals, height=1.0, color=band["color"], alpha=0.9)
            yticks.append(y_pos + len(vals) / 2)
            ylabels.append(f"{band['short_name']}\n({band['mean']})")
            y_pos += len(vals) + 4
        ax.axvline(pv["overall_silhouette"], color="#0f172a", linestyle="--", lw=1.4, label=f"Mean ({pv['overall_silhouette']})")
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=8, fontweight="bold")
        ax.set_xlabel("Silhouette Coefficient")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    t1, t2 = st.columns(2)
    with t1:
        st.subheader("K-Means Cluster Count Sweep (k = 3 to 6)")
        st.dataframe(pd.DataFrame(VAL["k_sweep"]), use_container_width=True, hide_index=True)
    with t2:
        st.subheader("Algorithm Comparison (Stratified Sample N = 15,120)")
        st.dataframe(pd.DataFrame(VAL["algorithm_comparison"]), use_container_width=True, hide_index=True)

# ==================== TAB 3: HEALTH & 40C BASELINE ====================
elif nav == "🏥 Health & 40°C Baseline":
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Health-Outcome Separation per Regime")
        st.success(
            f"**Kruskal-Wallis Deaths:** H = {OS_M['kruskal_wallis_deaths_H']} (p = {OS_M['kruskal_wallis_deaths_p']:.2e}, n={OS_M['valid_death_state_years']})  \n"
            f"**Kruskal-Wallis Rate/100k:** H = {OS_M['kruskal_wallis_rates_H']} (p = {OS_M['kruskal_wallis_rates_p']:.2e}, n={OS_M['valid_rate_state_years']})"
        )
        out_df = pd.DataFrame(DATA["outcome_by_regime"])[
            ["regime_name", "state_years_dominant", "total_deaths_when_dominant", "mean_deaths_when_dominant", "mean_rate_per_100k", "spearman_days_vs_deaths"]
        ]
        out_df.columns = ["Regime", "St-Yrs", "Total Deaths", "Mean Deaths/Yr", "Mean Rate/100k", "Spearman ρ"]
        st.dataframe(out_df, use_container_width=True, hide_index=True)

    with c2:
        st.subheader("Mandatory Baseline: Fixed 40°C vs. Regimes")
        st.warning(
            f"**{BC['pct_high_stress_missed_by_40c']}%** ({BC['high_stress_days_below_40c']:,} / {BC['regime_high_stress_days_total']:,}) of High-Stress days occurred **below 40°C**.  \n"
            f"**{BC['hidden_fatal_state_years_count']} state-years** recorded ≥10 deaths (**{BC['hidden_fatal_deaths_total']:,} total**) with **0 days ≥ 40°C**."
        )
        hf = BC["hidden_fatal_top_states"]
        fig, ax = plt.subplots(figsize=(6, 3.6), dpi=170)
        states_hf = list(hf.keys())[::-1]
        vals_hf = list(hf.values())[::-1]
        bars = ax.barh(states_hf, vals_hf, color="#0284c7", height=0.6)
        for b, v in zip(bars, vals_hf):
            ax.text(v + 12, b.get_y() + b.get_height()/2, str(v), va="center", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, max(vals_hf) * 1.18)
        ax.set_xlabel("NCRB Heat Deaths in Years with ZERO Days ≥ 40°C")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ==================== TAB 4: LIVE 7-DAY FORECAST & CLASSIFIER ====================
elif nav == "📡 7-Day Live Forecast":
    st.subheader("Live 7-Day City Forecast Lookup (Zero GPS / Location Permission Needed)")
    fc_c1, fc_c2 = st.columns([2, 1])
    fc_state = fc_c1.selectbox("Choose State / City", sorted(STATE_BY_NAME.keys()), index=sorted(STATE_BY_NAME.keys()).index("West Bengal"))
    if fc_c2.button("Fetch 7-Day Forecast", use_container_width=True) or "fc_last" not in st.session_state:
        sp = STATE_BY_NAME[fc_state]
        try:
            url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={sp['latitude']}&longitude={sp['longitude']}"
                "&daily=temperature_2m_mean,temperature_2m_max,apparent_temperature_max,"
                "relative_humidity_2m_mean,wind_speed_10m_mean,wet_bulb_temperature_2m_mean"
                "&timezone=Asia%2FKolkata&forecast_days=7"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "AtmosAlert-Streamlit/1.0"})
            daily = json.loads(urllib.request.urlopen(req, timeout=10).read().decode())["daily"]
            rows = []
            for i, dt in enumerate(daily["time"]):
                rv = {f: daily[f][i] for f in WEIGHTS["features"]}
                res = classify_weather(rv)
                rows.append({
                    "Date": dt,
                    "Regime": res["regime"]["name"],
                    "Severity": res["regime"]["severity"],
                    "T_max (°C)": round(rv["temperature_2m_max"], 1),
                    "Apparent (°C)": round(rv["apparent_temperature_max"], 1),
                    "RH (%)": round(rv["relative_humidity_2m_mean"], 0),
                    "Wet-Bulb (°C)": round(rv["wet_bulb_temperature_2m_mean"], 1),
                    "40°C Rule": "Triggered" if res["baseline_40c"] else "Silent (<40°C)",
                })
            st.session_state["fc_last"] = (fc_state, sp["location"], rows)
        except Exception as exc:
            st.error(f"Could not fetch live forecast: {exc}")

    if "fc_last" in st.session_state:
        s_name, loc_name, fc_rows = st.session_state["fc_last"]
        st.caption(f"Showing 7-day Open-Meteo forecast for **{s_name} ({loc_name})** using stored coordinates")
        st.dataframe(pd.DataFrame(fc_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Manual Scenario Classifier")
    presets = {
        "🔥 Rajasthan Dry Heat": (35.4, 43.2, 42.1, 24.0, 3.1, 20.4),
        "💧 West Bengal Humid (<40°C)": (31.5, 37.2, 44.8, 76.0, 2.1, 27.4),
        "⚠️ Maharashtra Pre-Monsoon": (31.8, 38.4, 40.9, 52.0, 2.4, 23.8),
        "❄️ Himachal Cool": (11.2, 17.5, 15.8, 58.0, 2.2, 7.4),
    }
    pcols = st.columns(4)
    for col, (lbl, vals) in zip(pcols, presets.items()):
        if col.button(lbl, use_container_width=True):
            st.session_state["sim_vals"] = vals
    tmean, tmax, app, rh, wind, wb = st.session_state.get("sim_vals", (31.5, 37.2, 44.8, 76.0, 2.1, 27.4))

    s1, s2 = st.columns(2)
    with s1:
        in_tmean = st.number_input("Mean Temp (°C)", value=float(tmean), step=0.5)
        in_tmax = st.number_input("Max Temp (°C)", value=float(tmax), step=0.5)
        in_app = st.number_input("Apparent Max Temp (°C)", value=float(app), step=0.5)
        in_rh = st.number_input("Relative Humidity (%)", value=float(rh), step=1.0)
        in_wind = st.number_input("Wind Speed 10m (m/s)", value=float(wind), step=0.2)
        in_wb = st.number_input("Wet-Bulb Temp (°C)", value=float(wb), step=0.5)

    out = classify_weather({
        "temperature_2m_mean": in_tmean,
        "temperature_2m_max": in_tmax,
        "apparent_temperature_max": in_app,
        "relative_humidity_2m_mean": in_rh,
        "wind_speed_10m_mean": in_wind,
        "wet_bulb_temperature_2m_mean": in_wb,
    })
    pr = out["regime"]
    with s2:
        st.markdown(f"### Predicted Regime: **{pr['name']}** (`{out['confidence_pct']}%`)")
        st.write(f"**40°C Baseline Check:** {'🔴 Triggered (T_max ≥ 40°C)' if out['baseline_40c'] else '⚪ Silent (T_max < 40°C)'}")
        st.markdown("**Feature Z-Scores (vs. All-India Mean):**")
        for f, z_val in out["z_scores"].items():
            st.write(f"- `{DATA['project']['feature_labels'][f]}`: **{z_val:+.2f}σ**")
        st.markdown(
            f"<div class='adv-box' style='border-left-color:{pr['color']}'><b>At-Risk:</b> {' · '.join(pr['endangered_populations'])}<br/>"
            f"<b>Advisory:</b> {pr['advisory']}</div>",
            unsafe_allow_html=True,
        )

# ==================== TAB 5: STATE-YEAR EXPLORER ====================
elif nav == "📊 State-Year Data":
    st.subheader("State-Year Regime & Mortality Explorer (360 Records)")
    f1, f2 = st.columns([2, 1])
    q = f1.text_input("Search State / UT", "")
    yr_f = f2.selectbox("Filter Year", ["All"] + sorted(SY_DF["year"].unique().tolist()))
    df_view = SY_DF.copy()
    if q:
        df_view = df_view[df_view["state_ut"].str.contains(q, case=False, na=False)]
    if yr_f != "All":
        df_view = df_view[df_view["year"] == yr_f]
    cols_show = [
        "state_ut", "location", "year", "dominant_stress_regime", "high_stress_days",
        "days_max_temp_at_least_40c", "mean_daily_max_temperature_c", "mean_relative_humidity_pct",
        "mean_wet_bulb_temperature_c", "heat_sun_stroke_deaths", "heat_sun_stroke_deaths_per_100k_2011_population",
    ]
    st.dataframe(df_view[cols_show], use_container_width=True, hide_index=True)
