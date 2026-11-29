# AtmosAlert · Heat Stress Regime Discovery for Early Warning (SIH26083)

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-0284c7?style=for-the-badge&logo=streamlit)](https://atmosalert-unsup.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![SIH 2026](https://img.shields.io/badge/SIH%202026-SIH26083%20(MoES)-orange?style=for-the-badge)](https://sih.gov.in/sih2026PS)

**Live Deployed Dashboard:** https://atmosalert-unsup.streamlit.app/

> **Author:** Rajana Praveen · B.Tech CSE (AI & ML), Reg. No: `12406920`  
> **Course:** INT396 — Unsupervised Learning (CA-1 Project)  
> **Problem Statement:** Smart India Hackathon 2026 · **PS ID: SIH26083** · *Ministry of Earth Sciences (MoES)*

---

## Overview

Conventional heat warnings rely on a single air-temperature cutoff (e.g., $T_{\max} \ge 40^\circ\text{C}$), even though dangerous thermal stress depends on **temperature, apparent temperature, relative humidity, wind speed, and wet-bulb temperature**, which vary sharply across Indian climates.

**AtmosAlert** applies unsupervised clustering to 10 years of daily weather data across all 36 Indian States and Union Territories, associates discovered heat stress regimes with real NCRB heat/sun-stroke mortality, benchmarks against the mandatory fixed $40^\circ\text{C}$ baseline, and delivers an interactive early-warning dashboard.

---

## Key Verified Results

| Evaluation Dimension | Result |
| :--- | :--- |
| **Dataset Scale** | `131,472` daily ERA5 rows (`36` States/UTs, `2013–2022`) + `360` NCRB/Census state-year rows |
| **Selected Model** | **K-Means (`k = 5`)** over 6 Z-score standardized meteorological features |
| **Cluster Quality** | **Silhouette = `0.3459`** · Davies-Bouldin = `0.8888` · Calinski-Harabasz = `84,388.3` |
| **Algorithm Benchmark** | Outperforms Agglomerative Ward (`0.2991`), GMM (`0.2139`), and DBSCAN (`1` cluster) |
| **Resampling Stability** | 10× 80% Bootstrap **ARI = `0.9916`** · Temporal Split (`2013–17` → `2018–22`) **ARI = `0.9689`** |
| **Health-Outcome Separation** | Kruskal-Wallis **$H = 37.33, p = 3.92 \times 10^{-8}$** (deaths) · **$H = 35.10, p = 1.16 \times 10^{-7}$** (rate/100k) |
| **Fixed `40°C` Baseline Gap** | Missed **`95.06%`** (`67,975 / 71,507`) high-stress days and **`1,437` deaths** across **`26` state-years** with `0` days $\ge 40^\circ\text{C}$ |

---

## Discovered Heat Stress Regimes (`k = 5`)

1. **Dry Extreme Heat (Critical — `14.94%` of days):** High daytime maxima (`35.99°C` centroid) and low humidity (`47.72%`). Peak Mar–May in Gujarat, Rajasthan, and Telangana. Endangers outdoor agricultural/construction workers and elderly residents.
2. **Humid Wet-Bulb Stress (High — `39.45%` of days):** High relative humidity (`79.02%`) and wet-bulb stress (`24.15°C`) with impaired sweat evaporation. Peak Aug–Oct across coastal, deltaic, and eastern states (Andhra Pradesh, Odisha, Goa, West Bengal).
3. **Warm Moderate Stress (Moderate — `12.54%` of days):** Transitional warm-humid days (`T_max 29.25°C`, `RH 81.34%`). Endangers unacclimated commuters, school children, and urban heat-island zones.
4. **Cool / Benign Baseline (Low — `29.28%` of days):** Mild seasonal baseline (`T_max 23.02°C`, `WB 13.98°C`).
5. **Cool Alpine Regime (Low — `3.79%` of days):** High-altitude cold baseline (`T_max 5.14°C`) in Ladakh, J&K, and Himachal Pradesh.

---

## Dashboard Modules (`streamlit_app.py`)

- **🛰️ India Satellite Map:** Esri satellite terrain overlaid with India State/UT boundaries, clickable state names, 2013–2022 year selector, and **Regime View vs. Deaths/100k Population Exposure** toggle.
- **🔬 Regimes, PCA & Silhouette:** Interactive **2D PCA Cluster Projection** (`PC1 = 65.8%`, `PC2 = 19.2%`) with labeled centroids, **Per-Regime Silhouette Plot**, centroid feature charts, and stability diagnostics.
- **🏥 Health & 40°C Baseline:** Kruskal-Wallis outcome separation table and breakdown of the `1,437` fatal deaths occurring in years with zero days $\ge 40^\circ\text{C}$.
- **📡 7-Day Live Forecast & Classifier:** Fetches live 7-day forecasts from Open-Meteo for any of the 36 State/UT cities using stored coordinates (**zero browser GPS permission required**) plus a manual scenario classifier with Z-score explainability.
- **📊 State-Year Data:** Filterable 360-row explorer with one-click CSV export.

---

## Data Sources & Integrity

- **Weather:** Open-Meteo Historical Weather API (ERA5 Reanalysis, 2013–2022)
- **Health Outcomes:** NCRB / MHA Heat & Sun-Stroke Deaths (Lok Sabha Unstarred Q.1546, Annexure-2, 31 July 2024)
- **Population:** RBI Handbook Table 1 (Census 2011 State-wise Population)
- **Missingness Policy:** Administrative boundary splits (pre-2014 AP/Telangana and 2013–2019 J&K/Ladakh) are strictly preserved as missing (`null`) rather than zero-imputed.

---

## Run Locally

```bash
pip install -r requirements.txt

# Option 1: Run the Streamlit app (same as deployed cloud version)
streamlit run streamlit_app.py

# Option 2: Regenerate ML pipeline outputs
python ml_pipeline.py

# Option 3: Run standalone local HTTP server
python server.py
```

---

## Project Structure

```text
├── streamlit_app.py                 # Streamlit Cloud entrypoint (deployed at atmosalert-unsup.streamlit.app)
├── ml_pipeline.py                   # K-Means, GMM, Ward, DBSCAN, PCA, ARI, Kruskal-Wallis & 40°C baseline
├── server.py                        # Local Python HTTP server + /api/classify & /api/forecast
├── requirements.txt                 # Python dependencies
├── .streamlit/config.toml           # Enforced light White & Sky-Blue Streamlit theme
├── outputs/
│   ├── dashboard_data.json          # Precomputed regimes, PCA visuals, state & annual summaries
│   ├── model_weights.json           # Version-independent JSON scaler & cluster centroids
│   ├── validation_metrics.json      # Silhouette, ARI, Kruskal-Wallis & baseline metrics
│   ├── state_year_regimes.csv       # Merged state-year regime + NCRB mortality dataset
│   └── model_artifacts.joblib       # Serialized scikit-learn StandardScaler & KMeans model
└── web/
    ├── india_states_latlon.geojson  # WGS84 India State/UT boundary GeoJSON
    └── index.html, styles.css, app.js
```
