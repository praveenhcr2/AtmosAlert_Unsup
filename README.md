# ThermoWatch · SIH26083: Heat Stress Regime Discovery for Early Warning

**Smart India Hackathon 2026 | PS ID: SIH26083 | Ministry of Earth Sciences (MoES)**

## Overview
Standard heat warnings rely on a single fixed temperature threshold (e.g., $T_{\max} \ge 40^\circ\text{C}$), even though combinations of heat, humidity, wind, and wet-bulb temperature harm different populations across India.

This project implements:
1. **Unsupervised Heat Stress Regime Discovery (`ml_pipeline.py`)**: Clusters 131,472 daily ERA5 weather records (36 States/UTs, 2013–2022) across 6 thermal-meteorological features (`temperature_2m_mean`, `temperature_2m_max`, `apparent_temperature_max`, `relative_humidity_2m_mean`, `wind_speed_10m_mean`, `wet_bulb_temperature_2m_mean`).
2. **Clustering & Stability Validation**:
   - Compares K-Means ($k=3..6$), Gaussian Mixture Models, Agglomerative Ward Clustering, and DBSCAN.
   - Selected **$k=5$** (Silhouette = `0.3459`, Calinski-Harabasz = `84,388.3`, Davies-Bouldin = `0.8888`).
   - Resampling stability: **10x 80% Bootstrap ARI = `0.9916`**, **Temporal Split (2013–2017 vs. 2018–2022) ARI = `0.9689`**.
3. **Health-Outcome Association & Separation**:
   - Joins discovered daily regimes with NCRB/MHA `heat_sun_stroke_deaths` and RBI 2011 Census `heat_sun_stroke_deaths_per_100k_2011_population` (preserving official missingness).
   - **Kruskal-Wallis Outcome Separation**: $H = 37.33, p = 3.92 \times 10^{-8}$ (deaths); $H = 35.10, p = 1.16 \times 10^{-7}$ (per-100k rate).
4. **Mandatory Baseline (`T_max >= 40°C`)**:
   - Demonstrates that the fixed $40^\circ\text{C}$ threshold misses **95.06%** (`67,975 / 71,507`) of Critical/High-Stress regime days and **26 state-years (1,437 deaths)** where zero days reached $40^\circ\text{C}$.
5. **ThermoWatch-Style Advisory Dashboard (`server.py` + `web/`)**:
   - Interactive India Regime Map (36 States/UTs, 2013–2022 year selector)
   - Regime Centroids, Stability & Algorithm Diagnostics
   - Health Outcomes & $40^\circ\text{C}$ Baseline Comparison
   - Live Early Warning Simulator (`/api/classify`) with Explainable Z-Scores & Vulnerable Population Advisories
   - State-Year Explorer & CSV Export (`/api/export/csv`)

## How to Run
```bash
python ml_pipeline.py   # Generates outputs/ and model_artifacts.joblib
python server.py        # Starts dashboard at http://127.0.0.1:8083
```
