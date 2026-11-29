"""
SIH26083 - Heat Stress Regime Discovery for Early Warning
ML Clustering, Stability, Health-Outcome Association, and Baseline Comparison Pipeline.
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_raw" / "Heat_Stress_Regime_Discovery" / "datasets"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "apparent_temperature_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wet_bulb_temperature_2m_mean",
]

FEATURE_LABELS = {
    "temperature_2m_mean": "Mean Temp (°C)",
    "temperature_2m_max": "Max Temp (°C)",
    "apparent_temperature_max": "Apparent Max Temp (°C)",
    "relative_humidity_2m_mean": "Relative Humidity (%)",
    "wind_speed_10m_mean": "Wind Speed (m/s)",
    "wet_bulb_temperature_2m_mean": "Wet-Bulb Temp (°C)",
}

RANDOM_STATE = 42


def name_and_profile_regimes(centroids_df: pd.DataFrame) -> dict:
    """
    Assign interpretable meteorological & public-health regime names and
    endangered population profiles based on actual cluster centroids.
    """
    # Rank by apparent_temperature_max and wet_bulb_temperature_2m_mean
    # Identify distinct signatures:
    # - Highest T_max & lowest RH -> Dry Extreme Heat
    # - High Wet-Bulb & High RH & High Apparent Temp -> Humid Sultry / Wet-Bulb Stress
    # - Moderate-High Temp & Moderate RH -> Warm Transitional / Moderate Stress
    # - Lower Temp & Lower Apparent Temp -> Cool / Low-Stress Baseline
    # - If k=5, another distinct regime (e.g., Windy / Coastal Moderate or Cold Alpine)
    profiles = {}
    used_names = set()

    # Sort clusters by apparent_temperature_max descending
    ordered = centroids_df.sort_values("apparent_temperature_max", ascending=False)
    ranks = list(ordered.index)

    for idx_pos, cid in enumerate(ranks):
        row = centroids_df.loc[cid]
        tmax = row["temperature_2m_max"]
        app = row["apparent_temperature_max"]
        rh = row["relative_humidity_2m_mean"]
        wind = row["wind_speed_10m_mean"]
        wb = row["wet_bulb_temperature_2m_mean"]

        if idx_pos == 0 and rh < 55:
            name = "Dry Extreme Heat"
            short = "Dry Extreme"
            severity = "Critical"
            color = "#ef4444"
            endangered = [
                "Outdoor agricultural, construction & brick-kiln workers",
                "Elderly & infants in poorly ventilated housing",
                "Semi-arid & northern/central plains populations (heatstroke risk)",
            ]
            advisory = (
                "Issue Red/Orange Heat Advisory. Halt peak-afternoon outdoor labor (11:00–16:00), "
                "deploy mobile ORS & cooling shelters, and trigger hospital heat-stroke readiness."
            )
        elif wb >= 23.5 and rh >= 65 and "Humid Wet-Bulb Stress" not in used_names:
            name = "Humid Wet-Bulb Stress"
            short = "Humid Stress"
            severity = "High"
            color = "#f97316"
            endangered = [
                "Coastal, deltaic & eastern/southern urban residents (impaired sweat evaporation)",
                "Outdoor street vendors, port/dock & transit workers",
                "Individuals with cardiovascular, renal, or respiratory comorbidities",
            ]
            advisory = (
                "Trigger Wet-Bulb / Apparent-Temp Warning even if air temp < 40°C. "
                "Emphasize shaded ventilation, electric fans + misting, and hydration breaks."
            )
        elif idx_pos <= 1 and "Dry Extreme Heat" not in used_names and tmax >= 34:
            name = "Dry Extreme Heat"
            short = "Dry Extreme"
            severity = "Critical"
            color = "#ef4444"
            endangered = [
                "Outdoor agricultural & construction workers",
                "Rural & urban informal-settlement residents",
                "Elderly & outdoor commuters",
            ]
            advisory = (
                "Issue Red/Orange Heat Advisory. Restrict midday outdoor work and open cooling centers."
            )
        elif app >= 27 and "Warm Moderate Stress" not in used_names:
            name = "Warm Moderate Stress"
            short = "Warm Moderate"
            severity = "Moderate"
            color = "#eab308"
            endangered = [
                "Heat-unacclimated populations during early-summer transitions",
                "School children & midday commuters",
                "Dense urban heat-island neighborhoods",
            ]
            advisory = (
                "Issue Yellow Watch. Promote hydration, light clothing, and pre-season heat action readiness."
            )
        elif wind >= 4.0 and app >= 24 and "Windy / Coastal Warm" not in used_names:
            name = "Windy / Coastal Warm"
            short = "Windy Warm"
            severity = "Low-Moderate"
            color = "#3b82f6"
            endangered = [
                "Fishermen & coastal outdoor workers exposed to sustained humidity",
                "Elderly during calm-wind afternoon lulls",
            ]
            advisory = (
                "Maintain routine monitoring; monitor wet-bulb spikes when wind speed drops."
            )
        else:
            if "Cool / Benign Baseline" not in used_names:
                name = "Cool / Benign Baseline"
                short = "Mild / Cool" if tmax >= 20 else "Cool Baseline"
            else:
                name = f"Cool Alpine Regime"
                short = "Cool Alpine"
            severity = "Low"
            color = "#059669" if short == "Mild / Cool" else "#10b981"
            endangered = [
                "Minimal heat-stress burden; standard seasonal cold-weather precautions in alpine/northern zones",
            ]
            advisory = "No heatwave warning required. Maintain baseline meteorological monitoring."

        used_names.add(name)
        profiles[int(cid)] = {
            "regime_id": int(cid),
            "name": name,
            "short_name": short,
            "severity": severity,
            "color": color,
            "endangered_populations": endangered,
            "advisory": advisory,
        }

    return profiles


def main():
    print("Loading datasets...")
    daily = pd.read_csv(DATA_DIR / "era5_weather_daily_2013_2022.csv")
    merged = pd.read_csv(DATA_DIR / "heat_stress_merged_state_year_2013_2022.csv")

    daily["date"] = pd.to_datetime(daily["date"])
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month

    X_raw = daily[FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Stratified sample across states for O(N^2) silhouette & Agglomerative/DBSCAN comparison
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = (
        daily.groupby("state_ut", group_keys=False)
        .apply(lambda g: g.sample(n=min(420, len(g)), random_state=RANDOM_STATE))
        .index.to_numpy()
    )
    X_sample = X_scaled[sample_idx]
    print(f"Full daily rows: {len(daily):,} | Stratified evaluation sample: {len(sample_idx):,}")

    # 1. Compare K-Means across k = 3, 4, 5, 6
    k_sweep = []
    kmeans_models = {}
    for k in [3, 4, 5, 6]:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels_full = km.fit_predict(X_scaled)
        labels_sample = labels_full[sample_idx]
        sil = float(silhouette_score(X_sample, labels_sample))
        ch = float(calinski_harabasz_score(X_scaled, labels_full))
        db = float(davies_bouldin_score(X_scaled, labels_full))
        k_sweep.append({
            "k": k,
            "silhouette": round(sil, 4),
            "calinski_harabasz": round(ch, 1),
            "davies_bouldin": round(db, 4),
        })
        kmeans_models[k] = (km, labels_full)
        print(f"KMeans k={k}: Silhouette={sil:.4f}, CH={ch:.1f}, DB={db:.4f}")

    # Choose optimal k=4 (or highest silhouette among k>=4 for rich regime discovery)
    # Note: let's inspect k=4 vs k=3: k=4 separates Dry Extreme, Humid Wet-Bulb, Warm Moderate, Cool Baseline
    best_k = max([r for r in k_sweep if r["k"] >= 4], key=lambda r: r["silhouette"])["k"]
    km_best, labels_best = kmeans_models[best_k]
    print(f"Selected K-Means k={best_k} for primary regime discovery.")

    # 2. Compare clustering algorithms at k=best_k (KMeans vs GMM vs Agglomerative vs DBSCAN)
    algo_comparison = []

    # KMeans
    km_sil = float(silhouette_score(X_sample, labels_best[sample_idx]))
    algo_comparison.append({
        "algorithm": f"K-Means (k={best_k})",
        "clusters_found": best_k,
        "noise_pct": 0.0,
        "silhouette": round(km_sil, 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_sample, labels_best[sample_idx])), 4),
    })

    # GMM
    gmm = GaussianMixture(n_components=best_k, covariance_type="full", random_state=RANDOM_STATE)
    gmm_labels_sample = gmm.fit_predict(X_sample)
    algo_comparison.append({
        "algorithm": f"Gaussian Mixture (k={best_k})",
        "clusters_found": best_k,
        "noise_pct": 0.0,
        "silhouette": round(float(silhouette_score(X_sample, gmm_labels_sample)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_sample, gmm_labels_sample)), 4),
    })

    # Agglomerative (Ward) on sample
    agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    agg_labels_sample = agg.fit_predict(X_sample)
    algo_comparison.append({
        "algorithm": f"Agglomerative Ward (k={best_k})",
        "clusters_found": best_k,
        "noise_pct": 0.0,
        "silhouette": round(float(silhouette_score(X_sample, agg_labels_sample)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_sample, agg_labels_sample)), 4),
    })

    # DBSCAN on sample
    dbscan = DBSCAN(eps=0.85, min_samples=25)
    db_labels = dbscan.fit_predict(X_sample)
    non_noise = db_labels != -1
    n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    noise_pct = float((~non_noise).mean() * 100)
    db_sil = (
        float(silhouette_score(X_sample[non_noise], db_labels[non_noise]))
        if n_clusters_db >= 2 and non_noise.sum() > n_clusters_db
        else None
    )
    algo_comparison.append({
        "algorithm": "DBSCAN (eps=0.85, min=25)",
        "clusters_found": int(n_clusters_db),
        "noise_pct": round(noise_pct, 2),
        "silhouette": round(db_sil, 4) if db_sil is not None else None,
        "davies_bouldin": round(float(davies_bouldin_score(X_sample[non_noise], db_labels[non_noise])), 4) if n_clusters_db >= 2 else None,
    })

    # 3. Resampling & Temporal Stability (Adjusted Rand Index)
    ari_bootstrap = []
    for seed in range(10):
        sub_idx = rng.choice(len(X_scaled), size=int(0.8 * len(X_scaled)), replace=False)
        km_sub = KMeans(n_clusters=best_k, n_init=10, random_state=seed)
        km_sub.fit(X_scaled[sub_idx])
        pred_on_full = km_sub.predict(X_scaled[sample_idx])
        ari_bootstrap.append(float(adjusted_rand_score(labels_best[sample_idx], pred_on_full)))

    # Temporal split stability: fit on 2013-2017, predict on 2018-2022
    mask_early = (daily["year"] <= 2017).values
    km_early = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE).fit(X_scaled[mask_early])
    ari_temporal = float(adjusted_rand_score(labels_best[~mask_early], km_early.predict(X_scaled[~mask_early])))

    # Per-cluster silhouette on sample
    sil_samples = silhouette_samples(X_sample, labels_best[sample_idx])

    # 4. Regime Centroids & Profiling
    daily["regime_id"] = labels_best
    centroids_df = daily.groupby("regime_id")[FEATURES].mean()
    profiles = name_and_profile_regimes(centroids_df)

    # Map regime_id -> name
    daily["regime_name"] = daily["regime_id"].map(lambda c: profiles[c]["name"])

    regime_summaries = []
    for cid, prof in sorted(profiles.items(), key=lambda kv: centroids_df.loc[kv[0], "apparent_temperature_max"], reverse=True):
        sub = daily[daily["regime_id"] == cid]
        c_sil = float(sil_samples[labels_best[sample_idx] == cid].mean())
        top_states = (
            sub.groupby("state_ut").size()
            .sort_values(ascending=False)
            .head(5)
        )
        peak_months = sub["month"].value_counts().head(3).index.tolist()
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        regime_summaries.append({
            **prof,
            "days_count": int(len(sub)),
            "days_pct": round(float(len(sub) / len(daily) * 100), 2),
            "cluster_silhouette": round(c_sil, 4),
            "centroids": {f: round(float(centroids_df.loc[cid, f]), 2) for f in FEATURES},
            "stds": {f: round(float(sub[f].std()), 2) for f in FEATURES},
            "peak_months": [month_names[m - 1] for m in peak_months],
            "top_states": [{"state_ut": s, "days": int(d)} for s, d in top_states.items()],
        })

    # 5. Aggregate daily regimes to state-year & merge with health outcomes
    state_year_counts = (
        daily.groupby(["state_ut", "year", "regime_id"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for cid in profiles:
        if cid not in state_year_counts.columns:
            state_year_counts[cid] = 0

    # Rename columns cleanly
    regime_day_cols = {}
    for cid, prof in profiles.items():
        col_name = f"regime_{cid}_days"
        regime_day_cols[cid] = col_name
        state_year_counts = state_year_counts.rename(columns={cid: col_name})

    # Identify dominant overall regime & dominant warm-stress regime (excluding Cool Baseline)
    cool_ids = [cid for cid, p in profiles.items() if p["severity"] == "Low"]
    stress_ids = [cid for cid, p in profiles.items() if p["severity"] != "Low"]

    def get_dominant_stress(row):
        best_c = max(stress_ids, key=lambda c: row[f"regime_{c}_days"])
        if row[f"regime_{best_c}_days"] == 0:
            best_c = max(profiles.keys(), key=lambda c: row[f"regime_{c}_days"])
        return profiles[best_c]["name"]

    state_year_counts["dominant_stress_regime"] = state_year_counts.apply(get_dominant_stress, axis=1)
    state_year_counts["high_stress_days"] = sum(
        state_year_counts[f"regime_{cid}_days"]
        for cid, p in profiles.items()
        if p["severity"] in ("Critical", "High")
    )

    # Merge with official merged dataset (preserve NaN!)
    sy = merged.merge(state_year_counts, on=["state_ut", "year"], how="left")

    # Add coordinates per state_ut
    coords = daily.groupby("state_ut")[["latitude", "longitude"]].first().reset_index()
    sy = sy.merge(coords, on="state_ut", how="left")

    # 6. Health-Outcome Association & Outcome Separation
    valid_deaths = sy[sy["heat_sun_stroke_deaths"].notna()].copy()
    valid_rates = sy[sy["heat_sun_stroke_deaths_per_100k_2011_population"].notna()].copy()

    # Group outcomes by dominant_stress_regime
    outcome_by_regime = []
    groups_deaths = []
    groups_rates = []
    group_names = []

    for r_summary in regime_summaries:
        rname = r_summary["name"]
        sub_d = valid_deaths[valid_deaths["dominant_stress_regime"] == rname]
        sub_r = valid_rates[valid_rates["dominant_stress_regime"] == rname]
        if len(sub_d) > 0:
            groups_deaths.append(sub_d["heat_sun_stroke_deaths"].values)
            group_names.append(rname)
        if len(sub_r) > 0:
            groups_rates.append(sub_r["heat_sun_stroke_deaths_per_100k_2011_population"].values)

        # Spearman correlation between this regime's annual days and deaths / rate
        cid = r_summary["regime_id"]
        col = f"regime_{cid}_days"
        rho_d, p_d = stats.spearmanr(valid_deaths[col], valid_deaths["heat_sun_stroke_deaths"])
        rho_r, p_r = stats.spearmanr(valid_rates[col], valid_rates["heat_sun_stroke_deaths_per_100k_2011_population"])

        outcome_by_regime.append({
            "regime_id": cid,
            "regime_name": rname,
            "severity": r_summary["severity"],
            "color": r_summary["color"],
            "state_years_dominant": int(len(sub_d)),
            "total_deaths_when_dominant": int(sub_d["heat_sun_stroke_deaths"].sum()) if len(sub_d) else 0,
            "mean_deaths_when_dominant": round(float(sub_d["heat_sun_stroke_deaths"].mean()), 2) if len(sub_d) else 0.0,
            "median_deaths_when_dominant": round(float(sub_d["heat_sun_stroke_deaths"].median()), 2) if len(sub_d) else 0.0,
            "mean_rate_per_100k": round(float(sub_r["heat_sun_stroke_deaths_per_100k_2011_population"].mean()), 4) if len(sub_r) else 0.0,
            "spearman_days_vs_deaths": round(float(rho_d), 4),
            "spearman_days_vs_deaths_p": float(p_d),
            "spearman_days_vs_rate": round(float(rho_r), 4),
            "spearman_days_vs_rate_p": float(p_r),
        })

    kw_deaths_stat, kw_deaths_p = stats.kruskal(*groups_deaths)
    kw_rates_stat, kw_rates_p = stats.kruskal(*groups_rates)

    # 7. Mandatory Fixed Temperature Threshold Baseline (T_max >= 40C)
    # Daily gap analysis: how many Critical/High regime days occur when T_max < 40C?
    critical_high_ids = [cid for cid, p in profiles.items() if p["severity"] in ("Critical", "High")]
    is_crit_high = daily["regime_id"].isin(critical_high_ids)
    is_t40 = daily["temperature_2m_max"] >= 40.0

    crit_high_days_total = int(is_crit_high.sum())
    t40_days_total = int(is_t40.sum())
    missed_by_t40 = int((is_crit_high & (~is_t40)).sum())
    missed_pct = round(missed_by_t40 / max(crit_high_days_total, 1) * 100, 2)

    # Baseline outcome association: days_max_temp_at_least_40c vs deaths
    rho_t40_d, p_t40_d = stats.spearmanr(valid_deaths["days_max_temp_at_least_40c"], valid_deaths["heat_sun_stroke_deaths"])
    rho_t40_r, p_t40_r = stats.spearmanr(valid_rates["days_max_temp_at_least_40c"], valid_rates["heat_sun_stroke_deaths_per_100k_2011_population"])

    # Regime high_stress_days vs deaths
    rho_reg_d, p_reg_d = stats.spearmanr(valid_deaths["high_stress_days"], valid_deaths["heat_sun_stroke_deaths"])
    rho_reg_r, p_reg_r = stats.spearmanr(valid_rates["high_stress_days"], valid_rates["heat_sun_stroke_deaths_per_100k_2011_population"])

    # State-years with >=10 heat deaths but 0 days >= 40C (hidden humid/moderate heat fatalities!)
    hidden_fatal_sy = valid_deaths[(valid_deaths["days_max_temp_at_least_40c"] == 0) & (valid_deaths["heat_sun_stroke_deaths"] >= 10)]
    hidden_fatal_states = (
        hidden_fatal_sy.groupby("state_ut")["heat_sun_stroke_deaths"]
        .sum()
        .sort_values(ascending=False)
        .to_dict()
    )

    baseline_comparison = {
        "baseline_rule": "Daily Max Temperature >= 40.0°C (simplified fixed threshold, not full IMD heatwave criteria)",
        "t40_days_total": t40_days_total,
        "regime_high_stress_days_total": crit_high_days_total,
        "high_stress_days_below_40c": missed_by_t40,
        "pct_high_stress_missed_by_40c": missed_pct,
        "baseline_spearman_deaths": round(float(rho_t40_d), 4),
        "baseline_spearman_deaths_p": float(p_t40_d),
        "baseline_spearman_rate": round(float(rho_t40_r), 4),
        "regime_spearman_deaths": round(float(rho_reg_d), 4),
        "regime_spearman_deaths_p": float(p_reg_d),
        "regime_spearman_rate": round(float(rho_reg_r), 4),
        "hidden_fatal_state_years_count": int(len(hidden_fatal_sy)),
        "hidden_fatal_deaths_total": int(hidden_fatal_sy["heat_sun_stroke_deaths"].sum()),
        "hidden_fatal_top_states": {k: int(v) for k, v in list(hidden_fatal_states.items())[:8]},
    }

    # 8. Build State-level 10-year summary for the India Regime Map
    state_profiles = []
    for state, grp in sy.groupby("state_ut"):
        # Dominant stress regime over 10 years
        dom_regime = grp["dominant_stress_regime"].mode().iloc[0]
        total_d = grp["heat_sun_stroke_deaths"].sum(min_count=1)
        mean_rate = grp["heat_sun_stroke_deaths_per_100k_2011_population"].mean()
        pop_2011 = grp["population_2011_persons"].dropna().iloc[0] if grp["population_2011_persons"].notna().any() else None

        regime_days_10y = {
            profiles[cid]["name"]: int(grp[f"regime_{cid}_days"].sum())
            for cid in profiles
        }
        state_profiles.append({
            "state_ut": state,
            "location": grp["location"].iloc[0],
            "latitude": round(float(grp["latitude"].iloc[0]), 4),
            "longitude": round(float(grp["longitude"].iloc[0]), 4),
            "dominant_stress_regime": dom_regime,
            "total_deaths_2013_2022": int(total_d) if pd.notna(total_d) else None,
            "mean_rate_per_100k": round(float(mean_rate), 4) if pd.notna(mean_rate) else None,
            "population_2011": int(pop_2011) if pop_2011 is not None else None,
            "mean_temp_c": round(float(grp["mean_temperature_c"].mean()), 2),
            "highest_max_temp_c": round(float(grp["highest_daily_max_temperature_c"].max()), 2),
            "mean_apparent_max_c": round(float(grp["mean_apparent_max_temperature_c"].mean()), 2),
            "mean_humidity_pct": round(float(grp["mean_relative_humidity_pct"].mean()), 2),
            "mean_wind_m_s": round(float(grp["mean_wind_speed_m_s"].mean()), 2),
            "mean_wet_bulb_c": round(float(grp["mean_wet_bulb_temperature_c"].mean()), 2),
            "days_ge_40c_10y": int(grp["days_max_temp_at_least_40c"].sum()),
            "high_stress_days_10y": int(grp["high_stress_days"].sum()),
            "regime_days_10y": regime_days_10y,
        })

    # Annual national trend (2013-2022)
    annual_trends = []
    for yr, grp in sy.groupby("year"):
        annual_trends.append({
            "year": int(yr),
            "total_deaths": int(grp["heat_sun_stroke_deaths"].sum(min_count=1)),
            "days_ge_40c": int(grp["days_max_temp_at_least_40c"].sum()),
            "high_stress_days": int(grp["high_stress_days"].sum()),
            "regime_days": {
                profiles[cid]["name"]: int(grp[f"regime_{cid}_days"].sum())
                for cid in profiles
            },
        })

    validation_metrics = {
        "selected_k": best_k,
        "daily_rows": int(len(daily)),
        "states_uts": int(daily["state_ut"].nunique()),
        "years": "2013–2022",
        "k_sweep": k_sweep,
        "algorithm_comparison": algo_comparison,
        "stability": {
            "bootstrap_ari_mean": round(float(np.mean(ari_bootstrap)), 4),
            "bootstrap_ari_std": round(float(np.std(ari_bootstrap)), 4),
            "bootstrap_ari_min": round(float(np.min(ari_bootstrap)), 4),
            "temporal_split_ari": round(ari_temporal, 4),
        },
        "outcome_separation": {
            "kruskal_wallis_deaths_H": round(float(kw_deaths_stat), 4),
            "kruskal_wallis_deaths_p": float(kw_deaths_p),
            "kruskal_wallis_rates_H": round(float(kw_rates_stat), 4),
            "kruskal_wallis_rates_p": float(kw_rates_p),
            "valid_death_state_years": int(len(valid_deaths)),
            "valid_rate_state_years": int(len(valid_rates)),
        },
        "baseline_comparison": baseline_comparison,
    }

    # Save outputs
    sy.to_csv(OUT_DIR / "state_year_regimes.csv", index=False)

    # Clean NaN to None for JSON serialization
    sy_records = json.loads(sy.to_json(orient="records"))

    # 9. PCA 2D projection & Per-Cluster Silhouette Profile for Visual Cluster Plots
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca_all = pca.fit_transform(X_scaled)
    centroids_pca = pca.transform(km_best.cluster_centers_)

    # Sample ~400 points per regime (2,000 total) for crisp fast browser scatter plot
    pca_points = []
    for cid in profiles:
        c_mask = labels_best[sample_idx] == cid
        c_indices = sample_idx[c_mask]
        take = rng.choice(c_indices, size=min(360, len(c_indices)), replace=False)
        for idx_row in take:
            pca_points.append({
                "x": round(float(X_pca_all[idx_row, 0]), 3),
                "y": round(float(X_pca_all[idx_row, 1]), 3),
                "regime_id": int(cid),
                "state_ut": daily.iloc[idx_row]["state_ut"],
                "tmax": round(float(daily.iloc[idx_row]["temperature_2m_max"]), 1),
                "rh": round(float(daily.iloc[idx_row]["relative_humidity_2m_mean"]), 0),
                "wb": round(float(daily.iloc[idx_row]["wet_bulb_temperature_2m_mean"]), 1),
            })

    pca_centroids = [
        {
            "regime_id": int(cid),
            "name": profiles[cid]["name"],
            "short_name": profiles[cid]["short_name"],
            "color": profiles[cid]["color"],
            "x": round(float(centroids_pca[cid, 0]), 3),
            "y": round(float(centroids_pca[cid, 1]), 3),
        }
        for cid in profiles
    ]

    # Sorted silhouette bands (30 quantile points per cluster) for Silhouette Plot
    sil_bands = []
    for r_sum in regime_summaries:
        cid = r_sum["regime_id"]
        vals = np.sort(sil_samples[labels_best[sample_idx] == cid])
        q_idx = np.linspace(0, len(vals) - 1, 30, dtype=int)
        sil_bands.append({
            "regime_id": int(cid),
            "name": r_sum["name"],
            "short_name": r_sum["short_name"],
            "color": r_sum["color"],
            "mean": r_sum["cluster_silhouette"],
            "sorted_values": [round(float(v), 4) for v in vals[q_idx]],
        })

    pca_data = {
        "explained_variance_pct": [round(float(v * 100), 1) for v in pca.explained_variance_ratio_],
        "points": pca_points,
        "centroids": pca_centroids,
        "silhouette_bands": sil_bands,
        "overall_silhouette": round(float(km_sil), 4),
    }

    dashboard_data = {
        "project": {
            "ps_id": "SIH26083",
            "title": "AtmosAlert — India Heat Stress Regime Atlas",
            "ministry": "Ministry of Earth Sciences (MoES)",
            "features": FEATURES,
            "feature_labels": FEATURE_LABELS,
        },
        "validation": validation_metrics,
        "regimes": regime_summaries,
        "pca_visuals": pca_data,
        "outcome_by_regime": outcome_by_regime,
        "state_profiles": state_profiles,
        "annual_trends": annual_trends,
        "state_year_records": sy_records,
    }

    with open(OUT_DIR / "validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(validation_metrics, f, indent=2)

    with open(OUT_DIR / "dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, indent=2)

    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": km_best,
            "features": FEATURES,
            "profiles": profiles,
        },
        OUT_DIR / "model_artifacts.joblib",
    )

    print("\n=== SUMMARY ===")
    print(f"Best k={best_k} | Silhouette={km_sil:.4f} | Bootstrap ARI={np.mean(ari_bootstrap):.4f} | Temporal ARI={ari_temporal:.4f}")
    print(f"Outcome Separation (Kruskal-Wallis Deaths): H={kw_deaths_stat:.2f}, p={kw_deaths_p:.2e}")
    print(f"Baseline T>=40C missed {missed_by_t40:,} / {crit_high_days_total:,} ({missed_pct}%) high-stress days!")
    print(f"Artifacts written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
