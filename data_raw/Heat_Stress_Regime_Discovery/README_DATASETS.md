# Heat Stress Regime Discovery — Dataset Pack

## Dataset files
1. `era5_weather_daily_2013_2022.csv` — daily weather data for 36 representative state/UT sampling points (131,472 rows).
2. `era5_weather_annual_state_summary_2013_2022.csv` — annual weather summaries (360 rows).
3. `ncrb_heat_sun_stroke_deaths_2013_2022.csv` — NCRB/MHA annual heat/sun-stroke deaths, as tabled in Lok Sabha Q.1546 Annexure-2 (360 rows).
4. `census_population_2011_state_ut.csv` — RBI/Census 2011 population values (36 current state/UT rows; some current-boundary splits unavailable).
5. `heat_stress_merged_state_year_2013_2022.csv` — annual state/UT weather + reported death counts + 2011 population denominator (360 rows).

## Official source links
- NCRB/MHA heat/sun-stroke deaths: Lok Sabha Unstarred Question No.1546, Annexure-2, 31 July 2024:
  https://sansad.in/getFile/loksabhaquestions/annex/182/AU1546_oN2XZ2.pdf?source=pqals
- 2011 population: RBI Table 1, State-wise Total Population:
  https://www.rbi.org.in/Scripts/PublicationsView.aspx?id=22789
- Weather: Open-Meteo Historical Weather API (ERA5 model):
  https://open-meteo.com/en/docs/historical-weather-api

## Important data limitations
- ERA5 values are reanalysis-derived, not direct weather-station observations. Each state/UT is represented by one sampling point; this is not a state-wide spatial average.
- NCRB figures are reported deaths due to heat/sun stroke. They do not measure all indirect heat-attributable deaths, hospitalizations, or morbidity.
- The source footnotes state that erstwhile Jammu & Kashmir figures include present-day Ladakh during 2013–2019. Those values are left missing for current J&K and Ladakh rather than arbitrarily allocated.
- The source reports the erstwhile combined Dadra & Nagar Haveli and Daman & Diu row for 2013–2019; the combined geography is retained.
- Telangana was created in 2014. The 2013 Andhra Pradesh value is for pre-bifurcation Andhra Pradesh, so it is not assigned to current Andhra Pradesh or Telangana. Telangana 2013 is missing, not zero.
- RBI 2011 population table gives undivided Andhra Pradesh (84,581 thousand), not a separate current Andhra Pradesh/Telangana split. Both current rows are left missing rather than inventing a split.
- RBI 2011 Jammu & Kashmir population includes present-day Ladakh and is not split; both current J&K and Ladakh population fields are therefore left missing, and Ladakh has no separate 2011 row in that RBI table.
- Dadra & Nagar Haveli and Daman & Diu 2011 population is combined by summing the two official RBI rows (344 + 243 = 587 thousand).
- Population is a fixed 2011 denominator for 2013–2022, not annual population estimates. Per-100k rates are approximate/historical and missing where comparable population is unavailable.
- Missing values are not zero. Do not fill missing health counts or population denominators with zero.
- Annual aggregation is useful for health association analysis, but unsupervised regime discovery should primarily use daily weather features. Do not train clustering on the merged annual table alone.

## Suggested next project stage
1. Cluster daily weather features (temperature, apparent temperature, humidity, wind, wet-bulb temperature) after scaling.
2. Compare K-Means, Agglomerative Clustering, and DBSCAN (or HDBSCAN if installed).
3. Evaluate silhouette score where defined, cluster size balance, and resampling stability using Adjusted Rand Index.
4. Aggregate discovered daily regime labels by state/year and compare regime frequencies with NCRB reported deaths cautiously.
5. Compare against a fixed temperature-threshold baseline (e.g. max temperature >= 40°C) and clearly state this is a simplified baseline, not the complete IMD heatwave definition.
6. Avoid causal claims: observational state-year association does not establish that a regime caused deaths.
