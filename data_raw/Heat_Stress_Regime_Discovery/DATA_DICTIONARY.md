# Data dictionary

## Daily weather CSV
- `state_ut`, `location`, `date`: sampling point identity and date
- `temperature_2m_mean`, `temperature_2m_max`: 2m air temperature (°C)
- `apparent_temperature_max`: daily maximum apparent temperature (°C)
- `relative_humidity_2m_mean`: mean relative humidity (%)
- `wind_speed_10m_mean`: mean 10m wind speed (m/s)
- `wet_bulb_temperature_2m_mean`: wet-bulb temperature (°C)
- `latitude`, `longitude`: sampling point coordinates
- `weather_source`, `weather_model`: source/model metadata

## Annual weather summary
- `days_observed`: distinct dates represented
- `mean_temperature_c`, `mean_daily_max_temperature_c`, `highest_daily_max_temperature_c`
- `mean_apparent_max_temperature_c`, `mean_relative_humidity_pct`
- `mean_wind_speed_m_s`, `mean_wet_bulb_temperature_c`
- `days_max_temp_at_least_40c`: count of days with daily max temperature >= 40°C

## Health and population
- `heat_sun_stroke_deaths`: annual reported NCRB/MHA heat/sun-stroke deaths; missing when not separately comparable
- `population_2011_persons`: RBI 2011 population denominator; missing when current-boundary value cannot be supported
- `heat_sun_stroke_deaths_per_100k_2011_population`: calculated only where both values exist
- `data_note` and `interpretation_warning`: provenance and caveats
