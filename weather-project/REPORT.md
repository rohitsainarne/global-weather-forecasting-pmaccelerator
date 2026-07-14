# Global Weather Repository: Forecasting & Advanced Analysis Report

## PM Accelerator Mission

PM Accelerator, led by Dr. Nancy Li, helps aspiring and current product and tech professionals build hands-on portfolios and break into the industry through practical training, mentorship, and real project experience. Its non-profit arm, PMA Kids, provides free tech/product education to teenagers from underserved communities, working toward broader access and diversity in the industry. More at [pmaccelerator.io](https://www.pmaccelerator.io/).

---

## 1. Dataset Overview

- **Source**: [Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) (Kaggle, nelgiriyewithana)
- **Size**: 151,827 raw rows × 41 columns
- **Coverage**: 268 cities across 211 countries, daily updates from **16 May 2024 to 7 Jul 2026** (~783 calendar days)
- **Features**: temperature, wind, pressure, precipitation, humidity, visibility, UV index, 6 air-quality pollutants (CO, Ozone, NO₂, SO₂, PM2.5, PM10) + EPA/DEFRA indices, astronomy data (sunrise/sunset/moon phase)

---

## 2. Data Cleaning & Preprocessing (`src/01_data_cleaning.py`)

| Step | Finding / Action |
|---|---|
| Missing values | **None** in the raw file |
| Exact duplicate rows | 0 |
| Duplicate (location, timestamp) rows | 1 — removed |
| Physically impossible values | 1 row removed (temperature/humidity outside valid physical ranges) |
| Outlier capping (IQR × 3 rule) | Applied to 14 numeric columns; precipitation (26,652), visibility (32,042), and SO₂ (14,064) had the most extreme values, consistent with real weather data (most days are dry/clear, punctuated by heavy-rain or haze events) |
| Feature engineering | Parsed `last_updated` into date/year/month/day/hour/day-of-week/season; mapped 211 countries (including several written in French, Portuguese, Russian, Arabic, and Chinese in the raw data) to 6 continents |
| Normalization | Z-score scaled versions of 10 key numeric features created for modeling use |

**Final cleaned dataset**: 151,825 rows, 74 columns → `data/weather_cleaned.csv`

---

## 3. Exploratory Data Analysis

### 3.1 Global Temperature & Precipitation Trends

![Global Temp Trend](figures/01_global_avg_temp_trend.png)
![Global Precip Trend](figures/02_global_avg_precip_trend.png)

The global daily average temperature shows a clear annual seasonal cycle (peaking in Northern Hemisphere summer, since most sampled cities skew Northern Hemisphere), while precipitation is highly volatile day-to-day with no strong long-term trend.

### 3.2 Distributions

![Temp Distribution](figures/03_temperature_distribution.png)
![Precip Distribution](figures/04_precipitation_distribution.png)

Temperature is roughly bell-shaped, centered around the low-to-mid 20s °C. Precipitation (on days it rains) is heavily right-skewed — most rain events are light, with a long tail of heavy-rain days.

### 3.3 Regional & Seasonal Patterns

![Temp by Continent](figures/05_temperature_by_continent.png)
![Temp by Season](figures/06_temperature_by_season.png)

Africa and Oceania show the highest median temperatures; Europe the most variance (largest range of climates, from Arctic to Mediterranean). Summer and Autumn readings skew warmer, consistent with the sample's hemisphere mix.

### 3.4 Correlations

![Correlation Heatmap](figures/07_correlation_heatmap.png)

Notable relationships: temperature correlates negatively with humidity and cloud cover; UV index correlates positively with temperature and negatively with cloud cover; pollutant levels (CO, NO₂, SO₂) are strongly inter-correlated, suggesting shared urban/industrial sources.

### 3.5 Locations & Conditions

![Hottest Coldest](figures/08_hottest_coldest_locations.png)
![Top Conditions](figures/09_top_weather_conditions.png)
![Precip vs Humidity](figures/10_precip_vs_humidity.png)

"Partly cloudy" and "Sunny" dominate the condition field globally. Precipitation and humidity show a positive but noisy relationship — high humidity is necessary but not sufficient for rain.

---

## 4. Anomaly Detection (`src/03_anomaly_detection.py`)

Two complementary methods were applied:

1. **Per-location Z-score** (|z| > 3 on temperature, computed within each city's own history) → **346 anomalies (0.23%)**. This method is context-aware: a 35°C reading is normal in Dubai but anomalous in Oslo.
2. **Isolation Forest** (multivariate, 10 features: temp, wind, pressure, precip, humidity, cloud, visibility, UV, PM2.5, PM10; contamination = 2%) → **3,037 anomalies (2.00%)**.

Only 7 records were flagged by both methods, which makes sense — the Z-score method targets univariate, location-relative temperature extremes, while Isolation Forest targets unusual *combinations* of conditions (e.g., high temperature + high humidity + low pressure simultaneously), which is a different signal.

![Anomaly Detection](figures/11_anomaly_detection.png)
![Anomaly Feature Comparison](figures/12_anomaly_feature_comparison.png)

The feature-comparison boxplots show anomalous records have visibly wider spread and more extreme values across temperature, wind, precipitation, humidity, and PM2.5 — confirming the flagged points represent genuinely unusual weather/pollution combinations rather than noise. The top 20 most extreme anomalies (by Isolation Forest decision score) are saved in `outputs/top_20_anomalies.csv`.

---

## 5. Forecasting: Multiple Models & Ensemble (`src/04_forecasting.py`)

**Target**: Global daily average temperature (aggregated across all 268 cities), using `last_updated` for the time index.
**Setup**: 723 days train / 60 days held-out test (walk-forward, no leakage).

| Model | MAE (°C) | RMSE (°C) | MAPE (%) | R² |
|---|---|---|---|---|
| **Linear Regression (lag features)** | **0.244** | **0.324** | **1.09** | **0.872** |
| Ensemble (avg of top-3 ML models) | 0.266 | 0.343 | 1.19 | 0.857 |
| Random Forest (lag features) | 0.300 | 0.373 | 1.34 | 0.830 |
| XGBoost (lag features) | 0.300 | 0.383 | 1.34 | 0.821 |
| LightGBM (lag features) | 0.314 | 0.399 | 1.41 | 0.807 |
| Moving Average (7-day) | 0.349 | 0.468 | 1.55 | 0.733 |
| Holt-Winters Exponential Smoothing | 0.417 | 0.542 | 1.86 | 0.643 |
| Naive Persistence | 1.524 | 1.732 | 6.65 | -2.653 |
| SARIMA(2,1,2)(1,1,1,7) | 1.714 | 1.931 | 7.48 | -3.539 |

![Forecast Comparison](figures/13_forecast_comparison.png)
![Forecast MAE Comparison](figures/14_forecast_mae_comparison.png)

**Key insight**: Feature-engineered ML models (lag values + rolling stats + day-of-year sine/cosine encoding) dramatically outperform classical statistical time-series models here. SARIMA and the naive baseline struggle because the series has a strong annual seasonal component (period ≈ 365) that a 7-day seasonal order can't capture, while short lag/rolling features plus explicit day-of-year cyclic encoding let simple Linear Regression capture the seasonal + short-term persistence structure very effectively (R² = 0.87). The ensemble (average of the top-3 ML models) is competitive but doesn't beat the single best model here, since Linear Regression's errors are already low-variance and averaging it with slightly weaker models pulls performance down—a useful reminder that ensembling helps most when constituent models have more diverse, uncorrelated errors.

---

## 6. Advanced / Unique Analyses (`src/05_advanced_analysis.py`)

### 6.1 Climate Analysis

![Climate Monthly](figures/15_climate_monthly_by_continent.png)
![Climate Precip](figures/16_climate_precip_by_continent.png)
![YoY Comparison](figures/17_climate_yoy_comparison.png)

Each continent shows a distinct, repeatable monthly temperature curve. The year-over-year comparison (2024 vs 2025 vs partial 2026) shows the seasonal shape is highly consistent across years, a useful sanity check that the dataset reflects real climate signal rather than noise.

### 6.2 Environmental Impact (Air Quality)

![AQI Weather Corr](figures/18_air_quality_weather_correlation.png)
![EPA by Continent](figures/19_epa_index_by_continent.png)
![PM2.5 vs Wind](figures/20_pm25_vs_wind.png)

Wind speed shows a negative relationship with PM2.5 — higher wind disperses particulate pollution, a physically expected result that validates the data. Air quality (EPA index) varies substantially by continent, with Asia and Africa showing the widest spread, likely reflecting a mix of both heavily industrialized and cleaner rural monitoring locations.

### 6.3 Feature Importance (What Drives PM2.5?)

![Feature Importance](figures/21_feature_importance_pm25.png)

Using a Random Forest to predict PM2.5 from weather + location features (test R² = 0.60), both tree-based (Gini) and permutation importance agree that **longitude and latitude** (i.e., *where* you are) are the dominant predictors — reflecting that pollution is driven far more by regional industrialization/geography than by local weather alone. Among weather variables, temperature, UV index, and visibility carry the most signal, while precipitation matters least (rain's washout effect is real but secondary to location).

### 6.4 Spatial Analysis

![Spatial Temp PM2.5](figures/22_spatial_temp_pm25.png)
![Latitude vs Temp](figures/23_latitude_vs_temperature.png)

Plotting each city's coordinates directly reconstructs a recognizable world map purely from the data's lat/lon values. The latitude–temperature scatter confirms the expected "equator effect" — a quadratic-shaped relationship where temperatures peak near the equator and fall off toward both poles.

### 6.5 Geographical Patterns

![Country Comparisons](figures/24_country_comparisons.png)

The hottest average-temperature countries in the dataset are desert/Gulf nations (Saudi Arabia, Morocco, Turkmenistan), while the most polluted-by-PM2.5 countries skew toward South/Southeast and Central Asia — consistent with known global air-quality patterns.

---

## 7. Summary of Key Insights

1. The dataset is clean and reliable (no missing values, minimal duplicates), needing mainly outlier capping rather than heavy imputation.
2. ~2% of records represent genuinely unusual multivariate weather combinations (Isolation Forest), distinct from the smaller set of location-relative temperature extremes.
3. For short-to-medium horizon global temperature forecasting, **feature-engineered regression models beat classical time-series models** (SARIMA, Holt-Winters) on this dataset — largely because simple lag/rolling/cyclical features capture the dominant annual seasonality more directly than a weekly-seasonal ARIMA specification.
4. **Location matters more than weather** for predicting air pollution (PM2.5) — geography/industrialization is the dominant signal, with wind speed as the main weather-side lever (dispersion effect).
5. Classic geographic relationships (equator effect on temperature, regional pollution clusters) emerge clearly even from a relatively short (~2 year) daily sample, giving confidence in the dataset's real-world validity.

---

## 8. Limitations & Future Work

- The dataset provides one reading per city per day rather than full historical decades, limiting long-term climate-trend claims (this project treats it as a ~2-year snapshot with strong seasonal structure, not a climate-change detector).
- Forecasting was done on the *global aggregate* series for interpretability; per-city forecasting (268 parallel models) would be a natural extension and was left as future work given assessment time constraints.
- Prophet and deep learning approaches (LSTM/Temporal Fusion Transformer) were considered but omitted in favor of a broader, faster-to-train, easier-to-compare model set within the assessment timeline; SARIMA parameters could also be further tuned via grid search for a fairer comparison.
