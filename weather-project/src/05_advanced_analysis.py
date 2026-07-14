"""
05_advanced_analysis.py
Advanced / Unique Analyses:
  A. Climate Analysis        - long-term seasonal/monthly patterns by continent
  B. Environmental Impact    - air quality correlation with weather parameters
  C. Feature Importance      - permutation + tree-based importance for predicting AQI
  D. Spatial Analysis        - geographic scatter of temperature/AQI on world coordinates
  E. Geographical Patterns   - country/continent-level comparisons
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")
DATA_PATH = "/home/claude/weather-project/data/weather_cleaned.csv"
FIG_DIR = "/home/claude/weather-project/figures"
OUT_DIR = "/home/claude/weather-project/outputs"

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"Saved {name}.png")

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    # =========================================================
    # A. CLIMATE ANALYSIS — monthly/seasonal patterns by continent
    # =========================================================
    monthly_cont = df.groupby(["continent", "month"])["temperature_celsius"].mean().reset_index()
    plt.figure(figsize=(12, 6))
    for cont in monthly_cont["continent"].unique():
        sub = monthly_cont[monthly_cont["continent"] == cont].sort_values("month")
        plt.plot(sub["month"], sub["temperature_celsius"], marker="o", label=cont)
    plt.xticks(range(1, 13))
    plt.title("Average Monthly Temperature by Continent", fontsize=14, weight="bold")
    plt.xlabel("Month"); plt.ylabel("Avg Temperature (°C)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    savefig("15_climate_monthly_by_continent")

    # Precip seasonality by continent
    monthly_precip = df.groupby(["continent", "month"])["precip_mm"].mean().reset_index()
    plt.figure(figsize=(12, 6))
    for cont in monthly_precip["continent"].unique():
        sub = monthly_precip[monthly_precip["continent"] == cont].sort_values("month")
        plt.plot(sub["month"], sub["precip_mm"], marker="o", label=cont)
    plt.xticks(range(1, 13))
    plt.title("Average Monthly Precipitation by Continent", fontsize=14, weight="bold")
    plt.xlabel("Month"); plt.ylabel("Avg Precipitation (mm)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    savefig("16_climate_precip_by_continent")

    # Year-over-year comparison (dataset spans 2024-2026)
    yearly = df.groupby(["year", "month"])["temperature_celsius"].mean().reset_index()
    plt.figure(figsize=(11, 6))
    for yr in sorted(yearly["year"].unique()):
        sub = yearly[yearly["year"] == yr]
        plt.plot(sub["month"], sub["temperature_celsius"], marker="o", label=str(yr))
    plt.xticks(range(1, 13))
    plt.title("Monthly Global Avg Temperature: Year-over-Year Comparison", fontsize=14, weight="bold")
    plt.xlabel("Month"); plt.ylabel("Avg Temperature (°C)")
    plt.legend(title="Year")
    savefig("17_climate_yoy_comparison")

    # =========================================================
    # B. ENVIRONMENTAL IMPACT — air quality vs weather correlation
    # =========================================================
    aqi_cols = ["air_quality_Carbon_Monoxide", "air_quality_Ozone", "air_quality_Nitrogen_dioxide",
                "air_quality_Sulphur_dioxide", "air_quality_PM2.5", "air_quality_PM10"]
    weather_cols = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb", "precip_mm",
                    "cloud", "visibility_km", "uv_index"]
    aqi_weather_corr = df[aqi_cols + weather_cols].corr().loc[aqi_cols, weather_cols]
    plt.figure(figsize=(10, 6))
    sns.heatmap(aqi_weather_corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("Air Quality Pollutants vs Weather Parameters (Correlation)", fontsize=13, weight="bold")
    savefig("18_air_quality_weather_correlation")

    # US EPA index distribution by continent
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x="continent", y="air_quality_us-epa-index", palette="rocket")
    plt.title("US EPA Air Quality Index by Continent", fontsize=13, weight="bold")
    plt.xticks(rotation=20)
    savefig("19_epa_index_by_continent")

    # PM2.5 vs wind speed (dispersion effect)
    plt.figure(figsize=(8, 6))
    sample = df.sample(min(8000, len(df)), random_state=42)
    plt.scatter(sample["wind_kph"], sample["air_quality_PM2.5"], alpha=0.15, s=10, color="#5c415d")
    plt.title("PM2.5 vs Wind Speed (higher wind disperses pollutants)", fontsize=13, weight="bold")
    plt.xlabel("Wind Speed (kph)"); plt.ylabel("PM2.5")
    plt.ylim(0, sample["air_quality_PM2.5"].quantile(0.98))
    savefig("20_pm25_vs_wind")

    # =========================================================
    # C. FEATURE IMPORTANCE — what drives PM2.5 (air quality)?
    # =========================================================
    target = "air_quality_PM2.5"
    feat_cols = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb", "precip_mm",
                 "cloud", "visibility_km", "uv_index", "latitude", "longitude"]
    X = df[feat_cols].fillna(df[feat_cols].median())
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    test_r2 = rf.score(X_test, y_test)
    print(f"RandomForest R2 on held-out test set (predicting PM2.5): {test_r2:.3f}")

    # Tree-based importance
    tree_importance = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)

    # Permutation importance (more robust, model-agnostic)
    perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
    perm_importance = pd.Series(perm.importances_mean, index=feat_cols).sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    tree_importance.plot(kind="barh", ax=axes[0], color="#2e86ab")
    axes[0].set_title("Feature Importance (Tree-based / Gini)")
    axes[0].invert_yaxis()
    perm_importance.plot(kind="barh", ax=axes[1], color="#d1495b")
    axes[1].set_title("Feature Importance (Permutation)")
    axes[1].invert_yaxis()
    plt.suptitle(f"What Drives PM2.5 Air Pollution? (RF test R²={test_r2:.2f})", fontsize=13, weight="bold", y=1.03)
    savefig("21_feature_importance_pm25")

    pd.DataFrame({"tree_importance": tree_importance, "permutation_importance": perm_importance})\
        .to_csv(f"{OUT_DIR}/feature_importance_pm25.csv")

    # =========================================================
    # D. SPATIAL ANALYSIS — geographic scatter
    # =========================================================
    loc_avg = df.groupby(["location_name", "latitude", "longitude"]).agg(
        avg_temp=("temperature_celsius", "mean"),
        avg_pm25=("air_quality_PM2.5", "mean"),
        avg_precip=("precip_mm", "mean")
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sc1 = axes[0].scatter(loc_avg["longitude"], loc_avg["latitude"], c=loc_avg["avg_temp"],
                          cmap="RdYlBu_r", s=40, edgecolor="k", linewidth=0.3)
    axes[0].set_title("Average Temperature by Location (World Map Coordinates)", fontsize=12, weight="bold")
    axes[0].set_xlabel("Longitude"); axes[0].set_ylabel("Latitude")
    plt.colorbar(sc1, ax=axes[0], label="Avg Temp (°C)", fraction=0.03)

    sc2 = axes[1].scatter(loc_avg["longitude"], loc_avg["latitude"], c=loc_avg["avg_pm25"],
                          cmap="YlOrRd", s=40, edgecolor="k", linewidth=0.3,
                          vmax=loc_avg["avg_pm25"].quantile(0.95))
    axes[1].set_title("Average PM2.5 by Location (World Map Coordinates)", fontsize=12, weight="bold")
    axes[1].set_xlabel("Longitude"); axes[1].set_ylabel("Latitude")
    plt.colorbar(sc2, ax=axes[1], label="Avg PM2.5", fraction=0.03)
    savefig("22_spatial_temp_pm25")

    # Latitude vs temperature relationship
    plt.figure(figsize=(9, 6))
    plt.scatter(loc_avg["latitude"], loc_avg["avg_temp"], alpha=0.6, color="#d1495b")
    z = np.polyfit(loc_avg["latitude"], loc_avg["avg_temp"], 2)
    xs = np.linspace(loc_avg["latitude"].min(), loc_avg["latitude"].max(), 100)
    plt.plot(xs, np.polyval(z, xs), color="black", lw=2, linestyle="--", label="Quadratic fit")
    plt.title("Temperature vs Latitude (distance from equator effect)", fontsize=13, weight="bold")
    plt.xlabel("Latitude"); plt.ylabel("Avg Temperature (°C)")
    plt.legend()
    savefig("23_latitude_vs_temperature")

    # =========================================================
    # E. GEOGRAPHICAL PATTERNS — country/continent comparisons
    # =========================================================
    country_stats = df.groupby("country").agg(
        avg_temp=("temperature_celsius", "mean"),
        avg_precip=("precip_mm", "mean"),
        avg_pm25=("air_quality_PM2.5", "mean"),
        avg_humidity=("humidity", "mean")
    ).reset_index()

    top_hot_countries = country_stats.sort_values("avg_temp", ascending=False).head(10)
    top_polluted_countries = country_stats.sort_values("avg_pm25", ascending=False).head(10)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=top_hot_countries, y="country", x="avg_temp", ax=axes[0], palette="Reds_r")
    axes[0].set_title("Top 10 Hottest Countries (avg °C)")
    sns.barplot(data=top_polluted_countries, y="country", x="avg_pm25", ax=axes[1], palette="Oranges_r")
    axes[1].set_title("Top 10 Most Polluted Countries (avg PM2.5)")
    savefig("24_country_comparisons")

    country_stats.sort_values("avg_temp", ascending=False).to_csv(f"{OUT_DIR}/country_climate_stats.csv", index=False)

    print("\nAdvanced analysis complete. All figures saved to", FIG_DIR)

if __name__ == "__main__":
    main()
