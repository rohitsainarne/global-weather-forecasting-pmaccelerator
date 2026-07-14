"""
02_eda.py
Exploratory Data Analysis: trends, correlations, distributions for temperature & precipitation.
Saves figures to /home/claude/weather-project/figures/
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="deep")
FIG_DIR = "/home/claude/weather-project/figures"
DATA_PATH = "/home/claude/weather-project/data/weather_cleaned.csv"

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"Saved {name}.png")

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date", "last_updated"])

    # ---------------- 1. Global daily average temperature trend ----------------
    daily_temp = df.groupby("date")["temperature_celsius"].mean().reset_index()
    plt.figure(figsize=(13, 5))
    plt.plot(daily_temp["date"], daily_temp["temperature_celsius"], color="#d1495b", lw=1.2)
    plt.title("Global Average Daily Temperature Over Time", fontsize=14, weight="bold")
    plt.xlabel("Date"); plt.ylabel("Temperature (°C)")
    savefig("01_global_avg_temp_trend")

    # ---------------- 2. Global daily average precipitation trend ----------------
    daily_precip = df.groupby("date")["precip_mm"].mean().reset_index()
    plt.figure(figsize=(13, 5))
    plt.plot(daily_precip["date"], daily_precip["precip_mm"], color="#2e86ab", lw=1.2)
    plt.title("Global Average Daily Precipitation Over Time", fontsize=14, weight="bold")
    plt.xlabel("Date"); plt.ylabel("Precipitation (mm)")
    savefig("02_global_avg_precip_trend")

    # ---------------- 3. Temperature distribution ----------------
    plt.figure(figsize=(9, 5))
    sns.histplot(df["temperature_celsius"], bins=60, kde=True, color="#d1495b")
    plt.title("Distribution of Temperature (°C)", fontsize=14, weight="bold")
    savefig("03_temperature_distribution")

    # ---------------- 4. Precipitation distribution (log scale, most days are 0) ----------------
    plt.figure(figsize=(9, 5))
    nonzero = df[df["precip_mm"] > 0]["precip_mm"]
    sns.histplot(nonzero, bins=60, kde=True, color="#2e86ab")
    plt.title("Distribution of Precipitation (mm), Non-Zero Days Only", fontsize=14, weight="bold")
    plt.xlabel("Precipitation (mm)")
    savefig("04_precipitation_distribution")

    # ---------------- 5. Temperature by continent (boxplot) ----------------
    plt.figure(figsize=(11, 5))
    order = df.groupby("continent")["temperature_celsius"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="continent", y="temperature_celsius", order=order, palette="coolwarm")
    plt.title("Temperature Distribution by Continent", fontsize=14, weight="bold")
    plt.xticks(rotation=20); plt.xlabel(""); plt.ylabel("Temperature (°C)")
    savefig("05_temperature_by_continent")

    # ---------------- 6. Seasonal temperature pattern ----------------
    plt.figure(figsize=(9, 5))
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    sns.boxplot(data=df, x="season", y="temperature_celsius", order=season_order, palette="Set2")
    plt.title("Temperature Distribution by Season", fontsize=14, weight="bold")
    savefig("06_temperature_by_season")

    # ---------------- 7. Correlation heatmap of key numeric features ----------------
    corr_cols = ["temperature_celsius", "wind_kph", "pressure_mb", "precip_mm", "humidity",
                 "cloud", "visibility_km", "uv_index", "air_quality_PM2.5", "air_quality_PM10",
                 "air_quality_Carbon_Monoxide", "air_quality_Ozone", "air_quality_Nitrogen_dioxide",
                 "air_quality_Sulphur_dioxide", "latitude"]
    corr = df[corr_cols].corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
                cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
    plt.title("Correlation Matrix: Weather & Air Quality Features", fontsize=14, weight="bold")
    savefig("07_correlation_heatmap")

    # ---------------- 8. Top 15 hottest & coldest locations (avg) ----------------
    loc_temp = df.groupby("location_name")["temperature_celsius"].mean().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    loc_temp.tail(15).plot(kind="barh", ax=axes[0], color="#d1495b")
    axes[0].set_title("15 Hottest Locations (avg °C)")
    loc_temp.head(15).plot(kind="barh", ax=axes[1], color="#2e86ab")
    axes[1].set_title("15 Coldest Locations (avg °C)")
    savefig("08_hottest_coldest_locations")

    # ---------------- 9. Weather condition frequency ----------------
    plt.figure(figsize=(9, 6))
    top_conditions = df["condition_text"].value_counts().head(15)
    sns.barplot(x=top_conditions.values, y=top_conditions.index, palette="viridis")
    plt.title("15 Most Common Weather Conditions", fontsize=14, weight="bold")
    plt.xlabel("Count")
    savefig("09_top_weather_conditions")

    # ---------------- 10. Precip vs Humidity scatter ----------------
    plt.figure(figsize=(8, 6))
    sample = df.sample(min(8000, len(df)), random_state=42)
    plt.scatter(sample["humidity"], sample["precip_mm"], alpha=0.15, s=10, color="#2e86ab")
    plt.title("Precipitation vs Humidity", fontsize=14, weight="bold")
    plt.xlabel("Humidity (%)"); plt.ylabel("Precipitation (mm)")
    savefig("10_precip_vs_humidity")

    print("\nEDA complete. All figures saved to", FIG_DIR)

if __name__ == "__main__":
    main()
