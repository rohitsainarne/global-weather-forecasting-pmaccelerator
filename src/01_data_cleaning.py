"""
01_data_cleaning.py
Data Cleaning & Preprocessing for Global Weather Repository dataset.

Steps:
1. Load raw data
2. Parse datetime fields, engineer date parts
3. Check & handle missing values
4. Detect & cap outliers (IQR method) on key numeric columns
5. Map country -> continent
6. Normalize/scale numeric features (z-score) into separate columns for modeling
7. Save cleaned dataset
"""
import pandas as pd
import numpy as np
import pycountry_convert as pc
import warnings
warnings.filterwarnings("ignore")

RAW_PATH = "/mnt/user-data/uploads/GlobalWeatherRepository.csv"
OUT_PATH = "/home/claude/weather-project/data/weather_cleaned.csv"

def country_to_continent(country_name):
    overrides = {
        "United States of America": "North America", "United States": "North America",
        "Russia": "Europe/Asia", "Micronesia": "Oceania", "Congo": "Africa",
        "Democratic Republic of the Congo": "Africa", "Ivory Coast": "Africa",
        "North Korea": "Asia", "South Korea": "Asia", "Laos": "Asia",
        "Vatican City": "Europe", "Timor-Leste": "Asia", "Eswatini": "Africa",
        "Cape Verde": "Africa", "Palestine": "Asia", "Macedonia": "Europe",
        "Myanmar": "Asia", "Czech Republic (Czechia)": "Europe", "Czechia": "Europe",
        "Antigua and Barbuda": "North America", "Bahamas": "North America",
        "Brunei": "Asia", "United Kingdom": "Europe",
        # localized / alternate spellings found in the raw data
        "Democratic Republic of Congo": "Africa", "Fiji Islands": "Oceania",
        "Kyrghyzstan": "Asia", "Russia": "Europe", "Seychelles Islands": "Africa",
        "USA United States of America": "North America", "Kosovo": "Europe",
        "Malásia": "Asia", "Komoren": "Africa", "كولومبيا": "South America",
        "Estonie": "Europe", "Гватемала": "North America", "Inde": "Asia",
        "Letonia": "Europe", "Польша": "Europe", "Mexique": "North America",
        "Polônia": "Europe", "Marrocos": "Africa", "Турция": "Asia",
        "Saint-Vincent-et-les-Grenadines": "North America", "Saudi Arabien": "Asia",
        "Südkorea": "Asia", "Bélgica": "Europe", "Turkménistan": "Asia",
        "火鸡": "Asia", "Jemen": "Asia", "Cote d'Ivoire": "Africa",
    }
    if country_name in overrides:
        return overrides[country_name]
    try:
        code = pc.country_name_to_country_alpha2(country_name, cn_name_format="default")
        continent_code = pc.country_alpha2_to_continent_code(code)
        mapping = {
            "AF": "Africa", "AS": "Asia", "EU": "Europe",
            "NA": "North America", "SA": "South America",
            "OC": "Oceania", "AN": "Antarctica"
        }
        return mapping.get(continent_code, "Unknown")
    except Exception:
        return "Unknown"

def cap_outliers_iqr(series, k=3.0):
    """Cap outliers beyond k*IQR from Q1/Q3 (k=3 -> conservative, 'extreme outlier' rule)."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    return series.clip(lower, upper), (series < lower).sum() + (series > upper).sum()

def main():
    print("Loading raw data...")
    df = pd.read_csv(RAW_PATH)
    print(f"Raw shape: {df.shape}")

    # ---- Missing values ----
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print(f"Columns with missing values: {len(missing)}")
    if len(missing) > 0:
        print(missing)
        # Numeric -> median impute (grouped by location if possible), categorical -> mode
        for col in missing.index:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df.groupby("location_name")[col].transform(lambda x: x.fillna(x.median()))
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    # ---- Duplicates ----
    dupes = df.duplicated().sum()
    print(f"Exact duplicate rows: {dupes}")
    df = df.drop_duplicates()

    # duplicate (location, timestamp) pairs - keep first
    dupe_key = df.duplicated(subset=["location_name", "last_updated"]).sum()
    print(f"Duplicate location+timestamp rows: {dupe_key}")
    df = df.drop_duplicates(subset=["location_name", "last_updated"], keep="first")

    # ---- Datetime parsing & feature engineering ----
    df["last_updated"] = pd.to_datetime(df["last_updated"])
    df["date"] = df["last_updated"].dt.date
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["last_updated"].dt.year
    df["month"] = df["last_updated"].dt.month
    df["day"] = df["last_updated"].dt.day
    df["day_of_week"] = df["last_updated"].dt.dayofweek
    df["hour"] = df["last_updated"].dt.hour
    df["month_name"] = df["last_updated"].dt.month_name()
    df["season"] = df["month"].map({12:"Winter",1:"Winter",2:"Winter",
                                     3:"Spring",4:"Spring",5:"Spring",
                                     6:"Summer",7:"Summer",8:"Summer",
                                     9:"Autumn",10:"Autumn",11:"Autumn"})

    # ---- Continent mapping ----
    print("Mapping countries to continents...")
    unique_countries = df["country"].unique()
    country_map = {c: country_to_continent(c) for c in unique_countries}
    df["continent"] = df["country"].map(country_map)
    print(df["continent"].value_counts())

    # ---- Outlier detection & capping (key physical variables) ----
    outlier_cols = ["temperature_celsius", "wind_kph", "pressure_mb", "precip_mm",
                     "humidity", "visibility_km", "uv_index", "gust_kph",
                     "air_quality_PM2.5", "air_quality_PM10", "air_quality_Carbon_Monoxide",
                     "air_quality_Ozone", "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide"]
    outlier_report = {}
    for col in outlier_cols:
        df[col + "_capped"], n_out = cap_outliers_iqr(df[col])
        outlier_report[col] = int(n_out)
    print("\nOutliers capped per column (IQR*3 rule):")
    for k, v in outlier_report.items():
        print(f"  {k}: {v}")

    # sanity bounds (physically impossible values)
    before = len(df)
    df = df[(df["temperature_celsius"] >= -90) & (df["temperature_celsius"] <= 60)]
    df = df[(df["humidity"] >= 0) & (df["humidity"] <= 100)]
    df = df[df["precip_mm"] >= 0]
    print(f"\nRows removed for physically impossible values: {before - len(df)}")

    # ---- Normalization (z-score) for modeling-ready numeric features ----
    scale_cols = ["temperature_celsius", "wind_kph", "pressure_mb", "precip_mm",
                  "humidity", "cloud", "visibility_km", "uv_index",
                  "air_quality_PM2.5", "air_quality_PM10"]
    for col in scale_cols:
        mu, sigma = df[col].mean(), df[col].std()
        df[col + "_zscore"] = (df[col] - mu) / sigma

    print(f"\nFinal cleaned shape: {df.shape}")
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned dataset to {OUT_PATH}")

    # Save outlier report
    pd.Series(outlier_report).to_csv("/home/claude/weather-project/reports/outlier_report.csv")

if __name__ == "__main__":
    main()
