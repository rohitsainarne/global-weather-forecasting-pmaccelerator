"""
03_anomaly_detection.py
Advanced EDA: Anomaly detection on weather data using two complementary methods:
  1. Statistical: Z-score outlier flagging per location (context-aware)
  2. ML-based: Isolation Forest on a multivariate feature set

Outputs anomaly counts + a visualization of flagged anomalies on the temperature series.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")
DATA_PATH = "/home/claude/weather-project/data/weather_cleaned.csv"
FIG_DIR = "/home/claude/weather-project/figures"
OUT_DIR = "/home/claude/weather-project/outputs"

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date", "last_updated"])

    # ---------------- Method 1: Per-location Z-score anomalies ----------------
    def zscore_flag(g, col, thresh=3.0):
        z = (g[col] - g[col].mean()) / g[col].std(ddof=0)
        return z.abs() > thresh

    df["temp_anomaly_zscore"] = df.groupby("location_name", group_keys=False)\
        .apply(lambda g: zscore_flag(g, "temperature_celsius"))
    n_z_anomalies = df["temp_anomaly_zscore"].sum()
    print(f"Z-score anomalies (per-location, |z|>3) in temperature: {n_z_anomalies} "
          f"({n_z_anomalies/len(df)*100:.2f}% of records)")

    # ---------------- Method 2: Isolation Forest (multivariate) ----------------
    features = ["temperature_celsius", "wind_kph", "pressure_mb", "precip_mm",
                "humidity", "cloud", "visibility_km", "uv_index",
                "air_quality_PM2.5", "air_quality_PM10"]
    X = df[features].fillna(df[features].median())
    X_scaled = StandardScaler().fit_transform(X)

    iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=42, n_jobs=-1)
    df["anomaly_iforest"] = iso.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    df["anomaly_score"] = iso.decision_function(X_scaled)  # lower = more anomalous

    n_iforest = (df["anomaly_iforest"] == -1).sum()
    print(f"Isolation Forest anomalies (multivariate, contamination=2%): {n_iforest} "
          f"({n_iforest/len(df)*100:.2f}% of records)")

    # Cross-tab: do the two methods agree?
    agree = ((df["temp_anomaly_zscore"]) & (df["anomaly_iforest"] == -1)).sum()
    print(f"Records flagged by BOTH methods: {agree}")

    # ---------------- Visualization ----------------
    daily = df.groupby("date").agg(
        temp=("temperature_celsius", "mean"),
        n_anomalies=("anomaly_iforest", lambda x: (x == -1).sum())
    ).reset_index()

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(daily["date"], daily["temp"], color="#333", lw=1)
    anomaly_days = df[df["anomaly_iforest"] == -1].groupby("date")["temperature_celsius"].mean().reset_index()
    axes[0].scatter(anomaly_days["date"], anomaly_days["temperature_celsius"], color="red", s=12, zorder=5,
                     label="Anomalous readings (avg temp on days with anomalies)")
    axes[0].set_title("Global Avg Temperature with Isolation Forest Anomalies Highlighted", fontsize=13, weight="bold")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend()

    axes[1].bar(daily["date"], daily["n_anomalies"], color="#d1495b", width=1.0)
    axes[1].set_title("Number of Anomalous Records per Day (Isolation Forest)", fontsize=13, weight="bold")
    axes[1].set_ylabel("Count"); axes[1].set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/11_anomaly_detection.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("Saved 11_anomaly_detection.png")

    # Top anomalous records by score (most extreme)
    top_anomalies = df.sort_values("anomaly_score").head(20)[
        ["country", "location_name", "date"] + features + ["anomaly_score"]
    ]
    top_anomalies.to_csv(f"{OUT_DIR}/top_20_anomalies.csv", index=False)
    print("Saved top_20_anomalies.csv")

    # Feature-level box plot of anomalies vs normal
    plt.figure(figsize=(12, 6))
    melt_cols = ["temperature_celsius", "wind_kph", "precip_mm", "humidity", "air_quality_PM2.5"]
    plot_df = df[melt_cols + ["anomaly_iforest"]].copy()
    plot_df["status"] = plot_df["anomaly_iforest"].map({1: "Normal", -1: "Anomaly"})
    plot_df_melt = plot_df.melt(id_vars="status", value_vars=melt_cols, var_name="feature", value_name="value")
    g = sns.catplot(data=plot_df_melt, x="status", y="value", col="feature", kind="box",
                     col_wrap=5, sharey=False, height=3.2, palette=["#2e86ab", "#d1495b"])
    g.savefig(f"{FIG_DIR}/12_anomaly_feature_comparison.png", dpi=140, bbox_inches="tight")
    print("Saved 12_anomaly_feature_comparison.png")

    # Save the anomaly-labeled dataset for downstream use
    df.to_csv("/home/claude/weather-project/data/weather_with_anomalies.csv", index=False)
    print("Saved weather_with_anomalies.csv")

    summary = {
        "total_records": len(df),
        "zscore_anomalies": int(n_z_anomalies),
        "iforest_anomalies": int(n_iforest),
        "agreement_both_methods": int(agree),
    }
    pd.Series(summary).to_csv(f"{OUT_DIR}/anomaly_summary.csv")
    print("\nSummary:", summary)

if __name__ == "__main__":
    main()
