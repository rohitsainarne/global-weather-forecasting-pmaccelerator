"""
04_forecasting.py
Time-series forecasting of GLOBAL DAILY AVERAGE TEMPERATURE using `last_updated`/date.

Models built & compared:
  1. Naive persistence (baseline)
  2. Moving Average (7-day)
  3. Holt-Winters Exponential Smoothing (statsmodels)
  4. SARIMA (statsmodels)
  5. Linear Regression on lag/rolling features
  6. Random Forest Regressor on lag/rolling features
  7. XGBoost Regressor on lag/rolling features
  8. LightGBM Regressor on lag/rolling features
  9. Ensemble (weighted average of top ML models)

Evaluation: MAE, RMSE, MAPE, R2 on a held-out final 60-day test window.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")
DATA_PATH = "/home/claude/weather-project/data/weather_cleaned.csv"
FIG_DIR = "/home/claude/weather-project/figures"
OUT_DIR = "/home/claude/weather-project/outputs"
TEST_DAYS = 60

def make_lag_features(series_df, lags=(1, 2, 3, 7, 14), roll_windows=(3, 7, 14)):
    df = series_df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df["temp"].shift(lag)
    for w in roll_windows:
        df[f"roll_mean_{w}"] = df["temp"].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df["temp"].shift(1).rolling(w).std()
    df["day_of_year"] = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month
    df["sin_doy"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["cos_doy"] = np.cos(2 * np.pi * df["day_of_year"] / 365)
    return df

def metrics(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return {"model": name, "MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "MAPE_%": round(mape, 3), "R2": round(r2, 4)}

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    daily = df.groupby("date")["temperature_celsius"].mean().reset_index()
    daily.columns = ["date", "temp"]
    daily = daily.set_index("date").asfreq("D").interpolate().reset_index()  # fill the 1 gap day

    n = len(daily)
    train, test = daily.iloc[:n - TEST_DAYS], daily.iloc[n - TEST_DAYS:]
    print(f"Total days: {n} | Train: {len(train)} | Test: {len(test)}")

    results = []
    preds = {}

    # ---------------- 1. Naive persistence ----------------
    naive_pred = np.full(len(test), train["temp"].iloc[-1])
    results.append(metrics(test["temp"].values, naive_pred, "Naive Persistence"))
    preds["Naive"] = naive_pred

    # ---------------- 2. Moving Average (7-day) ----------------
    history = list(train["temp"].values)
    ma_preds = []
    for actual in test["temp"].values:
        ma_preds.append(np.mean(history[-7:]))
        history.append(actual)  # walk-forward using true values (standard MA baseline)
    results.append(metrics(test["temp"].values, ma_preds, "Moving Average (7d)"))
    preds["MovingAvg7"] = ma_preds

    # ---------------- 3. Holt-Winters Exponential Smoothing ----------------
    hw_model = ExponentialSmoothing(train["temp"], trend="add", seasonal="add", seasonal_periods=7).fit()
    hw_pred = hw_model.forecast(len(test))
    results.append(metrics(test["temp"].values, hw_pred.values, "Holt-Winters ExpSmoothing"))
    preds["HoltWinters"] = hw_pred.values

    # ---------------- 4. SARIMA ----------------
    sarima_model = SARIMAX(train["temp"], order=(2, 1, 2), seasonal_order=(1, 1, 1, 7),
                            enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    sarima_pred = sarima_model.forecast(len(test))
    results.append(metrics(test["temp"].values, sarima_pred.values, "SARIMA(2,1,2)(1,1,1,7)"))
    preds["SARIMA"] = sarima_pred.values

    # ---------------- ML models with lag features (walk-forward) ----------------
    full_feat = make_lag_features(daily)
    feature_cols = [c for c in full_feat.columns if c not in ["date", "temp"]]
    full_feat_clean = full_feat.dropna().reset_index(drop=True)

    train_feat = full_feat_clean[full_feat_clean["date"] <= train["date"].iloc[-1]]
    test_feat = full_feat_clean[full_feat_clean["date"] > train["date"].iloc[-1]]

    X_train, y_train = train_feat[feature_cols], train_feat["temp"]
    X_test, y_test = test_feat[feature_cols], test_feat["temp"]

    # 5. Linear Regression
    lr = LinearRegression().fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    results.append(metrics(y_test.values, lr_pred, "Linear Regression (lag feats)"))
    preds["LinearRegression"] = lr_pred

    # 6. Random Forest
    rf = RandomForestRegressor(n_estimators=400, max_depth=8, random_state=42, n_jobs=-1).fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results.append(metrics(y_test.values, rf_pred, "Random Forest (lag feats)"))
    preds["RandomForest"] = rf_pred

    # 7. XGBoost
    xgb_model = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8, random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    results.append(metrics(y_test.values, xgb_pred, "XGBoost (lag feats)"))
    preds["XGBoost"] = xgb_pred

    # 8. LightGBM
    lgb_model = lgb.LGBMRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1)
    lgb_model.fit(X_train, y_train)
    lgb_pred = lgb_model.predict(X_test)
    results.append(metrics(y_test.values, lgb_pred, "LightGBM (lag feats)"))
    preds["LightGBM"] = lgb_pred

    # ---------------- 9. Ensemble: average of top 3 ML models by MAE ----------------
    ml_results = pd.DataFrame([r for r in results if r["model"] in
                               ["Linear Regression (lag feats)", "Random Forest (lag feats)",
                                "XGBoost (lag feats)", "LightGBM (lag feats)"]])
    top3 = ml_results.sort_values("MAE").head(3)["model"].tolist()
    name_map = {"Linear Regression (lag feats)": "LinearRegression", "Random Forest (lag feats)": "RandomForest",
                "XGBoost (lag feats)": "XGBoost", "LightGBM (lag feats)": "LightGBM"}
    ensemble_pred = np.mean([preds[name_map[m]] for m in top3], axis=0)
    results.append(metrics(y_test.values, ensemble_pred, f"Ensemble (avg of top3: {', '.join(top3)})"))
    preds["Ensemble"] = ensemble_pred

    # ---------------- Results table ----------------
    results_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    print("\n=== Model Comparison (sorted by MAE) ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(f"{OUT_DIR}/forecast_model_comparison.csv", index=False)

    # ---------------- Plot: actual vs top models ----------------
    plt.figure(figsize=(14, 7))
    plt.plot(daily["date"], daily["temp"], color="#999", lw=1, label="Full history")
    plt.plot(test["date"], test["temp"].values, color="black", lw=2, label="Actual (test)")
    plt.plot(test["date"], hw_pred.values, "--", label="Holt-Winters")
    plt.plot(test["date"], sarima_pred.values, "--", label="SARIMA")
    plt.plot(test_feat["date"], xgb_pred, "--", label="XGBoost")
    plt.plot(test_feat["date"], ensemble_pred, "-", lw=2, color="red", label="Ensemble")
    plt.axvline(train["date"].iloc[-1], color="gray", linestyle=":")
    plt.title("Global Avg Temperature Forecast: Model Comparison (Test Period)", fontsize=14, weight="bold")
    plt.xlabel("Date"); plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.xlim(daily["date"].iloc[-120], daily["date"].iloc[-1])
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/13_forecast_comparison.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("Saved 13_forecast_comparison.png")

    # ---------------- Bar chart of model performance ----------------
    plt.figure(figsize=(10, 6))
    sns.barplot(data=results_df, y="model", x="MAE", palette="viridis")
    plt.title("Forecast Model Comparison — MAE (lower is better)", fontsize=13, weight="bold")
    plt.xlabel("Mean Absolute Error (°C)"); plt.ylabel("")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/14_forecast_mae_comparison.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("Saved 14_forecast_mae_comparison.png")

    return results_df

if __name__ == "__main__":
    main()
