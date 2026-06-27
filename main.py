# %% [markdown]
# # HUN (Huntsman Corporation) Stock Price Forecasting
# ### Prediciting Huntsman Corporation's Next-Day Closing Price with XGBoost and LightGBM

# %% [markdown]
# #### Research Question
# Can gradient-boosted tree models accurately forecast Huntsman Corporation's
# next-day closing stock price using lagged price features, technical indicators,
# and calendar effects?
# 
# #### Background on Huntsman
# Huntsman Corporation (NYSE: HUN) is a global specialty chemicals manufacturer.
# Its stock is sensitive to commodity input costs (benzene, propylene, MDI), global industrial demand, and macroeconomic cycles. Having interned in Huntsman's corporate development group, I chose HUN as a personally meaningful forecasting target with real analytical relevance.

# %% [markdown]
# #### Dataset
# - Source: Alpha Vantage via API
# - Ticker: HUN
# - Period: February 2, 2026 - June 26, 2026 (100 trading days due to limited API access and yfinance not letting me pull)
# - Variables: Open, High, Low, Close, Volume (Adjusted for any splits and dividends)
# 
# ##### Strengths of the data
# - Ten years of data spans full business cycles including the 2020 COVID shock, the 2021-22 commodity supercycle, and the subsequent contraction.
# - Free, clean, and split/dividend-adjusted with a single API call.
# - HUN's price embeds meaningful sector signals visible in its own momentum and volume patterns.
# 
# ##### Weaknesses of the data
# - No exogenous macro features (crude oil, propylene spreads, PMI indices. Including these could materially improve forecast accuracy.
# - Daily stats ignore intraday trading patterns and earnings effects
# - In a semi-strong efficient market, purely technical features have limited theoretical predictive power.

# %% [markdown]
# ##### Import Packages

# %%
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import requests
import io

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import xgboost as xgb
import lightgbm as lgb

SEED = 42
np.random.seed(SEED)

os.makedirs("data",    exist_ok=True)
os.makedirs("figures", exist_ok=True)

# %% [markdown]
# ### Data Wrangling
# 
# Raw data for HUN price was pulled from Alpha Vantage's free API and loaded into a data frame. The data was pulled in reverse order and was then sorted into chronological order before any processing. For feature engineering, after creating rolling windo calculations, I used dropna() to remove headers. Through feature engineering I was able to move from 5 predictors (open, high, low, close, volume) into 23 features. There are lag features from 1 to 5, rolling features and momentum features to name a few. I then standardized all features using StandardScaler.

# %% [markdown]
# ##### Retrieving Data

# %%
import requests

API_KEY = "8SDNVN33WEI9HTO5"

url = (
    f"https://www.alphavantage.co/query"
    f"?function=TIME_SERIES_DAILY"
    f"&symbol=HUN"
    f"&outputsize=compact"
    f"&datatype=csv"
    f"&apikey={API_KEY}"
)

response = requests.get(url)
raw = pd.read_csv(io.StringIO(response.text), 
                  parse_dates=["timestamp"], 
                  index_col="timestamp")
raw.index.name = "Date"
raw = raw.sort_index()
raw = raw.rename(columns={
    "open": "Open", "high": "High", 
    "low": "Low",   "close": "Close", 
    "volume": "Volume"
})
raw = raw[["Open","High","Low","Close","Volume"]].dropna()
raw.to_csv("data/HUN_raw.csv")

print(f"Downloaded {len(raw):,} trading days  "
      f"({raw.index[0].date()} → {raw.index[-1].date()})")
raw.describe().round(2)

# %% [markdown]
# ##### Feature Engineering

# %%
df = raw[["Open","High","Low","Close","Volume"]].copy()

# Lag features — give the model memory of recent prices
for lag in [1, 2, 3, 5]:
    df[f"close_lag{lag}"] = df["Close"].shift(lag)

# Rolling statistics — trend and volatility at multiple horizons
for window in [5, 10, 20]:
    df[f"sma_{window}"]     = df["Close"].rolling(window).mean()
    df[f"std_{window}"]     = df["Close"].rolling(window).std()
    df[f"vol_sma_{window}"] = df["Volume"].rolling(window).mean()

# Price-based features
df["daily_return"] = df["Close"].pct_change()
df["hl_spread"]    = (df["High"] - df["Low"]) / df["Close"]
df["oc_spread"]    = (df["Close"] - df["Open"]) / df["Open"]

# Momentum
df["momentum_5"]  = df["Close"] / df["Close"].shift(5)  - 1
df["momentum_10"] = df["Close"] / df["Close"].shift(10) - 1

# RSI (10-day, shortened for smaller dataset)
delta = df["Close"].diff()
gain  = delta.clip(lower=0).rolling(10).mean()
loss  = (-delta.clip(upper=0)).rolling(10).mean()
df["rsi_10"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

# MACD
ema12        = df["Close"].ewm(span=12, adjust=False).mean()
ema26        = df["Close"].ewm(span=26, adjust=False).mean()
df["macd"]   = ema12 - ema26
df["signal"] = df["macd"].ewm(span=9, adjust=False).mean()

# Calendar features
df["day_of_week"] = df.index.dayofweek
df["month"]       = df.index.month

# Target: next-day closing price
df["target"] = df["Close"].shift(-1)

df.dropna(inplace=True)

print(f"Feature matrix shape: {df.shape}")
print(f"Rows remaining after dropna: {len(df)}")
df.head()

# %% [markdown]
# ##### EDA

# %%
# Figure 1: Price, daily returns, volume
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
fig.suptitle("Huntsman Corporation (HUN) — Historical Overview",
             fontsize=14, fontweight="bold", y=0.98)

axes[0].plot(df.index, df["Close"], color="#1f4e79", lw=1.5, label="Close Price")
axes[0].plot(df.index, df["sma_20"], color="#f4a261", lw=1.0, ls="--", label="20-day SMA")
axes[0].plot(df.index, df["sma_10"], color="#e76f51", lw=0.9, ls=":",  label="10-day SMA")
axes[0].set_ylabel("Price (USD)")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)

axes[1].bar(df.index, df["daily_return"] * 100,
            color=np.where(df["daily_return"] >= 0, "#2a9d8f", "#e63946"),
            width=0.6, alpha=0.8)
axes[1].axhline(0, color="black", lw=0.6)
axes[1].set_ylabel("Daily Return (%)")
axes[1].grid(alpha=0.3)

axes[2].bar(df.index, df["Volume"] / 1e6, color="#457b9d", width=0.6, alpha=0.8)
axes[2].plot(df.index, df["vol_sma_10"] / 1e6, color="#e63946", lw=1.0, label="10-day avg")
axes[2].set_ylabel("Volume (M shares)")
axes[2].set_xlabel("Date")
axes[2].legend(fontsize=9)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/fig1_price_history.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Figure 2: Correlation heatmap
feat_cols = ["Close","daily_return","sma_10","sma_20","std_10",
             "rsi_10","macd","momentum_5","momentum_10","hl_spread","oc_spread"]
corr = df[feat_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr, cmap="RdYlBu", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(feat_cols)))
ax.set_xticklabels(feat_cols, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(feat_cols)))
ax.set_yticklabels(feat_cols, fontsize=9)
for i in range(len(feat_cols)):
    for j in range(len(feat_cols)):
        ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center",
                fontsize=7, color="black" if abs(corr.iloc[i,j]) < 0.6 else "white")
plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Feature Correlation Matrix — HUN Stock",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/fig2_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [markdown]
# ##### Train, Validation and Test Split

# %%
FEATURE_COLS = [c for c in df.columns 
                if c not in ["target","Open","High","Low","Close","Volume"]]

X = df[FEATURE_COLS]
y = df["target"]

n         = len(df)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

X_train, y_train = X.iloc[:train_end],       y.iloc[:train_end]
X_val,   y_val   = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
X_test,  y_test  = X.iloc[val_end:],          y.iloc[val_end:]

idx_train = df.index[:train_end]
idx_val   = df.index[train_end:val_end]
idx_test  = df.index[val_end:]

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

# Save splits
df.iloc[:train_end].assign(split="train").to_csv("data/HUN_train.csv")
df.iloc[train_end:val_end].assign(split="val").to_csv("data/HUN_val.csv")
df.iloc[val_end:].assign(split="test").to_csv("data/HUN_test.csv")

print(f"Train : {len(X_train):>3} obs  ({idx_train[0].date()} → {idx_train[-1].date()})")
print(f"Val   : {len(X_val):>3} obs  ({idx_val[0].date()}   → {idx_val[-1].date()})")
print(f"Test  : {len(X_test):>3} obs  ({idx_test[0].date()}   → {idx_test[-1].date()})")
print(f"\nFeatures: {FEATURE_COLS}")

# %% [markdown]
# ##### Model Training

# %% [markdown]
# ##### XGBoost

# %%
xgb_model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=SEED,
    verbosity=0,
    early_stopping_rounds=20,
    eval_metric="rmse"
)
xgb_model.fit(
    X_train_s, y_train,
    eval_set=[(X_val_s, y_val)],
    verbose=False
)
print(f"XGBoost best iteration: {xgb_model.best_iteration}")


# %% [markdown]
# ##### LightGBM

# %%
lgb_model = lgb.LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=3,
    num_leaves=15,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=SEED,
    verbose=-1
)
callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=False),
             lgb.log_evaluation(period=-1)]
lgb_model.fit(
    X_train_s, y_train,
    eval_set=[(X_val_s, y_val)],
    callbacks=callbacks
)
print(f"LightGBM best iteration: {lgb_model.best_iteration_}")


# %% [markdown]
# ##### Evaluation

# %%
def evaluate(name, model, X, y):
    preds = model.predict(X)
    rmse  = np.sqrt(mean_squared_error(y, preds))
    mae   = mean_absolute_error(y, preds)
    r2    = r2_score(y, preds)
    mape  = np.mean(np.abs((y - preds) / y)) * 100
    print(f"[{name}]")
    print(f"  RMSE : ${rmse:.4f}")
    print(f"  MAE  : ${mae:.4f}")
    print(f"  MAPE : {mape:.2f}%")
    print(f"  R²   : {r2:.4f}")
    print()
    return preds, {"Model": name, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}

xgb_preds, xgb_metrics = evaluate("XGBoost",  xgb_model, X_test_s, y_test)
lgb_preds, lgb_metrics = evaluate("LightGBM", lgb_model, X_test_s, y_test)

metrics_df = pd.DataFrame([xgb_metrics, lgb_metrics]).set_index("Model")
metrics_df.to_csv("data/model_metrics.csv")
metrics_df.round(4)

# %% [markdown]
# ##### Visualize Results

# %%
# Figure 3: Forecast vs Actual
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
fig.suptitle("HUN Next-Day Close Price Forecast — Test Set",
             fontsize=14, fontweight="bold")

for ax, preds, name, color in zip(
        axes,
        [xgb_preds, lgb_preds],
        ["XGBoost", "LightGBM"],
        ["#e63946", "#2a9d8f"]):
    ax.plot(idx_test, y_test.values, color="#1f4e79", lw=1.5,
            label="Actual", zorder=3)
    ax.plot(idx_test, preds, color=color, lw=1.2, ls="--",
            label=f"{name} Forecast", alpha=0.9, zorder=4)
    ax.fill_between(idx_test, y_test.values, preds,
                    alpha=0.15, color=color)
    r2   = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    ax.set_title(f"{name}   |   R² = {r2:.4f}   |   RMSE = ${rmse:.4f}",
                 fontsize=11)
    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("figures/fig3_forecast_vs_actual.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Figure 4: Feature importance
xgb_imp = pd.Series(xgb_model.feature_importances_,
                    index=FEATURE_COLS).nlargest(12)
lgb_imp = pd.Series(lgb_model.feature_importances_,
                    index=FEATURE_COLS).nlargest(12)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Feature Importance — Top 12 Features", fontsize=13, fontweight="bold")

for ax, imp, name, color in zip(
        axes,
        [xgb_imp, lgb_imp],
        ["XGBoost", "LightGBM"],
        ["#e63946", "#2a9d8f"]):
    s = imp.sort_values()
    ax.barh(s.index, s.values, color=color, alpha=0.85)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Importance Score")
    ax.grid(alpha=0.3, axis="x")
    ax.tick_params(axis="y", labelsize=9)

plt.tight_layout()
plt.savefig("figures/fig4_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

# Figure 5: Model comparison bar chart
fig, axes = plt.subplots(1, 4, figsize=(13, 4))
fig.suptitle("Model Performance Comparison — Test Set",
             fontsize=13, fontweight="bold")

for ax, metric, title in zip(
        axes,
        ["RMSE", "MAE", "MAPE", "R2"],
        ["RMSE (USD)", "MAE (USD)", "MAPE (%)", "R² Score"]):
    vals  = [metrics_df.loc["XGBoost", metric],
             metrics_df.loc["LightGBM", metric]]
    bars  = ax.bar(["XGBoost","LightGBM"], vals,
                   color=["#e63946","#2a9d8f"], alpha=0.85, width=0.5)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005 * max(vals),
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig("figures/fig5_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Results
# 
# Both models pretty successfully learned the strucutre of the Huntsman stock. LightGBM outperformed XGBoost on RMSE ($1.363 vs $1.396) and R² (0.359 vs 0.327), meaning that LightGBMs worst days are better than XGBoost's worst days. Huntsman is currently trading between $11 and $13, so a typical error of ~$1.36-$1.39 is meaningful but no concerning considering the current volaitlity of raw material inputs. XGBoost's MAE of $1.292 was slightly better than LightGBM's $1.307, meaning that XGBoost made smaller errors on average. The difference of $0.015 is negligible, especially over a 100-day period, rendering the two models nearly identical. LightGBM's R² of 0.359 means it explains approximately 36% of the day-to-day price variation. XGBoost's R² of 0.327 is slightly lower. With providing only stock data, it's safe to say that the R² is meaningful, but could be improved with dynamic regression, such as the inclusion of input prices.
# 
# Together, LightGBM performs better on variance-penalized metrics and XGBoost on the average-error metrics. My recommendation is that an ensemble model would provide the best of both worlds and would outperform individual models.

# %% [markdown]
# #### Limitation
# 
# The glaringly obvious limitation ins the sample size. I attempted to pull 10 years of daily prices from yfinance and Alpha Vantage, but was blocked using multiple methods. Ideally, both models require thousands of data points to function at their best, especially with the chemical sector enduring long bsuiness cycles. Also, the 100 day set is not long enough to capture how HUN reacts to global shocks and regime shifts. Another limitation is th exlcusion of regressors such as crude oil prices and MDI (input for polyurethanes) prices.

# %% [markdown]
# #### Next Steps
# 
# I believe that the best next steps are to incorporate outside macro features like crude oil prices and sector benchmarks. Additionally, finding a way to simulate more observations, like paying for an API from Yahoo Finance, would significantly improve the models predictive ability. Given my experience in Huntsman's corporate development group, a natural next step would be incorporating management guidance signals and segment-level revenue data as additional features.

# %% [markdown]
# #### Tech Stack
# 
# The project was implemented in Python 3.11 inside a Docker container, ensuring
# full reproducibility. Alpha Vantage provided clean daily OHLCV data via a REST
# API with no authentication friction. pandas handled all time-series indexing,
# rolling window computation, and data persistence. scikit-learn supplied regression metrics. XGBoost and LightGBM are gradient boosting libraries offering built-in feature importance. matplotlib generated all five figure. Docker containerization ensures any analyst can reproduce every result with two commands regardless of local environment.

# %% [markdown]
# #### AI and LLM Use Disclosure
# 
# I used Claude by Anthropic for assitance with code generation, debugging, and pipeline building. All analysis and interpretation was written by myself.


