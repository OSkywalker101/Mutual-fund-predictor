# Mutual Fund / ETF Predictive Modeling Project
# Covers: Data collection, feature engineering, ML classification, backtesting

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

# -------------------------------
# 1. Fetch Historical Data
# -------------------------------
# Example ETFs: SPY (S&P500), VOO (S&P500), QQQ (Nasdaq), IWM (Russell 2000), EFA (Intl Stocks)
tickers = ["SPY", "VOO", "QQQ", "IWM", "EFA"]

data = {}
for t in tickers:
    df = yf.download(t, start="2018-01-01", end="2024-12-31")
    df["Ticker"] = t
    data[t] = df

df_all = pd.concat(data.values())
df_all.reset_index(inplace=True)

# -------------------------------
# 2. Feature Engineering
# -------------------------------
def add_features(df):
    df["Daily_Return"] = df["Adj Close"].pct_change()
    df["Volatility_20d"] = df["Daily_Return"].rolling(20).std()
    df["MA_20"] = df["Adj Close"].rolling(20).mean()
    df["MA_50"] = df["Adj Close"].rolling(50).mean()
    df["Return_20d"] = df["Adj Close"].pct_change(20)
    df.dropna(inplace=True)
    return df

df_all = df_all.groupby("Ticker").apply(add_features).reset_index(drop=True)

# -------------------------------
# 3. Define Risk Categories (Labels)
# -------------------------------
# High risk = top 33% volatility, Low risk = bottom 33%, Medium = rest
volatility_thresholds = df_all["Volatility_20d"].quantile([0.33, 0.66])
low_th, high_th = volatility_thresholds[0.33], volatility_thresholds[0.66]

def risk_category(v):
    if v <= low_th:
        return 0   # Low Risk
    elif v <= high_th:
        return 1   # Medium Risk
    else:
        return 2   # High Risk

df_all["Risk_Label"] = df_all["Volatility_20d"].apply(risk_category)

# -------------------------------
# 4. Prepare Data for ML
# -------------------------------
features = ["Daily_Return", "Volatility_20d", "MA_20", "MA_50", "Return_20d"]
X = df_all[features]
y = df_all["Risk_Label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

# -------------------------------
# 5. Train Models
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print(f"\n{name} Results:")
    print(classification_report(y_test, preds))
    print("Accuracy:", accuracy_score(y_test, preds))

# -------------------------------
# 6. Backtest Against S&P 500
# -------------------------------
# Strategy: If predicted risk is LOW, "invest", else hold cash
spy = data["SPY"].copy()
spy["Daily_Return"] = spy["Adj Close"].pct_change()
spy = add_features(spy)

spy["Predicted_Risk"] = models["Random Forest"].predict(spy[features].fillna(0))
spy["Strategy_Return"] = np.where(spy["Predicted_Risk"] == 0, spy["Daily_Return"], 0)

# Cumulative Returns
spy["Cumulative_SPY"] = (1 + spy["Daily_Return"]).cumprod()
spy["Cumulative_Strategy"] = (1 + spy["Strategy_Return"]).cumprod()

# Plot
plt.figure(figsize=(10,5))
plt.plot(spy.index, spy["Cumulative_SPY"], label="SPY (Buy & Hold)")
plt.plot(spy.index, spy["Cumulative_Strategy"], label="ML Strategy")
plt.legend()
plt.title("Backtest: ML Risk Prediction vs S&P 500")
plt.show()
