# Predictive Mutual Fund Performance Model  
*(Python, scikit-learn, XGBoost, yFinance, Matplotlib)*

##  Overview
This project implements an **end-to-end machine learning pipeline** to analyze historical ETF and mutual fund data.  
The goal is to classify funds into **risk categories (Low, Medium, High)**, predict short-term performance, and evaluate strategies against the **S&P 500 benchmark**.

##  Features
-  **Data Collection:** Market data fetched from Yahoo Finance (e.g., SPY, QQQ, VOO, IWM).  
-  **Feature Engineering:** Daily returns, volatility measures, and moving averages.  
-  **Machine Learning Models:** Logistic Regression, Random Forest, and XGBoost for classification.  
-  **Backtesting:** Compared ML-driven strategy vs. S&P 500 (Buy & Hold).  
-  **Visualization:** Matplotlib plots for portfolio risk trends and cumulative returns.  

##  Tech Stack
- **Python 3.9+**  
- **Libraries:** scikit-learn, XGBoost, yFinance, Pandas, NumPy, Matplotlib  

##  How It Works
1. Download historical ETF/mutual fund data using `yfinance`.  
2. Engineer features such as daily returns, moving averages, and volatility.  
3. Label funds into **Low/Medium/High risk categories** based on volatility.  
4. Train ML models and evaluate accuracy.  
5. Backtest a strategy that invests only when funds are predicted as “Low Risk”.  
6. Compare strategy performance against the **S&P 500 benchmark**.  

##  Results
- ML models classified risk categories with higher accuracy than baseline trend models.  
- Backtesting demonstrated **superior cumulative returns** compared to the S&P 500 during certain periods.  
- Visualizations clearly highlighted performance differences and risk dynamics.  

