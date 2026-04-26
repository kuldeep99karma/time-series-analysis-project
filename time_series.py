# ================================
# TIME SERIES ANALYSIS (AAPL STOCK)
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# -------------------------------
# STEP 1: LOAD DATA
# -------------------------------
df = pd.read_csv(r"D:\SoftNexis\Task_3\AAPL.csv", parse_dates=['Date'])

# Set Date as index
df.set_index('Date', inplace=True)

print(df.head())

# -------------------------------
# STEP 2: PLOT ORIGINAL DATA
# -------------------------------
plt.figure(figsize=(10,5))
plt.plot(df['Close'])
plt.title("Apple Stock Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.show()

# -------------------------------
# STEP 3: DECOMPOSITION
# -------------------------------
decomposition = seasonal_decompose(df['Close'], model='multiplicative', period=30)

fig = decomposition.plot()
fig.set_size_inches(12,8)
plt.show()

# -------------------------------
# STEP 4: MOVING AVERAGES
# -------------------------------
df['MA_30'] = df['Close'].rolling(window=30).mean()
df['MA_90'] = df['Close'].rolling(window=90).mean()

plt.figure(figsize=(12,6))
plt.plot(df['Close'], label='Actual')
plt.plot(df['MA_30'], label='30-Day MA', linestyle='--')
plt.plot(df['MA_90'], label='90-Day MA', color='red')
plt.legend()
plt.title("Moving Averages")
plt.show()

# -------------------------------
# STEP 5: TRAIN TEST SPLIT
# -------------------------------
train = df.iloc[:-30]
test = df.iloc[-30:]

# -------------------------------
# STEP 6: ARIMA MODEL
# -------------------------------
model = ARIMA(train['Close'], order=(2,1,1))
result = model.fit()

# Forecast
forecast = result.forecast(steps=30)

# -------------------------------
# STEP 7: EVALUATION
# -------------------------------
rmse = np.sqrt(mean_squared_error(test['Close'], forecast))
print(f"\nRMSE: {rmse:.2f}")

# -------------------------------
# STEP 8: PLOT FORECAST
# -------------------------------
plt.figure(figsize=(12,6))

plt.plot(train.index, train['Close'], label='Train')
plt.plot(test.index, test['Close'], label='Actual')
plt.plot(test.index, forecast, label='Forecast', linestyle='--')

plt.legend()
plt.title("Stock Price Forecast")
plt.show()

print("\n✅ Time Series Analysis Completed!")