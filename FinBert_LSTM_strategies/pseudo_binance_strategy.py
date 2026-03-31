import joblib
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error
import keras

"""
Simulates first version of LSTM model predicting 
"""

## Load scaler and verify
scaler: MinMaxScaler = joblib.load("./scaler.save")

## Prepare data
df = pd.read_feather("./binance/BTC_USDT-15m.feather")
df["date"] = pd.to_datetime(df["date"])
data = df[df['date'] >= '2025-01-01']
data["close_scaled"] = scaler.transform(data["close"].values.reshape(-1, 1))

# print(data.head())
# print(data.tail())
sequence_length = 10
features = []
for i in range(0, sequence_length):
    feature = f"%-close_seq_{i}"
    data[feature] = data["close_scaled"].shift(i)
    features.append(feature)

data.dropna(inplace=True)

X_sample = data[features].values.reshape(-1, sequence_length, 1)

# print(X_sample[:3])

model = keras.models.load_model("./models/new_binance_lstm_model_0.keras")
predictions = model.predict(X_sample)
data["predicted"] = scaler.inverse_transform(predictions.reshape(-1, 1)).reshape(-1, 1)

import matplotlib.pyplot as plt

plt.figure(figsize=(14, 6))
plt.plot(data["close"].values, label="Actual Close", color="blue")
plt.plot(
    data["predicted"].values,
    label=f"Predicted Close : {np.sqrt(mean_squared_error(data['close'].values, data['predicted'].values)):.4f}",
    color="red",
    linestyle="-",
)
plt.title("Stock Price Prediction")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.show()