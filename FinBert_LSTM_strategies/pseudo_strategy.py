import numpy as np
import pandas as pd
import keras
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error


"""
Simulates the process of loading the model and run prediction on the features provided on original data
"""

data = pd.read_csv("./stock_price.csv")

print(data.head())

# Feature engineering
scaler = MinMaxScaler()
data["close"] = scaler.fit_transform(data["Close"].values.reshape(-1, 1))

features = []
for i in range(0, 10):
    feature = f"%-close_seq_{i}"
    data[feature] = data["close"].shift(i)
    features.append(feature)

data.dropna(inplace=True)

X_sample = data[features].values
print(X_sample[:3])

# Load model
for i in range(3):
    model = keras.models.load_model(f"./models/lstm_model_{i}.keras")
    predictions = model.predict(X_sample)
    data[f"predicted_{i}"] = scaler.inverse_transform(
        predictions.reshape(-1, 1)
    ).reshape(-1, 1)

## Sketch the diagram
import matplotlib.pyplot as plt

## Plot actual vs predicted
colors = ["red", "blue", "green"]
plt.figure(figsize=(14, 6))
plt.plot(data["Close"].values, label="Actual Close", color="blue")
for i in range(3):
    plt.plot(
        data[f"predicted_{i}"].values,
        label=f"Predicted Close {i} : {np.sqrt(mean_squared_error(data['Close'].values, data[f'predicted_{i}'].values)):.4f}",
        color=colors[i],
        linestyle="--",
    )
plt.title("Stock Price Prediction")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.savefig("experiment_original.png", dpi=300, bbox_inches='tight')
plt.show()
