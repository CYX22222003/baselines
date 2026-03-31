from data_loader import load_recent_data, build_lstm_input_set, LSTMDataset
import torch
from torch import nn
from torch.utils.data import DataLoader
import joblib
from lstm_model import LstmModel, LstmPretrained, full_model_path, scaler_path, y_scaler_path, scale_test_data
import numpy as np
import matplotlib.pyplot as plt

def visualize_test_predictions():
    # 1. Load data and scaler
    encoder = LstmModel()
    model = LstmPretrained(encoder)
    model.load_state_dict(torch.load(full_model_path))
    x_scaler = joblib.load(scaler_path)
    y_scaler = joblib.load(y_scaler_path)

    # 2. Load data
    data = load_recent_data()
    X, y = build_lstm_input_set(data)
    # X_train, X_test, y_train, y_test = train_test_split(
    #     X, y, test_size=0.2, random_state=42, shuffle=False
    # )
    # Scale
    X, y = scale_test_data(X, y, x_scaler, y_scaler)
    test_dataset = LSTMDataset(X, y)
    test_loader = DataLoader(test_dataset)

    # 3. Prediction
    model.eval()
    y_pred_scaled = []
    y_true_scaled = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.float()
            pred = model(xb)
            y_pred_scaled.append(pred.item())
            y_true_scaled.append(yb.item())

    # 4. Inverse transformation
    y_pred_scaled = np.array(y_pred_scaled).reshape(-1, 1)
    y_true_scaled = np.array(y_true_scaled).reshape(-1, 1)
    y_pred = y_scaler.inverse_transform(y_pred_scaled).reshape(-1)
    y_true = y_scaler.inverse_transform(y_true_scaled).reshape(-1)

    # 5. Visualzation
    plt.figure(figsize=(12, 6))
     
    plt.plot(y_true, label="Actual", color="blue", alpha=0.7)
    plt.plot(y_pred, label="Predict", color="red", alpha=0.7)
    plt.xlabel("Sample index")
    plt.ylabel("value")
    plt.title("Actual vs predicted")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    visualize_test_predictions()