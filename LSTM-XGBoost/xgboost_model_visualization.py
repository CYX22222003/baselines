from data_loader import load_recent_data, build_lstm_input_set, LSTMInferenceDataset, load_raw_data
import torch
from torch.utils.data import DataLoader
import joblib
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import os
from lstm_model import LstmModel, model_path, scaler_path

class XGBoostInference:
    def __init__(self):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.xgb_model_path = os.path.join(BASE_DIR, "xgb_model.json")
        self.target_scaler_path = os.path.join(BASE_DIR, "target_minmax_scaler.pkl")
        
        self.encoder = LstmModel()
        self.encoder.load_state_dict(torch.load(model_path))
        self.encoder.eval()
        
        self.x_scaler = joblib.load(scaler_path)
        
        self.xgb_model = xgb.XGBRegressor()
        self.xgb_model.load_model(self.xgb_model_path)
        
        self.target_scaler = joblib.load(self.target_scaler_path)
        
    def transform(self, data, batch_size=512):
        num_samples, n_steps, n_features = data.shape
        data_flat = data.reshape(-1, n_features)

        data_scaled_flat = self.x_scaler.transform(data_flat)
        data_scaled = torch.tensor(data_scaled_flat.reshape(num_samples, n_steps, n_features), dtype=torch.float32)
        
        encoded_list = []
        loader = DataLoader(LSTMInferenceDataset(data_scaled), batch_size=batch_size)
        with torch.no_grad():
            for batch_x in loader:
                z = self.encoder(batch_x)
                encoded_list.append(z)
        X_encoded = torch.cat(encoded_list, dim=0).numpy()
        return X_encoded
    
    def inverse_transform_y(self, y_pred_scaled):
        y_pred_2d = y_pred_scaled.reshape(-1, 1)
        y_pred_original = self.target_scaler.inverse_transform(y_pred_2d).flatten()
        return y_pred_original

def visualize_xgboost_predictions():
    inference = XGBoostInference()
    
    print("Loading recent data...")
    data = load_raw_data()
    X, y_true_original = build_lstm_input_set(data)
    
    print("Encoding features with LSTM...")
    X_encoded = inference.transform(X)

    print("Predicting with XGBoost...")
    y_pred_scaled = inference.xgb_model.predict(X_encoded)

    y_pred = inference.inverse_transform_y(y_pred_scaled)
  
    plt.figure(figsize=(12, 6))
    plt.plot(y_true_original, label="Actual", color="blue", alpha=0.7, linewidth=1.2)
    plt.plot(y_pred, label="XGBoost Predict", color="orange", alpha=0.7, linewidth=1.2)
    
    plt.xlabel("Sample Index", fontsize=12)
    plt.ylabel("Value", fontsize=12)
    plt.title("XGBoost (MinMaxScaler): Actual vs Predicted Values", fontsize=14, pad=15)
    plt.legend(fontsize=11, loc="upper right")
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.show()
    
    test_mse = np.mean((y_true_original - y_pred)**2)
    test_rmse = np.sqrt(test_mse)
    test_mape = np.mean(np.abs((y_true_original - y_pred) / (y_true_original + 1e-8))) * 100
    y_min, y_max = np.min(y_true_original), np.max(y_true_original)
    minmax_rmse = test_rmse / (y_max - y_min + 1e-8)
    
    print("\n==== XGBoost Prediction Metrics (Test Set) ====")
    print(f"Test MSE:     {test_mse:.4f}")
    print(f"Test RMSE:    {test_rmse:.4f}")
    print(f"Test MAPE:    {test_mape:.2f}%")
    print(f"MinMax RMSE:  {minmax_rmse:.6f}")

if __name__ == "__main__":
    visualize_xgboost_predictions()