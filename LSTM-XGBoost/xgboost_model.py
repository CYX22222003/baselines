import xgboost as xgb
import multiprocessing
import torch
from torch.utils.data import DataLoader
from lstm_model import LstmModel, model_path, scaler_path
import joblib
import os
from sklearn.model_selection import train_test_split
from data_loader import load_raw_data, build_lstm_input_set, LSTMInferenceDataset, load_stable_data
from sklearn.preprocessing import MinMaxScaler
import numpy as np

class XGBoostModel:
    def __init__(self):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.xgb_path = os.path.join(BASE_DIR, "xgb_model.json")
        
        # Load LSTM encoder
        self.encoder = LstmModel()
        self.encoder.load_state_dict(torch.load(model_path))
        self.encoder.eval()
        
        # feature scaler
        self.scaler: MinMaxScaler = joblib.load(scaler_path)
        
        # Transform target
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler_path = os.path.join(BASE_DIR, "target_minmax_scaler.pkl")
        
        self.model = xgb.XGBRegressor(
            n_estimators=80,          
            learning_rate=0.1,           
            max_depth=3,                
            subsample=0.9,
            colsample_bytree=0.8,
            reg_alpha=1,
            reg_lambda=2,                
            gamma=1,                  
            tree_method="hist",
            n_jobs=multiprocessing.cpu_count() // 2,
            early_stopping_rounds=20,
            eval_metric="rmse",
            objective="reg:squarederror",
            verbosity=1,
            random_state=42
        )
        
        
        print(self.encoder.eval())
        print(self.scaler)
        
    def fit_target_minmax(self, y_train):
        y_train_2d = y_train.reshape(-1, 1)
        y_train_scaled = self.target_scaler.fit_transform(y_train_2d).flatten()
        joblib.dump(self.target_scaler, self.target_scaler_path)
        print(f"Target MinMaxScaler saved to {self.target_scaler_path}")
        return y_train_scaled
    
    def inverse_transform_y(self, y_pred_scaled):
        y_pred_2d = y_pred_scaled.reshape(-1, 1)
        y_pred_original = self.target_scaler.inverse_transform(y_pred_2d).flatten()
        return y_pred_original
    
    def transform_target(self, y):
        y_2d = y.reshape(-1, 1)
        y_scaled = self.target_scaler.transform(y_2d).flatten()
        return y_scaled
    
    def transform(self, data, batch_size=512, fit_scaler=False):
        num_samples, n_steps, n_features = data.shape
        data_flat = data.reshape(-1, n_features)
        # feature transformation
        data_scaled_flat = self.scaler.transform(data_flat)
        data_scaled = torch.tensor(data_scaled_flat.reshape(num_samples, n_steps, n_features), dtype=torch.float32)
        
        # LSTM encode
        encoded_list = []
        loader = DataLoader(LSTMInferenceDataset(data_scaled), batch_size=batch_size)
        with torch.no_grad():
            for batch_x in loader:
                z = self.encoder(batch_x)
                encoded_list.append(z)
        X_encoded = torch.cat(encoded_list, dim=0).numpy()
        
        return X_encoded
    
    def train(self, X_train, y_train_scaled, X_val, y_val_scaled, tosave=False):
        print("\n" + "="*60)
        print("Start training XGBoost...")
        print("="*60)
        
        # Feature encoding
        X_train_encoded = self.transform(X_train, fit_scaler=True)
        X_val_encoded = self.transform(X_val, fit_scaler=False)
        
        # Modle training
        self.model.fit(
            X_train_encoded, y_train_scaled,
            eval_set=[(X_train_encoded, y_train_scaled), (X_val_encoded, y_val_scaled)],
            verbose=50  
        )
        
        # Predict
        y_train_pred_scaled = self.model.predict(X_train_encoded)
        y_val_pred_scaled = self.model.predict(X_val_encoded)
        
        # Inverse transform
        y_train_pred = self.inverse_transform_y(y_train_pred_scaled)
        y_val_pred = self.inverse_transform_y(y_val_pred_scaled)
        
        y_train_original = self.inverse_transform_y(y_train_scaled)
        y_val_original = self.inverse_transform_y(y_val_scaled)
        
        # Calculate performance metrics
        train_mse = np.mean((y_train_original - y_train_pred)**2)
        train_rmse = np.sqrt(train_mse)
        train_mape = np.mean(np.abs((y_train_original - y_train_pred) / (y_train_original + 1e-8))) * 100
        
        val_mse = np.mean((y_val_original - y_val_pred)**2)
        val_rmse = np.sqrt(val_mse)
        val_mape = np.mean(np.abs((y_val_original - y_val_pred) / (y_val_original + 1e-8))) * 100
        
        # Print results
        print("\n" + "="*60)
        print(f"Train MSE: {train_mse:.4f}")
        print(f"Train RMSE: {train_rmse:.4f}")
        print(f"Train MAPE: {train_mape:.2f}%")
        print(f"\nVal MSE: {val_mse:.4f}")
        print(f"Val RMSE: {val_rmse:.4f}")
        print(f"Val MAPE: {val_mape:.2f}%")
        print("="*60)
        
        if tosave:
            self.model.save_model(self.xgb_path)
            print("XGBoost model saved successfully")
        
        return train_rmse, val_rmse, train_mape, val_mape
    
    def predict_test(self, X_test, y_test_original):
        X_test_encoded = self.transform(X_test, fit_scaler=False)
        y_test_pred_scaled = self.model.predict(X_test_encoded)
        y_test_pred = self.inverse_transform_y(y_test_pred_scaled)
        
        test_mse = np.mean((y_test_original - y_test_pred)**2)
        test_rmse = np.sqrt(test_mse)
        test_mape = np.mean(np.abs((y_test_original - y_test_pred) / (y_test_original + 1e-8))) * 100
        y_min, y_max = np.min(y_test_original), np.max(y_test_original)
        minmax_rmse = test_rmse / (y_max - y_min + 1e-8)
        
        print("\n" + "="*60)
        print(f"Test MSE: {test_mse:.4f}")
        print(f"Test RMSE: {test_rmse:.4f}")
        print(f"Test MAPE: {test_mape:.2f}%")
        print(f"MinMax RMSE: {minmax_rmse:.6f}")
        print("="*60)
        
        return y_test_pred, test_rmse, test_mse, test_mape, minmax_rmse
        
    def save_model(self):
        self.model.save_model(self.xgb_path)

if __name__ == "__main__":
    # Load data
    print("Load data...")
    data = load_stable_data()
    X, y = build_lstm_input_set(data)
    
    # 2. Data split
    print("Split data...")
    print("Split time-window samples (random split, shuffle=True)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        train_size=0.7, 
        shuffle=True,
        random_state=42,
        stratify=None
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, 
        train_size=0.5,
        shuffle=True,
        random_state=42
    )

    # 3. Model init
    print("Init model...")
    model = XGBoostModel()
    
    # 4. Target transformation
    print("Transform target...")
    y_train_log = model.fit_target_minmax(y_train)
    y_val_log = model.transform_target(y_val) 
    
    # 5. Training
    train_rmse, val_rmse, train_mape, val_mape = model.train(
        X_train, y_train_log, X_val, y_val_log, tosave=True
    )
    
    # 6. Evaluation
    print("\nEvaluation...")
    y_test_pred, test_rmse, test_mse, test_mape, test_minmax_rmse = model.predict_test(X_test, y_test)