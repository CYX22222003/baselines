import pandas as pd
import numpy as np
import os

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import talib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "binance", "BTC_USDT-5m.feather")

# Add technical indicators
def add_technical_indicators_with_talib(df):
    df = df.sort_values("date").reset_index(drop=True)
    
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    volume = df["volume"].values.astype(float)
    
    # MA7/MA21
    df["ma7"] = talib.SMA(close, timeperiod=7)
    df["ma21"] = talib.SMA(close, timeperiod=21)
    # MACD
    df["macd"], df["macd_signal"], df["macd_hist"] = talib.MACD(
        close, fastperiod=12, slowperiod=26, signalperiod=9
    )

    # RSI14
    df["rsi"] = talib.RSI(close, timeperiod=14)
    # KDJ
    high_kdj, low_kdj, close_kdj = high, low, close
    df["kdj_k"], df["kdj_d"] = talib.STOCH(
        high_kdj, low_kdj, close_kdj,
        fastk_period=9, slowk_period=3, slowd_period=3
    )

    # BOLL20
    df["boll_upper"], df["boll_mid"], df["boll_lower"] = talib.BBANDS(
        close, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
    )
    # ATR
    df["atr"] = talib.ATR(high, low, close, timeperiod=14)
    
    # OBV
    df["obv"] = talib.OBV(close, volume)
    
    # Preprocessing
    df = df.ffill().bfill()
    feature_cols = [col for col in df.columns if col not in ["date", "open", "high", "low", "close", "volume"]]
    for col in feature_cols:
        Q1 = df[col].quantile(0.01)
        Q3 = df[col].quantile(0.99)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]
    
    return df

# Load data
def load_raw_data():    
    df = pd.read_feather(file_path)
    df = df[df["date"] > "2021-01-01"].dropna()
    df = add_technical_indicators_with_talib(df)
    features = [
        "open", "high", "low", "close", "volume",
        "ma7", "ma21", "macd", "rsi", "kdj_k", "kdj_d", 
        "boll_upper", "boll_mid", "boll_lower", "atr", "obv" 
    ]
    data = df[features].to_numpy()
    return data

def load_stable_data():
    df = pd.read_feather(file_path)
    df = df[(df["date"] > "2021-01-01") & (df["date"] < "2024-12-01")].dropna()
    df = add_technical_indicators_with_talib(df)
    features = [
        "open", "high", "low", "close", "volume",
        "ma7", "ma21", "macd", "rsi", "kdj_k", "kdj_d", 
        "boll_upper", "boll_mid", "boll_lower", "atr", "obv" 
    ]
    data = df[features].to_numpy()
    return data

def load_recent_data():
    df = pd.read_feather(file_path)
    df = df[(df["date"] > "2022-12-01") & (df["date"] < "2023-12-01")].dropna()
    df = add_technical_indicators_with_talib(df)
    features = [
        "open", "high", "low", "close", "volume",
        "ma7", "ma21", "macd", "rsi", "kdj_k", "kdj_d", 
        "boll_upper", "boll_mid", "boll_lower", "atr", "obv" 
    ]
    data = df[features].to_numpy()
    return data

# Transform input
def build_lstm_input_set(data, sequence_length=24):
    X = []
    for i in range(len(data) - sequence_length):
        X.append(data[i: i + sequence_length])
    Y = data[sequence_length:, 3]
    return np.array(X).astype(float), np.array(Y).astype(float)


class LSTMDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        
    def __len__(self):
        assert len(self.X) == len(self.y)
        return len(self.X)
    
    def __getitem__(self, index):
        return self.X[index], self.y[index]

class LSTMInferenceDataset(torch.utils.data.Dataset):
    def __init__(self, X):
        self.X = X
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx]

if __name__ == "__main__":
    data = load_raw_data()
    X, y = build_lstm_input_set(data)
    print(X.shape)
    print(y.shape)
    dataset = LSTMDataset(X, y)
    print(len(dataset))
    print(dataset[0])