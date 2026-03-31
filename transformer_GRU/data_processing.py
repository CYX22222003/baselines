import pandas as pd
import numpy as np
import os

import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "binance", "BTC_USDT-5m.feather")
fgi_path = os.path.join(BASE_DIR, "fgi", "google_trends_crypto_2021_2026.csv")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

# Load data
def load_raw_data():    
    df = pd.read_feather(file_path)
    df = df[df["date"] > "2021-01-01"].dropna()
    features = [
        "open", "high", "low", "close", "volume"
    ]

    fgi = pd.read_csv(fgi_path)
    fgi['date'] = pd.to_datetime(fgi['date'], utc=True).astype('datetime64[ns, UTC]')
    fgi['FGI'] = fgi[['Crypto','Cryptocurrency','Bitcoin','Ethereum','BTC','ETH']].mean(axis=1)
    fgi = fgi[['date','FGI']]
    
    df = df.sort_values('date')
    fgi = fgi.sort_values('date')
    
    df = pd.merge_asof(df, fgi[['date','FGI']], on='date', direction='backward')
    
    features.append("FGI")
    data = df[features].to_numpy()
    return data, df

def load_stable_data():
    df = pd.read_feather(file_path)
    df = df[(df["date"] > "2021-01-01") & (df["date"] < "2024-12-01")].dropna()
    features = [
        "open", "high", "low", "close", "volume"
    ]
    features = [
        "open", "high", "low", "close", "volume"
    ]

    fgi = pd.read_csv(fgi_path)
    fgi['date'] = pd.to_datetime(fgi['date'], utc=True).astype('datetime64[ns, UTC]')
    fgi['FGI'] = fgi[['Crypto','Cryptocurrency','Bitcoin','Ethereum','BTC','ETH']].mean(axis=1)
    fgi = fgi[['date','FGI']]
    
    df = df.sort_values('date')
    fgi = fgi.sort_values('date')
    
    df = pd.merge_asof(df, fgi[['date','FGI']], on='date', direction='backward')
    data = df[features].to_numpy()
    return data, df

def scale_data(X):
    scaler = MinMaxScaler(feature_range=(0, 1))
    X = scaler.fit_transform(X)
    joblib.dump(scaler, scaler_path)
    return X

def split_window(X, T=50):
    n = len(X)
    new_X = []
    
    for i in range(n - T):
        temp = []
        for j in range(T):
            temp.append(X[i + j])
        new_X.append(temp)
    
    return np.array(new_X)

if __name__ == "__main__":
    data, df = load_raw_data()
    print(data.shape)
    
    X = scale_data(data)
    # print(X[:20])
    
    X_ = split_window(X)
    print(X_.shape)
    print(X_[:20])