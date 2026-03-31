import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensorflow import keras
import numpy as np

device = torch.accelerator.current_accelerator()
print(device)

class SimpleModel:
    def __init__(self, path):
        self.model = keras.models.load_model(path)
        
    def predict(self, data):
       numeric_data = data.select_dtypes(include=[np.number])
       X = StandardScaler().fit_transform(numeric_data.values)
       return np.argmax(self.model.predict(X), axis=1) 

sample_model = SimpleModel("./CryptoTradingModel/models/model_final_5_2.h5")

class EnsembleLearner:
    def __init__(self, model_paths=[
        "./CryptoTradingModel/models/model_final_2_1.h5",
        "./CryptoTradingModel/models/model_final_2_2.h5",
        "./CryptoTradingModel/models/model_final_5_2.h5",
        "./CryptoTradingModel/models/model_final_3_2.h5",
        "./CryptoTradingModel/models/model_final_4_2.h5"
    ]):
        self.models = [SimpleModel(path) for path in model_paths]

    def predict(self, data):
        predictions = np.array([model.predict(data) for model in self.models])
        predictions = predictions.T
        voted_labels = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=1, arr=predictions)
        return voted_labels
    
# ...existing code...

if __name__ == "__main__":
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from ml_model.data_process import DataProcess
    test_data_path = "./ml_model/data/ETH_USDT-4h.feather"

    data_processor = DataProcess(test_data_path)
    test_df = data_processor.df

    ensemble = EnsembleLearner()
    predictions = ensemble.predict(test_df)
    print("Ensemble predictions:", predictions)