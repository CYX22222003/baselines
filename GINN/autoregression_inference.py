import numpy as np
import torch
from autoregression  import load_ar_model, build_train

AR_MODEL_PATH = "./ar_model.pth"

ar_model = load_ar_model(model_path=AR_MODEL_PATH, lag=90)