import pandas as pd
from arch import arch_model
import numpy as np
from autoregression import load_ar_model, build_train, infer_mu, AR
from data_processing import get_log_return_series

class GarchModel():
    def __init__(self, lag=90, p=1, q=1):
        self.ar_model: AR = None
        self.fitted_garch = None
        self.lag = lag
        self.p = p
        self.q = q
        self.scale = 1000
        
    def load_ar_model(self, model_path="./ar_model.pth"):
        self.ar_model = load_ar_model(model_path, lag=self.lag)
        print("Finish loading ar models")
        
    def get_residuals(self, log_ret):
        if self.ar_model is None:
            raise ValueError("AR model not loaded")
        X, y = build_train(log_ret, self.lag)
        mu = infer_mu(self.ar_model, X)
        residuals = y - mu
        full_residuals = np.zeros(len(log_ret))
        full_residuals[self.lag:] = residuals
        return full_residuals, mu, y
        
    def train_garch(self, log_ret, is_train=True):
        residuals, _, _ = self.get_residuals(log_ret)
        scaled_residuals = self.scale * residuals
        model = arch_model(
            scaled_residuals, 
            vol='GARCH', 
            p=self.p, 
            q=self.q, 
            dist='Normal',
            mean='Constant'
        )
        self.fitted_garch = model.fit(update_freq=5, disp='off')
        print(self.fitted_garch.summary())
        return self.fitted_garch
    
    def forecast_future(self, log_ret, horizon=1):
        if self.fitted_garch is None:
            raise ValueError("GARCH model is not trained/loaded")
        
        residuals, _, _ = self.get_residuals(log_ret)
        scaled_residuals = residuals * self.scale
        
        temp_am = arch_model(
            scaled_residuals, 
            vol='GARCH', 
            p=self.p, 
            q=self.q, 
            dist='Normal',
            mean='Constant'
        )
        
        fixed_res = temp_am.fix(self.fitted_garch.params)
        forecasts = fixed_res.forecast(horizon=horizon, reindex=False)
        future_scaled_var = forecasts.variance.iloc[-1].values
        future_var = future_scaled_var / (self.scale ** 2)
        
        print(f"Future {horizon} days predicted volatility：{future_var}")
        return future_var
        
    def predict_cond_variance(self, log_ret):
        if self.fitted_garch is None:
            raise ValueError("GARCH model is not trained/loaded")
        
        scaled_cond_var = self.fitted_garch.conditional_volatility ** 2
        
        cond_var = scaled_cond_var / (self.scale ** 2)
        full_cond_var = np.zeros(len(log_ret))
        full_cond_var[:len(cond_var)] = cond_var
        return full_cond_var
    
    def get_ground_truth_variance(self, log_ret):
        residuals, _, _ = self.get_residuals(log_ret)
        gt_variance = residuals ** 2
        return gt_variance
    
    def save(self, path="./garch_assets.npz"):
        if self.fitted_garch is None:
            raise ValueError("Garch is not trained")
        
        params_array = self.fitted_garch.params.values
        np.savez(path,
                 params=params_array,
                 p=self.p,
                 q=self.q,
                 scale=self.scale,
                 lag=self.lag)
        print(f"GARCH asset saved")
    
    def load(self, log_ret, path="./garch_assets.npz"):
        assets = np.load(path)
        self.p = int(assets["p"])
        self.q = int(assets["q"])
        self.scale = float(assets["scale"])
        self.lag = int(assets["lag"])
        saved_params = assets["params"]
        
        residuals, _, _ = self.get_residuals(log_ret)
        scaled_residuals = residuals * self.scale
        
        model = arch_model(scaled_residuals, vol='GARCH', p=self.p, q=self.q, dist='Normal', mean='Constant')
        self.fitted_garch = model.fix(saved_params)
        
        print("GARCH rebuild successfully")
        return self.fitted_garch

if __name__ == "__main__":
    print("1. Load log return")
    log_ret = get_log_return_series()
    
    print("2. Initialize Garch model")
    garch_model = GarchModel(lag=90, p=1, q=1)
    
    print("3. Load pretrained ar model")
    garch_model.load_ar_model("./ar_model.pth")
    
    print("4. Train Garch model")
    garch_model.train_garch(log_ret)
    
    print("5. Visualize difference")
    garch_variance = garch_model.predict_cond_variance(log_ret)
    gt_variance = garch_model.get_ground_truth_variance(log_ret)
    
    np.savez("./garch_results.npz", garch_variance=garch_variance, gt_variance=gt_variance)
    print("GARCH results saved to ./garch_results.npz")
    
    print(f"6. Save GARCH assets")
    garch_model.save("./garch_assets.npz")
    print("="*80)
    print("7. Test: Load GARCH model in a NEW instance (simulate real usage)")
    print("="*80)
    new_garch_model = GarchModel()
    new_garch_model.load_ar_model("./ar_model.pth")
    new_garch_model.load(log_ret, "./garch_assets.npz")
    
    print("\n8. Generate predictions from loaded model")
    garch_variance_loaded = new_garch_model.predict_cond_variance(log_ret)
    
    print("\n9. Verify: Are predictions from trained and loaded models identical?")
    is_identical = np.allclose(
        garch_variance[garch_model.lag:], 
        garch_variance_loaded[garch_model.lag:],
        atol=1e-6
    )
    print(f"Predictions are identical: {is_identical}")
    
    print("\n10. Save final results for GINN")
    np.savez("./garch_results.npz", garch_variance=garch_variance_loaded, gt_variance=gt_variance)
    print("Final results saved to ./garch_results.npz")
    
    print("\n11. Testing future volatility in 5 days")
    print("="*80)
    future_var = garch_model.forecast_future(log_ret, horizon=5)