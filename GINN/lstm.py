import torch
from torch import nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from data_processing import get_log_return_series
from garch import GarchModel

class LstmNetwork(nn.Module):
    def __init__(self, input_size=1, hidden_size=256, num_layers=3, dropout=0.2, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, 
            hidden_size=256, 
            num_layers=2, 
            dropout=0.1, 
            batch_first=True
        )
        self.linear = nn.Linear(in_features=256, out_features=128)
        self.batchnorm = nn.BatchNorm1d(num_features=128)
        self.relu = nn.ReLU()
        self.out = nn.Linear(in_features=128, out_features=1)
        
    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        x = hn[-1]
        x = self.linear(x)
        x = self.batchnorm(x)
        x = self.relu(x)
        x = self.out(x)
        return x

class LSTMDataset(Dataset):
    def __init__(self, X_seq, y_gt_var, y_garch_var):
        self.X = torch.tensor(X_seq, dtype=torch.float32)
        self.y_gt = torch.tensor(y_gt_var, dtype=torch.float32).unsqueeze(1)
        self.y_garch = torch.tensor(y_garch_var, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return self.X.shape[0]
    
    def __getitem__(self, idx):
        return self.X[idx], self.y_gt[idx], self.y_garch[idx]
    
def garch_fused_loss(lstm_pred, y_gt, y_garch, lambda_garch):
    mse_gt = nn.MSELoss()(lstm_pred, y_gt)
    mse_garch = nn.MSELoss()(lstm_pred, y_garch)
    total_loss = (1 - lambda_garch) * mse_gt + lambda_garch * mse_garch
    return total_loss 
 
def train_lstm_one_epoch(loader: DataLoader, model: LstmNetwork, optimizer, device, lambda_garch):
    model.train()
    running_loss = 0.0
    size = len(loader.dataset)
    
    for _, (xb, yb_gt, yb_garch) in enumerate(loader):
        xb, yb_gt, yb_garch = xb.to(device), yb_gt.to(device), yb_garch.to(device)
        lstm_pred = model(xb)
        loss = garch_fused_loss(lstm_pred, yb_gt, yb_garch, lambda_garch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
    
    epoch_loss = running_loss / size
    print(f"Training Loss (fused GARCH): {epoch_loss:.10e}")
    return epoch_loss

def validate_lstm(loader: DataLoader, model: LstmNetwork, device, lambda_garch):
    model.eval()
    running_loss = 0.0
    size = len(loader.dataset)
    
    with torch.no_grad():
        for xb, yb_gt, yb_garch in loader:
            xb, yb_gt, yb_garch = xb.to(device), yb_gt.to(device), yb_garch.to(device)
            lstm_pred = model(xb)
            loss = garch_fused_loss(lstm_pred, yb_gt, yb_garch, lambda_garch)
            running_loss += loss.item() * xb.size(0)
    
    val_loss = running_loss / size
    print(f"Validation Loss (fused GARCH): {val_loss:.10e}")
    return val_loss

def build_lstm_sequences(residuals, seq_len=90):
    X_seq = []
    for i in range(seq_len, len(residuals) - 1):
        window = residuals[i - seq_len : i].reshape(-1, 1)
        X_seq.append(window)
    return np.array(X_seq)

def train_lstm_main(
    seq_len=90,
    epochs=8,
    batch_size=64,
    lr=1e-4,
    lambda_garch=0.1,
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    log_ret = get_log_return_series()
    garch_model = GarchModel(lag=seq_len, p=1, q=1)
    garch_model.load_ar_model("./ar_model.pth")
    garch_model.load(log_ret, "./garch_assets.npz")
    
    residuals, _, _ = garch_model.get_residuals(log_ret)
    gt_var = garch_model.get_ground_truth_variance(log_ret)
    garch_var = garch_model.predict_cond_variance(log_ret)
    
    X_seq = build_lstm_sequences(residuals, seq_len=seq_len)
    y_gt_var = gt_var[seq_len:-1]
    y_garch_var = garch_var[seq_len:-1]
    
    train_size = int(0.85 * len(X_seq))
    X_train, X_val = X_seq[:train_size], X_seq[train_size:]
    y_gt_train, y_gt_val = y_gt_var[:train_size], y_gt_var[train_size:]
    y_garch_train, y_garch_val = y_garch_var[:train_size], y_garch_var[train_size:]
    
    train_dataset = LSTMDataset(X_train, y_gt_train, y_garch_train)
    val_dataset = LSTMDataset(X_val, y_gt_val, y_garch_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = LstmNetwork(input_size=1, hidden_size=256, num_layers=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        train_loss = train_lstm_one_epoch(train_loader, model, optimizer, device, lambda_garch)
        val_loss = validate_lstm(val_loader, model, device, lambda_garch)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "./lstm_best.pth")
            print(f"Best model saved (val loss: {best_val_loss:.10e})")
    
    print("Best model saved to ./lstm_best.pth")
    return model

if __name__ == "__main__":
    train_lstm_main(
        seq_len=90,
        epochs=15,
        batch_size=64,
        lr=1e-4,
        lambda_garch=0.3,
    )