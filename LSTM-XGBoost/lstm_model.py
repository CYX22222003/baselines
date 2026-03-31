from data_loader import load_raw_data, build_lstm_input_set, LSTMDataset
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import os
import joblib


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
scaler_path = os.path.join(BASE_DIR, "lstm", "scaler")
y_scaler_path = os.path.join(BASE_DIR, "lstm", "y_scaler")
model_path = os.path.join(BASE_DIR, "lstm", "model_encoder")
full_model_path = os.path.join(BASE_DIR, "lstm", "model_full")

class LstmModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=16, 
            hidden_size=64, 
            num_layers=2, 
            batch_first=True, 
            dropout=0.2
        )
        self.fc = nn.Linear(64, 64)
        self.dropout = nn.Dropout(0,2)
        self.relu = nn.ReLU()

    def forward(self, x):
        out, _ = self.lstm(x)
        z = out[:, -1, :]  # last hidden output
        z = self.fc(z)
        z = self.dropout(z)
        z = self.relu(z)
        return z


class LstmPretrained(nn.Module):
    def __init__(self, encoder: LstmModel):
        super().__init__()
        self.encoder = encoder
        # Pretrained head
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        z = self.encoder(x)
        y = self.head(z)
        return y.reshape(-1)
    
def scale_train_data(X_train, y_train, tosave=False):
    x_scaler = MinMaxScaler()
    num_samples, n_steps, n_features = X_train.shape
    X_train_flat = X_train.reshape(-1, n_features)
    X_train_scaled_flat = x_scaler.fit_transform(X_train_flat)
    X_train = X_train_scaled_flat.reshape(num_samples, n_steps, n_features)
    
    y_scaler = MinMaxScaler()
    y_train = y_train.reshape(-1, 1)
    y_train_scaled = y_scaler.fit_transform(y_train).reshape(-1)
    
    if tosave:
        joblib.dump(x_scaler, scaler_path)
        joblib.dump(y_scaler, y_scaler_path)
        print("scaler saved succesfully")
    return x_scaler, y_scaler, X_train, y_train_scaled

def scale_test_data(X_test, y_test, x_scaler, y_scaler):
    num_test, n_steps, n_features = X_test.shape
    X_test_flat = X_test.reshape(-1, n_features)
    X_test_scaled_flat = x_scaler.transform(X_test_flat)
    X_test = X_test_scaled_flat.reshape(num_test, n_steps, n_features)

    y_test = y_test.reshape(-1, 1)
    y_test_scaled = y_scaler.transform(y_test).reshape(-1)
    
    return X_test, y_test_scaled

def lstm_train_loop(dataset: LSTMDataset, model: nn.Module, loss_fn, optimizer):
    size = len(dataset)
    model.train()
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    running_loss = 0.0
    for batch_idx, (xb, yb) in enumerate(loader):
        xb = xb.float()
        yb = yb.float()

        optimizer.zero_grad()

        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)

    epoch_loss = running_loss / size
    print(f"Average traning loss: {epoch_loss: .4f}")
    return epoch_loss


def lstm_eval_loop(dataset: LSTMDataset, model: nn.Module, loss_fn):
    model.eval()
    running_loss = 0.0
    loader = DataLoader(dataset)
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.float(), yb.float()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            running_loss += loss.item() * xb.size(0)
    return running_loss / len(dataset)


def mape(y_pred, y_true, epsilon=1e-8):
    return torch.mean(torch.abs((y_true - y_pred) / (y_true + epsilon)))


def minmax_rmse(y_pred, y_true, epsilon=1e-8):
    y_min = torch.min(y_true)
    y_max = torch.max(y_true)
    scale = y_max - y_min + epsilon
    return torch.sqrt(torch.mean((y_true - y_pred) ** 2)) / scale


if __name__ == "__main__":
    encoder = LstmModel()
    trainer = LstmPretrained(encoder)
    data = load_raw_data()
    X, y = build_lstm_input_set(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )

    x_scaler, y_scaler, X_train, y_train = scale_train_data(X_train=X_train, y_train=y_train, tosave=True)
    X_test, y_test = scale_test_data(X_test=X_test, y_test=y_test, x_scaler=x_scaler, y_scaler=y_scaler)
    
    train_dataset = LSTMDataset(X_train, y_train)
    test_dataset = LSTMDataset(X_test, y_test)
    optimizer = torch.optim.Adam(trainer.parameters(), lr=1e-3, weight_decay=1e-5)

    loss_fn = nn.HuberLoss(delta=0.1)
    epoches = 5
    for epoch in range(epoches):
        print(f"\nEpoch {epoch+1}")
        train_loss = lstm_train_loop(train_dataset, trainer, loss_fn, optimizer)
    
    test_loss = lstm_eval_loop(test_dataset, trainer, loss_fn)
    print(f"Test loss: {test_loss:.4f}")

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    torch.save(encoder.state_dict(), model_path)
    
    trainer.eval()
    torch.save(trainer.state_dict(), full_model_path)
    print(f"Full model saved to: {full_model_path}")
    
    