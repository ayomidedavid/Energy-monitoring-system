import os
import pandas as pd
import numpy as np
import torch
from torch import nn, optim
from sklearn.preprocessing import MinMaxScaler
from app.model import LSTMRegressor, save_model

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_PATH, exist_ok=True)

def load_csv(path):
    df = pd.read_csv(path, parse_dates=True)
    # Expect electricity_w column
    if 'electricity_w' not in df.columns:
        raise RuntimeError('CSV must contain electricity_w column')
    series = df['electricity_w'].fillna(method='ffill').astype(float).values
    return series

def make_windows(series, window=24):
    X, y = [], []
    for i in range(len(series)-window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    X = np.array(X).reshape(-1, window, 1)
    y = np.array(y).reshape(-1,1)
    return X, y

def train(path_csv, epochs=10, lr=1e-3, window=24, batch_size=1024, model_out=None):
    series = load_csv(path_csv)
    scaler = MinMaxScaler()
    series = scaler.fit_transform(series.reshape(-1,1)).squeeze()
    X, y = make_windows(series, window=window)

    # create DataLoader to avoid OOM
    X = torch.from_numpy(X).float()
    y = torch.from_numpy(y).float()
    dataset = torch.utils.data.TensorDataset(X, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device('cpu')
    model = LSTMRegressor().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            batches += 1
        avg_loss = epoch_loss / max(1, batches)
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch+1}/{epochs} avg_loss={avg_loss:.6f}")

    out_path = model_out or os.path.join(os.path.dirname(__file__), 'model.pth')
    save_model(model, out_path)
    print('Saved model to', out_path)

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python train.py path/to/data.csv')
        sys.exit(1)
    train(sys.argv[1], epochs=20)
