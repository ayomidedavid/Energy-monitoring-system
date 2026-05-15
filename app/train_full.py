import os
import pandas as pd
import numpy as np
import torch
from torch import nn, optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from app.model import LSTMRegressor, save_model

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)


def load_merged(path):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    if 'electricity_w' not in df.columns:
        raise RuntimeError('merged CSV must contain electricity_w')
    return df


def make_windows_array(series, window=24):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    X = np.array(X).reshape(-1, window, 1)
    y = np.array(y).reshape(-1, 1)
    return X, y


def split_by_time(df, train_frac=0.7, val_frac=0.15):
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train:n_train + n_val].copy()
    test = df.iloc[n_train + n_val:].copy()
    return train, val, test


def evaluate_true_pred(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    # MAPE: avoid division by zero
    denom = np.maximum(np.abs(y_true), 1e-8)
    mape = np.mean(np.abs((y_true - y_pred) / denom)) * 100.0
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE%': mape}


def train_full(merged_csv_path, epochs=10, lr=1e-3, window=24, batch_size=2048, model_out=None):
    df = load_merged(merged_csv_path)
    train_df, val_df, test_df = split_by_time(df)

    # Save test set separately
    test_out = os.path.join(DATA_DIR, 'merged_ampds_test.csv')
    test_df.to_csv(test_out, index=False)

    # Scale using train
    scaler = MinMaxScaler()
    train_series = train_df['electricity_w'].fillna(method='ffill').astype(float).values
    scaler.fit(train_series.reshape(-1, 1))

    def scale_series(s):
        arr = s.fillna(method='ffill').astype(float).values
        return scaler.transform(arr.reshape(-1, 1)).squeeze()

    train_s = scale_series(train_df['electricity_w'])
    val_s = scale_series(val_df['electricity_w'])
    test_s = scale_series(test_df['electricity_w'])

    X_train, y_train = make_windows_array(train_s, window)
    X_val, y_val = make_windows_array(val_s, window)
    X_test, y_test = make_windows_array(test_s, window)

    X_train = torch.from_numpy(X_train).float()
    y_train = torch.from_numpy(y_train).float()
    X_val = torch.from_numpy(X_val).float()
    y_val = torch.from_numpy(y_val).float()
    X_test = torch.from_numpy(X_test).float()
    y_test = torch.from_numpy(y_test).float()

    train_ds = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    device = torch.device('cpu')
    model = LSTMRegressor().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val = float('inf')
    for epoch in range(epochs):
        model.train()
        tot_loss = 0.0
        batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            batches += 1
        train_loss = tot_loss / max(1, batches)

        # validation
        model.eval()
        with torch.no_grad():
            out_val = model(X_val.to(device)).cpu().numpy()
            val_loss = float(mean_squared_error(y_val.numpy(), out_val))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs} train_mse={train_loss:.6f} val_mse={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            # save intermediate best
            out_path = model_out or os.path.join(os.path.dirname(__file__), 'model_full.pth')
            save_model(model, out_path)

    # final evaluation on test
    model = LSTMRegressor()
    model.load_state_dict(torch.load(out_path, map_location=device))
    model.to(device)
    model.eval()
    with torch.no_grad():
        preds = model(X_test.to(device)).cpu().numpy().squeeze()
    y_true = y_test.numpy().squeeze()
    # inverse scale
    preds_inv = scaler.inverse_transform(preds.reshape(-1, 1)).squeeze()
    y_true_inv = scaler.inverse_transform(y_true.reshape(-1, 1)).squeeze()

    metrics = evaluate_true_pred(y_true_inv, preds_inv)

    # save artifacts
    joblib.dump(scaler, os.path.join(os.path.dirname(__file__), 'scaler.joblib'))
    print('Saved scaler and model. Test metrics:')
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print('Test set CSV:', test_out)
    return metrics


if __name__ == '__main__':
    import sys
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'merged_ampds.csv')
    if len(sys.argv) > 1:
        path = sys.argv[1]
    train_full(path, epochs=10)
