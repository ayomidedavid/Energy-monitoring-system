import torch
import torch.nn as nn
import numpy as np

class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, out_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, out_size)

    def forward(self, x):
        # x: (batch, seq, feature)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model(path, device=None):
    device = device or (torch.device('cpu'))
    model = LSTMRegressor()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_from_series(model, series, window=24, device=None):
    device = device or torch.device('cpu')
    model.to(device)
    arr = np.array(series[-window:], dtype=np.float32).reshape(1, window, 1)
    x = torch.from_numpy(arr).to(device)
    with torch.no_grad():
        y = model(x)
    return float(y.cpu().numpy().squeeze())
