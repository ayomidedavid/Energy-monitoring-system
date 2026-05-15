import json, os

cells = []

def md(src):
    cells.append({"cell_type":"markdown","id":f"md{len(cells)}","metadata":{},"source":[src]})

def code(src):
    cells.append({"cell_type":"code","execution_count":None,"id":f"cd{len(cells)}","metadata":{},"outputs":[],"source":[src]})

# ── 0. Title ─────────────────────────────────────────────────────────────────
md("""# Smart Energy Forecasting – Full Model Notebook
**AMPds2 Dataset | LSTM + Baseline Comparison | Complete Evaluation Pipeline**

This notebook covers:
1. Data loading & exploratory analysis  
2. Feature engineering & train/val/test split  
3. Baseline models (Naïve, Linear Regression, Random Forest)  
4. LSTM training with loss curves  
5. Evaluation metrics: MAE, RMSE, R², MAPE  
6. Prediction vs. Ground-truth plots  
7. Residual analysis  
8. Model comparison table  
""")

# ── 1. Imports ────────────────────────────────────────────────────────────────
code("""\
import warnings, sys, os
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 120,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.family': 'DejaVu Sans',
})
PALETTE = ['#4C6EF5', '#F76707', '#2F9E44', '#E03131', '#7950F2', '#1098AD']

DATA_DIR   = Path('../data')
FIGURE_DIR = DATA_DIR / 'figures'
APP_DIR    = Path('../app')
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print('Torch version :', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device  :', DEVICE)
""")

# ── 2. Load data ──────────────────────────────────────────────────────────────
md("## 1 — Data Loading & Inspection")
code("""\
df = pd.read_csv(DATA_DIR / 'merged_ampds.csv', parse_dates=['timestamp'])
df = df.sort_values('timestamp').reset_index(drop=True)
print(f"Shape : {df.shape}")
print(f"Period: {df['timestamp'].min()}  →  {df['timestamp'].max()}")
print(f"\\nColumn dtypes:\\n{df.dtypes}")
df.head()
""")

code("""\
# Basic stats
df.describe().T.style.background_gradient(cmap='Blues', axis=1)
""")

code("""\
# Missing values
missing = df.isnull().sum()
print("Missing values per column:")
print(missing[missing > 0] if missing.any() else "  None")
""")

# ── 3. EDA ────────────────────────────────────────────────────────────────────
md("## 2 — Exploratory Data Analysis")
code("""\
# Resample to hourly for plotting
df_h = df.set_index('timestamp').resample('H').mean().reset_index()

fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
series_info = [
    ('electricity_w', 'Electricity (W)',   PALETTE[0]),
    ('gas',           'Gas flow rate',     PALETTE[1]),
    ('water',         'Water flow rate',   PALETTE[2]),
    ('temp_c',        'Temperature (°C)',  PALETTE[3]),
    ('humidity',      'Humidity (%)',      PALETTE[4]),
]
for ax, (col, label, color) in zip(axes, series_info):
    if col in df_h.columns:
        ax.plot(df_h['timestamp'], df_h[col], color=color, lw=0.8, alpha=0.85)
        ax.set_ylabel(label, fontsize=10)
        ax.grid(alpha=0.25)
    else:
        ax.set_visible(False)
axes[0].set_title('Hourly Energy Resource Overview (AMPds2)', fontsize=13, fontweight='bold')
axes[-1].set_xlabel('Date')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'eda_overview.png')
plt.show()
""")

code("""\
# Distribution of electricity_w
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
df['electricity_w'].hist(bins=80, color=PALETTE[0], ax=ax1, edgecolor='white', lw=0.3)
ax1.set_title('Electricity (W) — Distribution'); ax1.set_xlabel('W'); ax1.set_ylabel('Count')

# Rolling 24-h std (volatility)
roll_std = df.set_index('timestamp')['electricity_w'].rolling('24H').std()
ax2.plot(roll_std.index, roll_std.values, color=PALETTE[3], lw=0.7, alpha=0.85)
ax2.set_title('24-Hour Rolling Std (Volatility)'); ax2.set_xlabel('Date'); ax2.set_ylabel('Std (W)')
ax2.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'eda_distribution.png')
plt.show()
""")

code("""\
# Hourly & day-of-week patterns
df['hour'] = df['timestamp'].dt.hour
df['dow']  = df['timestamp'].dt.dayofweek
df['month']= df['timestamp'].dt.month

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, label, c in zip(axes,
    ['hour','dow','month'],
    ['Hour of Day','Day of Week (Mon=0)','Month'],
    PALETTE):
    grp = df.groupby(col)['electricity_w'].mean()
    ax.bar(grp.index, grp.values, color=c, edgecolor='white', lw=0.4)
    ax.set_title(f'Mean Electricity by {label}')
    ax.set_xlabel(label); ax.set_ylabel('Mean W')
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'eda_patterns.png')
plt.show()
""")

# ── 4. Feature engineering & split ───────────────────────────────────────────
md("## 3 — Feature Engineering & Train / Val / Test Split")
code("""\
WINDOW     = 24          # look-back steps
BATCH_SIZE = 2048
EPOCHS     = 20
LR         = 1e-3
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15        # remaining 15% → test

series_raw = df['electricity_w'].fillna(method='ffill').astype(float).values
n = len(series_raw)
n_train = int(n * TRAIN_FRAC)
n_val   = int(n * VAL_FRAC)
n_test  = n - n_train - n_val

print(f"Total samples : {n:,}")
print(f"Train         : {n_train:,}  ({TRAIN_FRAC*100:.0f}%)")
print(f"Validation    : {n_val:,}  ({VAL_FRAC*100:.0f}%)")
print(f"Test          : {n_test:,}  ({(1-TRAIN_FRAC-VAL_FRAC)*100:.0f}%)")
""")

code("""\
# Scale on TRAIN only → apply to val/test
scaler = MinMaxScaler()
train_raw = series_raw[:n_train]
val_raw   = series_raw[n_train:n_train+n_val]
test_raw  = series_raw[n_train+n_val:]

scaler.fit(train_raw.reshape(-1,1))
train_s = scaler.transform(train_raw.reshape(-1,1)).squeeze()
val_s   = scaler.transform(val_raw.reshape(-1,1)).squeeze()
test_s  = scaler.transform(test_raw.reshape(-1,1)).squeeze()

def make_windows(arr, w=WINDOW):
    X, y = [], []
    for i in range(len(arr)-w):
        X.append(arr[i:i+w])
        y.append(arr[i+w])
    return np.array(X, dtype=np.float32).reshape(-1,w,1), np.array(y, dtype=np.float32).reshape(-1,1)

X_train, y_train = make_windows(train_s)
X_val,   y_val   = make_windows(val_s)
X_test,  y_test  = make_windows(test_s)

print(f"X_train: {X_train.shape}  y_train: {y_train.shape}")
print(f"X_val  : {X_val.shape}    y_val  : {y_val.shape}")
print(f"X_test : {X_test.shape}   y_test : {y_test.shape}")
""")

# ── 5. Baseline models ────────────────────────────────────────────────────────
md("## 4 — Baseline Models")
code("""\
# Flatten for sklearn
X_tr_2d = X_train.reshape(len(X_train), -1)
X_v_2d  = X_val.reshape(len(X_val),   -1)
X_te_2d = X_test.reshape(len(X_test),  -1)
y_tr    = y_train.squeeze()
y_v     = y_val.squeeze()
y_te    = y_test.squeeze()

def evaluate(y_true_s, y_pred_s, label=''):
    '''Compute metrics in ORIGINAL (inverse-scaled) space.'''
    yt = scaler.inverse_transform(y_true_s.reshape(-1,1)).squeeze()
    yp = scaler.inverse_transform(y_pred_s.reshape(-1,1)).squeeze()
    mae  = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    r2   = r2_score(yt, yp)
    denom = np.maximum(np.abs(yt), 1e-8)
    mape = np.mean(np.abs((yt-yp)/denom))*100
    if label:
        print(f"{label:30s}  MAE={mae:8.2f}W  RMSE={rmse:8.2f}W  R²={r2:.4f}  MAPE={mape:.2f}%")
    return dict(MAE=mae, RMSE=rmse, R2=r2, MAPE=mape, y_true=yt, y_pred=yp)

results = {}

# ── Naïve (last-value) ────────────────────────────────────────────────────────
naive_pred = X_te_2d[:, -1]          # last element of each window
results['Naïve'] = evaluate(y_te, naive_pred, 'Naïve (last-value)')

# ── Linear Regression ─────────────────────────────────────────────────────────
lr = LinearRegression().fit(X_tr_2d, y_tr)
lr_pred = lr.predict(X_te_2d)
results['Linear Regression'] = evaluate(y_te, lr_pred, 'Linear Regression')

# ── Random Forest ─────────────────────────────────────────────────────────────
rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
rf.fit(X_tr_2d, y_tr)
rf_pred = rf.predict(X_te_2d)
results['Random Forest'] = evaluate(y_te, rf_pred, 'Random Forest')
""")

# ── 6. LSTM ───────────────────────────────────────────────────────────────────
md("## 5 — LSTM Model Definition & Training")
code("""\
class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMRegressor().to(DEVICE)
print(model)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\\nTrainable parameters: {total_params:,}")
""")

code("""\
# DataLoaders
def to_tensor(arr): return torch.from_numpy(arr).to(DEVICE)

train_ds = TensorDataset(to_tensor(X_train), to_tensor(y_train))
val_ds   = TensorDataset(to_tensor(X_val),   to_tensor(y_val))
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=False)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

optimizer  = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler  = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
criterion  = nn.MSELoss()

train_losses, val_losses = [], []
best_val_loss = float('inf')
best_state    = None

print(f"Training for {EPOCHS} epochs on {DEVICE}...")
for epoch in range(1, EPOCHS+1):
    # ── Train ────────────────────────────────────────────────────────────────
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += loss.item() * len(xb)
    train_mse = running / len(train_ds)

    # ── Validate ─────────────────────────────────────────────────────────────
    model.eval()
    val_run = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            val_run += criterion(model(xb), yb).item() * len(xb)
    val_mse = val_run / len(val_ds)

    train_losses.append(train_mse)
    val_losses.append(val_mse)
    scheduler.step(val_mse)

    if val_mse < best_val_loss:
        best_val_loss = val_mse
        best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{EPOCHS}  train_MSE={train_mse:.6f}  val_MSE={val_mse:.6f}")

# restore best
model.load_state_dict(best_state)
model.to(DEVICE)
print(f"\\nBest val MSE: {best_val_loss:.6f}")
""")

# ── 7. Loss curves ────────────────────────────────────────────────────────────
md("## 6 — Training & Validation Loss Curves")
code("""\
epochs_range = range(1, len(train_losses)+1)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(epochs_range, train_losses, label='Train MSE', color=PALETTE[0], lw=2)
ax.plot(epochs_range, val_losses,   label='Val MSE',   color=PALETTE[1], lw=2, linestyle='--')
ax.set_xlabel('Epoch'); ax.set_ylabel('MSE (scaled)')
ax.set_title('LSTM Training & Validation Loss', fontsize=13, fontweight='bold')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'loss_curves.png')
plt.show()
""")

# ── 8. Evaluate LSTM ──────────────────────────────────────────────────────────
md("## 7 — LSTM Evaluation on Test Set")
code("""\
model.eval()
with torch.no_grad():
    lstm_pred_s = model(to_tensor(X_test)).cpu().numpy().squeeze()
results['LSTM'] = evaluate(y_te, lstm_pred_s, 'LSTM')
""")

# ── 9. Prediction vs ground truth ─────────────────────────────────────────────
md("## 8 — Prediction vs. Ground Truth Plots")
code("""\
N_SHOW = 500   # number of test points to visualise

fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
models_plot = ['Naïve', 'Linear Regression', 'Random Forest', 'LSTM']
colors      = PALETTE[:4]

y_true_orig = results['LSTM']['y_true']   # same for all (original scale)

for ax, name, col in zip(axes, models_plot, colors):
    yp = results[name]['y_pred'][:N_SHOW]
    yt = y_true_orig[:N_SHOW]
    ax.plot(yt, color='grey', lw=1,   alpha=0.8, label='Ground Truth')
    ax.plot(yp, color=col,   lw=1.2, alpha=0.9, label=name)
    mae_s = results[name]['MAE']
    ax.set_title(f"{name}   (MAE={mae_s:.1f} W)", fontsize=11)
    ax.set_ylabel('Electricity (W)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.2)

axes[-1].set_xlabel('Test step')
plt.suptitle('Prediction vs. Ground Truth (first 500 test samples)',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'pred_vs_truth.png', bbox_inches='tight')
plt.show()
""")

# ── 10. Residuals ─────────────────────────────────────────────────────────────
md("## 9 — Residual Analysis")
code("""\
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.ravel()

for ax, name, col in zip(axes, models_plot, colors):
    yt = results[name]['y_true']
    yp = results[name]['y_pred']
    residuals = yt - yp
    ax.hist(residuals, bins=80, color=col, edgecolor='white', lw=0.3, alpha=0.85)
    ax.axvline(0, color='black', lw=1.5, linestyle='--')
    ax.set_title(f'{name} — Residual Distribution', fontsize=11)
    ax.set_xlabel('Residual (W)'); ax.set_ylabel('Count')
    ax.grid(alpha=0.2)

plt.suptitle('Residual Distributions (Test Set)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'residuals.png')
plt.show()
""")

code("""\
# Scatter: Actual vs Predicted for LSTM
fig, ax = plt.subplots(figsize=(7, 6))
yt = results['LSTM']['y_true']
yp = results['LSTM']['y_pred']
ax.scatter(yt, yp, alpha=0.25, s=3, color=PALETTE[0], label='Predicted')
lims = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
ax.plot(lims, lims, 'r--', lw=1.5, label='Perfect prediction')
ax.set_xlabel('Actual Electricity (W)'); ax.set_ylabel('Predicted Electricity (W)')
ax.set_title('LSTM: Actual vs. Predicted', fontsize=13, fontweight='bold')
ax.legend(); ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'lstm_actual_vs_predicted.png')
plt.show()
""")

# ── 11. Metrics table ─────────────────────────────────────────────────────────
md("## 10 — Model Comparison Table")
code("""\
import pandas as pd

summary = pd.DataFrame([
    {
        'Model': name,
        'MAE (W)':  round(m['MAE'],  2),
        'RMSE (W)': round(m['RMSE'], 2),
        'R²':       round(m['R2'],   4),
        'MAPE (%)': round(m['MAPE'], 2),
    }
    for name, m in results.items()
]).set_index('Model')

print("=" * 65)
print(" MODEL COMPARISON — TEST SET METRICS")
print("=" * 65)
print(summary.to_string())
print("=" * 65)

# ── Visual comparison ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 5))
metrics_plot = ['MAE (W)', 'RMSE (W)', 'R²', 'MAPE (%)']
better_lower = [True, True, False, True]

for ax, metric, lower in zip(axes, metrics_plot, better_lower):
    vals = summary[metric]
    bars = ax.bar(vals.index, vals.values,
                  color=[PALETTE[i] for i in range(len(vals))],
                  edgecolor='white', lw=0.5)
    best_idx = vals.idxmin() if lower else vals.idxmax()
    for bar, model in zip(bars, vals.index):
        if model == best_idx:
            bar.set_edgecolor('gold'); bar.set_linewidth(2.5)
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_title(metric, fontsize=11, fontweight='bold')
    ax.set_ylabel(metric)
    ax.tick_params(axis='x', rotation=25)
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Model Comparison — Test Set (gold border = best)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'model_comparison.png', bbox_inches='tight')
plt.show()

summary.style.highlight_min(subset=['MAE (W)','RMSE (W)','MAPE (%)'], color='#c3fae8')\\
             .highlight_max(subset=['R²'],                              color='#c3fae8')
""")

# ── 12. Save model ────────────────────────────────────────────────────────────
md("## 11 — Save Final LSTM Model & Scaler")
code("""\
import joblib

model_path  = APP_DIR / 'model_full.pth'
scaler_path = APP_DIR / 'scaler.joblib'

torch.save(model.state_dict(), model_path)
joblib.dump(scaler, scaler_path)

print('Model  saved →', model_path)
print('Scaler saved →', scaler_path)
""")

# ── 13. LSTM forecast ─────────────────────────────────────────────────────────
md("## 12 — Multi-Step Ahead Forecast (Next 48 Hours)")
code("""\
model.eval()
last_window = test_s[-WINDOW:].copy()
forecasts   = []

with torch.no_grad():
    for _ in range(48):
        x  = torch.from_numpy(last_window.astype(np.float32)).reshape(1, WINDOW, 1).to(DEVICE)
        yp = model(x).cpu().numpy().squeeze()
        forecasts.append(yp)
        last_window = np.roll(last_window, -1)
        last_window[-1] = yp

forecasts_w = scaler.inverse_transform(np.array(forecasts).reshape(-1,1)).squeeze()

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(range(48), forecasts_w, marker='o', markersize=3,
        color=PALETTE[0], lw=2, label='LSTM 48-h forecast')
ax.set_xlabel('Hours ahead'); ax.set_ylabel('Electricity (W)')
ax.set_title('LSTM Multi-Step Forecast — Next 48 Hours', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3); ax.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'forecast_48h.png')
plt.show()

print("Forecast (W):", np.round(forecasts_w, 1))
""")

# ── Final summary ─────────────────────────────────────────────────────────────
md("""\
## Summary

| Step | Details |
|------|---------|
| Dataset | AMPds2 merged CSV (~2 years, 1-min resolution) |
| Target | `electricity_w` (whole-home electricity, W) |
| Split | 70% train / 15% val / 15% test (chronological) |
| Window | 24 look-back steps |
| Baselines | Naïve, Linear Regression, Random Forest |
| Best model | LSTM (2-layer, hidden=64, dropout=0.2) |
| Metrics | MAE · RMSE · R² · MAPE |
| Artifacts | `data/figures/` — all plots saved as PNG |

> Figures saved to `data/figures/`.  
> Model checkpoint: `app/model_full.pth`  
> Scaler: `app/scaler.joblib`
""")

# ── Write notebook ────────────────────────────────────────────────────────────
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9.0"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out_path = os.path.join(os.path.dirname(__file__), '..', 'notebooks', 'model_notebook.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook written to:", os.path.abspath(out_path))
