"""Generate synthetic energy dataset similar in structure to AMPds.
Produces a CSV with timestamp and electricity_w (and optional gas, water, temp, humidity).
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic_ampds.csv'))

def generate_minutes(days=7, freq='1H'):
    # default hourly for faster training; set freq='1min' for minute-level
    start = datetime(2020,1,1)
    periods = int((24*60/datetime.strptime('00:01','%H:%M').minute) * days) if freq=='1min' else int(24*(days))
    idx = pd.date_range(start, periods=periods, freq=freq)
    base = 300 + 50*np.sin(np.linspace(0, 6.28*days, len(idx)))
    noise = np.random.normal(0, 30, size=len(idx))
    spikes = (np.random.rand(len(idx))>0.995).astype(float)*2000
    electricity = (base + noise + spikes).clip(min=0)
    gas = (np.random.rand(len(idx))*0.5).round(3)
    water = (np.random.rand(len(idx))*20).round(3)
    temp = 15 + 10*np.sin(np.linspace(0, 6.28*days, len(idx))) + np.random.normal(0,1,len(idx))
    humidity = (50 + 10*np.cos(np.linspace(0, 6.28*days, len(idx))) + np.random.normal(0,5,len(idx))).clip(0,100)
    df = pd.DataFrame({'timestamp': idx, 'electricity_w': electricity, 'gas': gas, 'water': water, 'temp_c': temp, 'humidity': humidity})
    return df

def main():
    df = generate_minutes(days=30, freq='1H')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print('Wrote synthetic data to', OUT)

if __name__ == '__main__':
    main()
