from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
import os
import shutil
import pandas as pd
from app.model import load_model, predict_from_series

app = FastAPI(title='EnergyAI')
BASE = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE, '..', 'data')
MODEL_PATH = os.path.join(BASE, 'model.pth')
os.makedirs(DATA_DIR, exist_ok=True)


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/upload-csv')
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail='Only CSV files accepted')
    dest = os.path.join(DATA_DIR, 'uploaded.csv')
    with open(dest, 'wb') as f:
        shutil.copyfileobj(file.file, f)
    return {'message': 'uploaded', 'path': dest}


@app.post('/train')
def train_endpoint():
    # runs training using the uploaded.csv if present
    from app.train import train
    csv = os.path.join(DATA_DIR, 'uploaded.csv')
    if not os.path.exists(csv):
        raise HTTPException(status_code=400, detail='No uploaded.csv found')
    train(csv, epochs=10)
    return {'message': 'training finished'}


@app.post('/predict')
def predict():
    csv = os.path.join(DATA_DIR, 'uploaded.csv')
    if not os.path.exists(csv):
        raise HTTPException(status_code=400, detail='No uploaded.csv found')
    df = pd.read_csv(csv)
    if 'electricity_w' not in df.columns:
        raise HTTPException(status_code=400, detail='CSV must contain electricity_w column')
    series = df['electricity_w'].fillna(method='ffill').astype(float).values
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=400, detail='No trained model found; call /train first')
    model = load_model(MODEL_PATH)
    pred = predict_from_series(model, series, window=24)
    return JSONResponse({'prediction': pred})


@app.get('/download-model')
def download_model():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail='model not found')
    return FileResponse(MODEL_PATH, filename='model.pth')
