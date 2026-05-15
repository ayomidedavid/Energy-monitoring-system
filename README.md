# Smart Energy Monitoring Dashboard

A professional, real-time energy monitoring dashboard powered by a deep learning LSTM model to forecast electricity, gas, and water consumption.

## Features

- **Real-time Monitoring & Playback:** Seamlessly scrolling charts (via Chart.js) that display live or historical data with actual vs. predicted values plotted simultaneously.
- **Deep Learning Forecasts:** Utilizes a PyTorch LSTM model trained on the AMPds dataset to provide highly accurate energy consumption projections.
- **Single Page Application (SPA):** Fluid, modern UI featuring a Dashboard overview, AI Analytics insights page, and a Data Management upload interface.
- **Premium Aesthetics:** Fully responsive design with glassmorphism elements, custom smooth gradients, and a built-in Light/Dark mode toggle.

## Architecture

- **Backend:** Flask (`flask_app.py`) providing a REST API and serving the dashboard.
- **Frontend:** Vanilla HTML/CSS/JS, utilizing CSS variables for theme management and Chart.js for real-time visualization.
- **Machine Learning:** PyTorch (`app/model.py`), with the training pipeline managed inside Jupyter Notebooks (`notebooks/model_notebook.ipynb`). 

## Quick Start (Windows)

1. **Activate the virtual environment & install dependencies:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. **Run the Flask application:**

```powershell
python flask_app.py
```

3. **View the Dashboard:**
Open your browser and navigate to [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Usage

- **Demo Mode:** When starting the app without uploading any data, the dashboard will automatically run a real-time simulation using a generated sine wave with noise.
- **Data Upload:** Navigate to the **Upload Data** tab to upload your own energy dataset (e.g., `merged_ampds.csv`). The application will process the CSV, extract the most recent 48-hour window, and begin the live playback against the LSTM model's predictions.

## Notes
- Ensure your CSV file contains `timestamp` and `electricity_w` columns for the pipeline to map the data correctly.
- The pre-trained model and scaler are located in `app/model_full.pth` and `app/scaler.joblib`.
