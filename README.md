Stock Prediction (LR + LSTM)
===========================

Lightweight Flask app demonstrating stock price prediction using a Linear Regression model and an LSTM.

Quickstart
----------
- Install dependencies: `pip install -r requirements.txt`
- Prepare data and scaler (example): `python preprocessing/preprocess.py`
- Run the backend: `python backend/app.py`

Usage
-----
- Frontend: open `frontend/index.html` in a browser (backend serves it at `/`).
- API endpoints:
	- `POST /predict/lr` JSON {"data": [..15 numbers..]}
	- `POST /predict/lstm` JSON {"data": [..15 numbers..]}

Files of interest
-----------------
- `backend/app.py` — Flask server and model loading.
- `preprocessing/preprocess.py` — example script that downloads data and saves `scaler.pkl`.
- `models/` — trained model files .
- `data/` — CSV, scaler, and result JSONs. Generated files like `data/lr_metrics.json` and `data/lstm_results.json` can be recreated by running the preprocessing/train steps.

Notes
-----
- The example fixtures in `data/` are kept for example purpose and smooth running.