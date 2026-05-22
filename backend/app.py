from flask import Flask, request, jsonify, send_from_directory, render_template
import numpy as np
import torch
import torch.nn as nn
import joblib
import json
import pandas as pd
import os
from flask_cors import CORS

# Path setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

app = Flask(__name__, static_folder=FRONTEND_DIR, template_folder=FRONTEND_DIR)
CORS(app)

# Loading scaler & models
scaler = joblib.load(os.path.join(DATA_DIR, "scaler.pkl"))
lr_model = joblib.load(os.path.join(MODELS_DIR, "linear_regression.pkl"))

# LSTM model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

lstm_model = LSTMModel(1, 96)
lstm_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "best_lstm_model.pth")))
lstm_model.eval()

# Loading dataset
df = pd.read_csv(os.path.join(DATA_DIR, "stock_data.csv"))

print("Detected columns:", df.columns.tolist())

# Renaming columns manually based on known finance format
# Common order: Date, Close, High, Low, Open, Volume
df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]

# Converting to proper types
df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

# Droping bad rows
df = df.dropna(subset=["Close"])

recent_values = df["Close"].tail(15).tolist()
recent_dates  = df["Date"].tail(15).astype(str).tolist()

# Loading metrics + predictions
with open(os.path.join(DATA_DIR, "lr_metrics.json")) as f:
    lr_metrics = json.load(f)

with open(os.path.join(DATA_DIR, "lstm_results.json")) as f:
    lstm_metrics = json.load(f)

# Routes

@app.route('/')
@app.route('/index')
def index():
    return render_template(
        "index.html",
        recent_values=json.dumps(recent_values),
        recent_dates=json.dumps(recent_dates),
        lr_metrics=json.dumps({
            "MSE": lr_metrics["MSE"],
            "RMSE": lr_metrics["RMSE"],
            "MAE": lr_metrics["MAE"],
            "actual": lr_metrics.get("actual", []),
            "predicted": lr_metrics.get("predicted", [])
        }),
        lstm_metrics=json.dumps({
            "MSE": lstm_metrics["MSE"],
            "RMSE": lstm_metrics["RMSE"],
            "MAE": lstm_metrics["MAE"],
            "actual": lstm_metrics.get("actual", []),
            "predicted": lstm_metrics.get("predicted", [])
        })
    )

# API Endpoints
@app.route('/predict/lr', methods=['POST'])
def predict_lr():
    data = np.array(request.json['data']).reshape(-1, 1)
    scaled_data = scaler.transform(data)
    scaled_pred = lr_model.predict(scaled_data.reshape(1, -1))
    pred = scaler.inverse_transform(scaled_pred.reshape(-1, 1))
    return jsonify({"prediction": float(pred[0][0])})

@app.route('/predict/lstm', methods=['POST'])
def predict_lstm():
    data = np.array(request.json['data']).reshape(-1, 1)
    x_scaled = scaler.transform(data).reshape(1, 15, 1)
    x = torch.from_numpy(x_scaled).float()

    with torch.no_grad():
        pred_scaled = lstm_model(x).numpy()

    pred = scaler.inverse_transform(pred_scaled)
    return jsonify({"prediction": float(pred[0][0])})

if __name__ == "__main__":
    app.run(debug=True)
