import yfinance as yf
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import joblib

df = yf.download("AAPL", start="2025-01-01", end="2026-02-11")

if df.empty:
    raise ValueError("No data downloaded! Check date range or ticker.")

df.to_csv("../data/stock_data.csv")

data = df[['Close']].values

scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

np.save("../data/scaled_data.npy", scaled)
joblib.dump(scaler, "../data/scaler.pkl")

print("Data saved. Shape:", scaled.shape)
