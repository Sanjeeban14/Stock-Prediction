import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import json

SEQ_LEN = 15

data = np.load("../data/scaled_data.npy")

# -------------------------
# Create lag features
# -------------------------
X, y = [], []
for i in range(len(data) - SEQ_LEN):
    window = data[i:i+SEQ_LEN].reshape(-1)
    X.append(window)
    y.append(data[i+SEQ_LEN])

X = np.array(X)
y = np.array(y)

# -------------------------
# Train/Val/Test split (MATCH LSTM)
# -------------------------
n_total = len(y)
train_end = int(0.7 * n_total)
val_end   = int(0.85 * n_total)

X_train, y_train = X[:train_end], y[:train_end]
X_test,  y_test  = X[val_end:],  y[val_end:]

# -------------------------
# Train Linear Regression
# -------------------------
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# -------------------------
# Inverse transform BEFORE metrics
# -------------------------
scaler = joblib.load("../data/scaler.pkl")

pred_actual = scaler.inverse_transform(predictions.reshape(-1,1)).flatten()
y_actual    = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()

# -------------------------
# Metrics on REAL prices
# -------------------------
mse  = mean_squared_error(y_actual, pred_actual)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_actual, pred_actual)

print("LR RMSE:", rmse)
print("LR MAE:", mae)

# -------------------------
# Save model + JSON
# -------------------------
joblib.dump(model, "../models/linear_regression.pkl")

lr_json = {
    "model": "Linear Regression (Lag Features)",
    "actual": y_actual.tolist(),
    "predicted": pred_actual.tolist(),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "MAE": float(mae)
}

with open("../data/lr_metrics.json", "w") as f:
    json.dump(lr_json, f, indent=4)

print("✅ Saved improved LR model and metrics")
