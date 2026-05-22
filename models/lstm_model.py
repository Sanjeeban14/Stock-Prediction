import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import matplotlib.pyplot as plt
import os
import json

# Config
SEQ_LEN = 15
BATCH_SIZE = 64
HIDDEN_SIZE = 96
NUM_EPOCHS = 100
LR = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load data + scaler
scaled_data = np.load("../data/scaled_data.npy")

# IMPORTANT: load the ORIGINAL scaler
scaler = joblib.load("../data/scaler.pkl")  # <-- you must save this when scaling raw data

# Create sequences
X, y = [], []
for i in range(len(scaled_data) - SEQ_LEN):
    X.append(scaled_data[i : i + SEQ_LEN])
    y.append(scaled_data[i + SEQ_LEN])

X = np.array(X)
y = np.array(y)

# Train / Val / Test split
n_total = len(X)
train_end = int(0.7 * n_total)
val_end   = int(0.85 * n_total)

X_train, y_train = X[:train_end], y[:train_end]
X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
X_test,  y_test  = X[val_end:], y[val_end:]

# Torch datasets + loaders
train_ds = TensorDataset(
    torch.from_numpy(X_train).float(),
    torch.from_numpy(y_train).float()
)
val_ds = TensorDataset(
    torch.from_numpy(X_val).float(),
    torch.from_numpy(y_val).float()
)
test_ds = TensorDataset(
    torch.from_numpy(X_test).float(),
    torch.from_numpy(y_test).float()
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]   # last timestep
        out = self.fc(out)
        return out

model = LSTMModel(input_size=1, hidden_size=HIDDEN_SIZE).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

# Training + Validation
best_val_loss = float("inf")

for epoch in range(NUM_EPOCHS):
    # ---- Train ----
    model.train()
    train_losses = []

    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)

        preds = model(xb)
        loss = loss_fn(preds, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    # ---- Validation ----
    model.eval()
    val_losses = []

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            preds = model(xb)
            loss = loss_fn(preds, yb)
            val_losses.append(loss.item())

    train_loss = np.mean(train_losses)
    val_loss   = np.mean(val_losses)

    print(f"Epoch {epoch:03d} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

    # ---- Save best model ----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_lstm_model.pth")
        print("✅ Saved best model")

# Testing
model.load_state_dict(torch.load("best_lstm_model.pth"))
model.eval()

all_preds = []
all_real  = []

with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)

        preds = model(xb).cpu().numpy()
        all_preds.append(preds)
        all_real.append(yb.numpy())

pred = np.vstack(all_preds)
real = np.vstack(all_real)

# Inverse scaling (CORRECT)
pred_inv = scaler.inverse_transform(pred)
real_inv = scaler.inverse_transform(real)


# Metrics
mse = mean_squared_error(real_inv, pred_inv)
mae = mean_absolute_error(real_inv, pred_inv)
rmse = np.sqrt(mse)

lstm_json = { 
    "predicted": pred_inv.flatten().tolist(),
    "actual": real_inv.flatten().tolist(),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "MAE": float(mae)
}

# Make sure data folder exists
os.makedirs("../data", exist_ok=True)

json_path = "../data/lstm_results.json"

with open(json_path, "w") as f:
    json.dump(lstm_json, f, indent=4)

print(f"✅ LSTM results saved to {json_path}")

# Plot
plt.figure(figsize=(10,5))
plt.plot(real_inv.squeeze(), label="Real")
plt.plot(pred_inv.squeeze(), label="Predicted")
plt.legend()
plt.title("Stock Price Prediction (LSTM - PyTorch)")
plt.show()
