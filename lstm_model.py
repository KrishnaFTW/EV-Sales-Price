"""
lstm_model.py
-------------
Builds, trains, evaluates, and saves an LSTM model for EV sales
time-series forecasting.

Run:  python lstm_model.py
"""

import os, warnings
import numpy  as np
import pandas as pd
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
from tensorflow.keras.models    import Sequential, load_model
from tensorflow.keras.layers    import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing      import MinMaxScaler

from utils import (
    load_all_data, preprocess, compute_metrics,
    create_sequences, FEATURE_COLS, TARGET_COL,
    MODEL_DIR, OUTPUT_DIR, save_artifact
)

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

LOOK_BACK  = 12    # months of history the LSTM sees
BATCH_SIZE = 64
EPOCHS     = 80


# ── 1. Data prep ─────────────────────────────────────────────────────────────
print("[INFO] Loading data...")
raw = load_all_data()
df, _, _ = preprocess(raw)

# Aggregate to global monthly total for the LSTM
monthly = (
    df.groupby("date")[TARGET_COL].sum()
      .reset_index().sort_values("date")
)

# Also include macro features aggregated monthly
macro_cols = [
    "gasoline_price_usd_per_liter",
    "trend_electric_car", "trend_tesla", "trend_byd",
    "trend_ev_charging", "total_chargers_cumulative",
]
macro = df.groupby("date")[macro_cols].mean().reset_index()
monthly = monthly.merge(macro, on="date", how="left").ffill()

all_cols = [TARGET_COL] + macro_cols
values   = monthly[all_cols].values.astype(float)

# Scale
scaler   = MinMaxScaler()
scaled   = scaler.fit_transform(values)
save_artifact(scaler, "lstm_scaler.pkl")

# Sequences
X_seq, y_seq = create_sequences(scaled, scaled[:, 0], look_back=LOOK_BACK)

split   = int(len(X_seq) * 0.8)
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

print(f"   LSTM Train: {X_train.shape}  |  Test: {X_test.shape}")


# ── 2. Model architecture ────────────────────────────────────────────────────
def build_lstm(input_shape: tuple) -> tf.keras.Model:
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.2),
        LSTM(64, return_sequences=True),
        BatchNormalization(),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.1),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="huber", metrics=["mae"])
    return model


# ── 3. Train ─────────────────────────────────────────────────────────────────
print("\n[INFO] Training LSTM...")
model = build_lstm((LOOK_BACK, X_train.shape[2]))
model.summary()

ckpt_path = os.path.join(MODEL_DIR, "lstm_best.h5")
callbacks = [
    EarlyStopping(patience=12, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(patience=5, factor=0.5, verbose=1),
    ModelCheckpoint(ckpt_path, save_best_only=True, verbose=0),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    callbacks=callbacks, verbose=1,
)

# Save final model
model.save(os.path.join(MODEL_DIR, "lstm_model.h5"))


# ── 4. Evaluate ──────────────────────────────────────────────────────────────
y_pred_scaled = model.predict(X_test, verbose=0).flatten()

# Inverse-transform predictions (only first column = units_sold)
def inverse_target(scaled_vals: np.ndarray) -> np.ndarray:
    dummy = np.zeros((len(scaled_vals), len(all_cols)))
    dummy[:, 0] = scaled_vals
    return scaler.inverse_transform(dummy)[:, 0]

y_pred_real = inverse_target(y_pred_scaled)
y_test_real = inverse_target(y_test)

metrics = compute_metrics(y_test_real, y_pred_real)
print("\n[INFO] LSTM Test Metrics:")
for k, v in metrics.items():
    print(f"   {k}: {v}")

# Persist metrics
import json
lstm_metrics_path = os.path.join(OUTPUT_DIR, "lstm_metrics.json")
with open(lstm_metrics_path, "w", encoding="utf-8") as f:
    json.dump({"LSTM": metrics}, f, indent=2)


# ── 5. Training curves ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["loss"],     label="Train Loss")
axes[0].plot(history.history["val_loss"], label="Val Loss")
axes[0].set_title("Loss (Huber)"); axes[0].legend()
axes[1].plot(history.history["mae"],     label="Train MAE")
axes[1].plot(history.history["val_mae"], label="Val MAE")
axes[1].set_title("MAE"); axes[1].legend()
plt.tight_layout()
curve_path = os.path.join(OUTPUT_DIR, "lstm_training_curves.png")
plt.savefig(curve_path, dpi=120, bbox_inches="tight")
plt.close()
print(f"[INFO] Training curves saved -> {curve_path}")


# ── 6. Forecast next 12 months ───────────────────────────────────────────────
print("\n[INFO] Forecasting next 12 months...")
last_seq   = scaled[-LOOK_BACK:].copy()
forecasted = []
current    = last_seq.copy()

for _ in range(12):
    inp      = current.reshape(1, LOOK_BACK, -1)
    pred_val = model.predict(inp, verbose=0)[0, 0]
    forecasted.append(pred_val)
    # Shift window
    new_row         = current[-1].copy()
    new_row[0]      = pred_val
    current         = np.vstack([current[1:], new_row])

forecast_real = inverse_target(np.array(forecasted))
last_date     = monthly["date"].max()
future_dates  = pd.date_range(last_date + pd.DateOffset(months=1), periods=12, freq="MS")

forecast_df = pd.DataFrame({"date": future_dates, "lstm_forecast": forecast_real})
fc_path     = os.path.join(OUTPUT_DIR, "lstm_forecast.csv")
forecast_df.to_csv(fc_path, index=False)
print(f"[INFO] LSTM forecast saved -> {fc_path}")
print(forecast_df.to_string(index=False))

print("\n[DONE] LSTM training complete!")
