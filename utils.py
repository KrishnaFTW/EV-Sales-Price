"""
utils.py
--------
Shared helpers: data loading, preprocessing, feature engineering, metrics.
"""

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR    = "data"
MODEL_DIR   = "models"
OUTPUT_DIR  = "outputs"

for d in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)


# ── 1. Data Loading ──────────────────────────────────────────────────────────

def load_all_data() -> pd.DataFrame:
    """
    Load all five CSV files, merge them into one master DataFrame,
    and return a clean, feature-rich frame ready for modelling.
    """
    # --- Load raw files -------------------------------------------------------
    master   = pd.read_csv(f"{DATA_DIR}/ev_market_master.csv",   parse_dates=["date"])
    brands   = pd.read_csv(f"{DATA_DIR}/ev_sales_brands.csv",    parse_dates=["date"])
    trends   = pd.read_csv(f"{DATA_DIR}/ev_trends_monthly.csv",  parse_dates=["date"])
    charging = pd.read_csv(f"{DATA_DIR}/ev_charging_monthly.csv",parse_dates=["date"])
    fuel     = pd.read_csv(f"{DATA_DIR}/fuel_prices_monthly.csv",parse_dates=["date"])

    # --- Merge ----------------------------------------------------------------
    # Start from brands (has country + brand granularity)
    df = brands.merge(fuel,     on=["date", "country"], how="left")
    df = df.merge(trends,       on="date",               how="left")
    df = df.merge(
        charging[["date","country","total_chargers_cumulative"]],
        on=["date","country"], how="left"
    )

    return df


# ── 2. Preprocessing ─────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
    """
    Clean, encode, and engineer features.
    Returns (processed_df, country_encoder, brand_encoder).
    """
    df = df.copy()

    # --- Date parts -----------------------------------------------------------
    df["year"]    = df["date"].dt.year
    df["month"]   = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    # --- Fill missing values --------------------------------------------------
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # --- Label encode categoricals -------------------------------------------
    le_country = LabelEncoder()
    le_brand   = LabelEncoder()
    df["country_enc"] = le_country.fit_transform(df["country"].astype(str))
    df["brand_enc"]   = le_brand.fit_transform(df["brand"].astype(str))

    # --- Lag features (per country+brand group) -------------------------------
    df = df.sort_values(["country", "brand", "date"])
    grp = df.groupby(["country", "brand"])["units_sold"]
    df["units_sold_lag1"]  = grp.shift(1)
    df["units_sold_lag3"]  = grp.shift(3)
    df["units_sold_lag12"] = grp.shift(12)

    # --- Rolling averages -----------------------------------------------------
    df["rolling_mean_3"]  = grp.transform(lambda x: x.shift(1).rolling(3).mean())
    df["rolling_mean_6"]  = grp.transform(lambda x: x.shift(1).rolling(6).mean())
    df["rolling_mean_12"] = grp.transform(lambda x: x.shift(1).rolling(12).mean())
    df["rolling_std_3"]   = grp.transform(lambda x: x.shift(1).rolling(3).std())

    # --- Cyclical month encoding (avoids ordinality issue) --------------------
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # --- Drop rows with NaN lags (first year per group) ----------------------
    df = df.dropna(subset=["units_sold_lag12", "rolling_mean_12"]).reset_index(drop=True)

    return df, le_country, le_brand


# ── 3. Feature Lists ─────────────────────────────────────────────────────────

FEATURE_COLS = [
    "country_enc", "brand_enc",
    "gasoline_price_usd_per_liter",
    "trend_electric_car", "trend_tesla", "trend_byd", "trend_ev_charging",
    "total_chargers_cumulative",
    "units_sold_lag1", "units_sold_lag3", "units_sold_lag12",
    "rolling_mean_3", "rolling_mean_6", "rolling_mean_12", "rolling_std_3",
    "year", "month", "quarter",
    "month_sin", "month_cos",
]

TARGET_COL = "units_sold"


# ── 4. Metrics ───────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return RMSE, MAE, R², MAPE."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    # avoid div-by-zero in MAPE
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"RMSE": round(rmse, 2), "MAE": round(mae, 2),
            "R2": round(r2, 4),    "MAPE": round(mape, 2)}


# ── 5. LSTM helpers ──────────────────────────────────────────────────────────

def create_sequences(data: np.ndarray, target: np.ndarray,
                     look_back: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window over `data` and pair with `target`."""
    X, y = [], []
    for i in range(look_back, len(data)):
        X.append(data[i - look_back:i])
        y.append(target[i])
    return np.array(X), np.array(y)


def get_scaler(df: pd.DataFrame, cols: list) -> tuple[MinMaxScaler, np.ndarray]:
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[cols].values)
    return scaler, scaled


# ── 6. Persistence helpers ───────────────────────────────────────────────────

def save_artifact(obj, name: str):
    path = os.path.join(MODEL_DIR, name)
    joblib.dump(obj, path)
    return path


def load_artifact(name: str):
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)


# ── 7. Forecast helper ───────────────────────────────────────────────────────

def build_future_frame(df: pd.DataFrame, country: str, brand: str,
                       months: int = 12) -> pd.DataFrame:
    """
    Extrapolate the last known row forward by `months` months,
    carrying the most recent feature values forward.
    """
    last = df[(df["country"] == country) & (df["brand"] == brand)].sort_values("date").iloc[-1].copy()
    rows = []
    prev_units = last["units_sold"]
    for m in range(1, months + 1):
        future_date = last["date"] + pd.DateOffset(months=m)
        row = last.copy()
        row["date"]    = future_date
        row["year"]    = future_date.year
        row["month"]   = future_date.month
        row["quarter"] = future_date.quarter
        row["month_sin"] = np.sin(2 * np.pi * row["month"] / 12)
        row["month_cos"] = np.cos(2 * np.pi * row["month"] / 12)
        # Simple carry-forward for lags
        row["units_sold_lag1"] = prev_units
        prev_units = prev_units * 1.02  # slight growth assumption
        rows.append(row)
    return pd.DataFrame(rows)
