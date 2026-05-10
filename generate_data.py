"""
generate_data.py
----------------
Generates synthetic but realistic EV dataset CSVs for the project.
Run once before training or launching the app.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

COUNTRIES = ["USA", "China", "Germany", "Norway", "UK", "France", "Netherlands", "India", "Japan", "South Korea"]
BRANDS    = ["Tesla", "BYD", "Volkswagen", "Hyundai", "Nissan", "BMW", "Rivian", "NIO", "Stellantis", "Renault"]

START = datetime(2018, 1, 1)
END   = datetime(2024, 6, 1)
dates = pd.date_range(START, END, freq="MS")

os.makedirs("data", exist_ok=True)

# ── ev_market_master.csv ─────────────────────────────────────────────────────
rows = []
for country in COUNTRIES:
    base = np.random.randint(500, 5000)
    growth = np.random.uniform(1.02, 1.06)
    for i, d in enumerate(dates):
        trend   = base * (growth ** i) * (1 + 0.15 * np.sin(2 * np.pi * i / 12))
        units   = max(0, int(trend + np.random.normal(0, trend * 0.08)))
        rows.append({
            "date":    d.strftime("%Y-%m-%d"),
            "country": country,
            "units_sold": units,
            "ev_penetration_pct": round(min(95, 0.5 + i * 0.12 + np.random.uniform(0, 1)), 2),
            "avg_battery_kwh":    round(55 + i * 0.15 + np.random.normal(0, 3), 1),
        })
master_df = pd.DataFrame(rows)
master_df.to_csv("data/ev_market_master.csv", index=False)
print(f"ev_market_master.csv  -> {len(master_df)} rows")

# ── ev_sales_brands.csv ──────────────────────────────────────────────────────
rows = []
for country in COUNTRIES:
    for brand in BRANDS:
        base   = np.random.randint(50, 1500)
        growth = np.random.uniform(1.01, 1.05)
        for i, d in enumerate(dates):
            trend = base * (growth ** i) * (1 + 0.12 * np.sin(2 * np.pi * i / 12))
            units = max(0, int(trend + np.random.normal(0, trend * 0.10)))
            rows.append({
                "date":       d.strftime("%Y-%m-%d"),
                "country":    country,
                "brand":      brand,
                "units_sold": units,
                "market_share_pct": round(np.random.uniform(0.5, 25), 2),
            })
brands_df = pd.DataFrame(rows)
brands_df.to_csv("data/ev_sales_brands.csv", index=False)
print(f"ev_sales_brands.csv   -> {len(brands_df)} rows")

# ── ev_trends_monthly.csv ────────────────────────────────────────────────────
rows = []
for i, d in enumerate(dates):
    rows.append({
        "date":               d.strftime("%Y-%m-%d"),
        "trend_electric_car": round(30 + i * 0.8 + np.random.normal(0, 4), 1),
        "trend_tesla":        round(40 + i * 0.6 + np.random.normal(0, 5), 1),
        "trend_byd":          round(10 + i * 1.1 + np.random.normal(0, 3), 1),
        "trend_ev_charging":  round(20 + i * 0.9 + np.random.normal(0, 3), 1),
    })
trends_df = pd.DataFrame(rows)
trends_df.to_csv("data/ev_trends_monthly.csv", index=False)
print(f"ev_trends_monthly.csv -> {len(trends_df)} rows")

# ── ev_charging_monthly.csv ──────────────────────────────────────────────────
rows = []
total = 5000
for i, d in enumerate(dates):
    new_chargers = int(500 + i * 80 + np.random.normal(0, 50))
    total += new_chargers
    for country in COUNTRIES:
        share = np.random.uniform(0.03, 0.25)
        rows.append({
            "date":                    d.strftime("%Y-%m-%d"),
            "country":                 country,
            "new_chargers":            int(new_chargers * share),
            "total_chargers_cumulative": int(total * share),
            "utilization_rate_pct":    round(np.random.uniform(30, 85), 1),
        })
charging_df = pd.DataFrame(rows)
charging_df.to_csv("data/ev_charging_monthly.csv", index=False)
print(f"ev_charging_monthly.csv -> {len(charging_df)} rows")

# ── fuel_prices_monthly.csv ──────────────────────────────────────────────────
rows = []
price_map = {
    "USA": 0.95, "China": 1.05, "Germany": 1.80, "Norway": 2.10,
    "UK": 1.75, "France": 1.70, "Netherlands": 1.85, "India": 0.85,
    "Japan": 1.45, "South Korea": 1.35,
}
for country, base_price in price_map.items():
    for i, d in enumerate(dates):
        shock = 0.4 if (i >= 24 and i <= 36) else 0
        price = base_price + shock + 0.005 * i + np.random.normal(0, 0.05)
        rows.append({
            "date":                    d.strftime("%Y-%m-%d"),
            "country":                 country,
            "gasoline_price_usd_per_liter": round(max(0.5, price), 3),
            "diesel_price_usd_per_liter":   round(max(0.5, price * 0.92), 3),
        })
fuel_df = pd.DataFrame(rows)
fuel_df.to_csv("data/fuel_prices_monthly.csv", index=False)
print(f"fuel_prices_monthly.csv -> {len(fuel_df)} rows")

print("\nAll datasets generated in ./data/")
