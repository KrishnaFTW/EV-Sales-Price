"""
train_model.py
--------------
Trains Linear Regression, Random Forest, XGBoost, and LightGBM models,
evaluates them, saves artifacts, computes SHAP values, and exports
predictions CSV.

Run:  python train_model.py
"""

import os, warnings, json
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split
import xgboost  as xgb
import lightgbm as lgb

from utils import (
    load_all_data, preprocess, compute_metrics,
    FEATURE_COLS, TARGET_COL, MODEL_DIR, OUTPUT_DIR, save_artifact
)

warnings.filterwarnings("ignore")


# ── 1. Load & preprocess ─────────────────────────────────────────────────────
print("[INFO] Loading data...")
raw = load_all_data()
df, le_country, le_brand = preprocess(raw)
save_artifact(le_country, "le_country.pkl")
save_artifact(le_brand,   "le_brand.pkl")

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)
print(f"   Train: {len(X_train):,}  |  Test: {len(X_test):,}")


# ── 2. Model definitions ─────────────────────────────────────────────────────
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, max_depth=12, n_jobs=-1, random_state=42),
    "XGBoost": xgb.XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective="reg:squarederror", random_state=42, n_jobs=-1),
    "LightGBM": lgb.LGBMRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1),
}


# ── 3. Train, evaluate, save ─────────────────────────────────────────────────
all_metrics    = {}
all_predictions = {}

print("\n[INFO] Training models...")
for name, model in models.items():
    print(f"   - {name}...", end=" ", flush=True)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    preds = np.clip(preds, 0, None)          # no negative sales
    metrics = compute_metrics(y_test, preds)
    all_metrics[name]     = metrics
    all_predictions[name] = preds
    save_artifact(model, f"{name}.pkl")
    print(f"RMSE={metrics['RMSE']:,.0f}  R2={metrics['R2']:.4f}")

# Best model by RMSE
best_name = min(all_metrics, key=lambda k: all_metrics[k]["RMSE"])
print(f"\n[INFO] Best model: {best_name}")


# ── 4. Hybrid ensemble (XGBoost + best non-XGB) ──────────────────────────────
xgb_pred = all_predictions["XGBoost"]
rf_pred  = all_predictions["RandomForest"]
hybrid   = 0.6 * xgb_pred + 0.4 * rf_pred
hybrid_metrics = compute_metrics(y_test, hybrid)
all_metrics["Hybrid_XGB_RF"] = hybrid_metrics
all_predictions["Hybrid_XGB_RF"] = hybrid
print(f"   Hybrid RMSE={hybrid_metrics['RMSE']:,.0f}  R2={hybrid_metrics['R2']:.4f}")


# ── 5. Save metrics JSON ─────────────────────────────────────────────────────
metrics_path = os.path.join(OUTPUT_DIR, "model_metrics.json")
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(all_metrics, f, indent=2)
print(f"\n[INFO] Metrics saved -> {metrics_path}")


# ── 6. Predictions CSV ───────────────────────────────────────────────────────
pred_df = pd.DataFrame({
    "y_true":            y_test,
    "pred_XGBoost":      all_predictions["XGBoost"],
    "pred_LightGBM":     all_predictions["LightGBM"],
    "pred_RandomForest": all_predictions["RandomForest"],
    "pred_Hybrid":       all_predictions["Hybrid_XGB_RF"],
})
pred_path = os.path.join(OUTPUT_DIR, "predictions.csv")
pred_df.to_csv(pred_path, index=False)
print(f"[INFO] Predictions saved -> {pred_path}")


# ── 7. SHAP for XGBoost ──────────────────────────────────────────────────────
print("\n[INFO] Computing SHAP values for XGBoost...")
xgb_model   = joblib.load(os.path.join(MODEL_DIR, "XGBoost.pkl"))
explainer   = shap.TreeExplainer(xgb_model)
shap_sample = X_test[:500]                  # cap for speed
shap_values = explainer.shap_values(shap_sample)

# Save SHAP summary plot
fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(shap_values, shap_sample,
                  feature_names=FEATURE_COLS, show=False)
plt.tight_layout()
shap_plot_path = os.path.join(OUTPUT_DIR, "shap_summary.png")
plt.savefig(shap_plot_path, dpi=120, bbox_inches="tight")
plt.close()
print(f"[INFO] SHAP plot saved -> {shap_plot_path}")

# Save SHAP values as CSV
shap_df = pd.DataFrame(shap_values, columns=FEATURE_COLS)
shap_csv = os.path.join(OUTPUT_DIR, "shap_values.csv")
shap_df.to_csv(shap_csv, index=False)

# Save mean absolute SHAP importance
importance_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "importance": np.abs(shap_values).mean(axis=0),
}).sort_values("importance", ascending=False)
imp_path = os.path.join(OUTPUT_DIR, "feature_importance.csv")
importance_df.to_csv(imp_path, index=False)
print(f"[INFO] Feature importance -> {imp_path}")


# ── 8. Save feature column list ──────────────────────────────────────────────
save_artifact(FEATURE_COLS, "feature_cols.pkl")

print("\n[DONE] Training complete!\n")
print("  Run -> streamlit run app.py   to launch the dashboard.")
