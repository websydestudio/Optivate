"""
Phase 3 — Quality & Outcome Prediction
=======================================
Trains XGBoost regressors for Hardness, Dissolution_Rate, Friability.
Includes:
  - Ridge baseline for overfitting sanity check
  - 5-fold cross-validation reporting BOTH train AND test R²
  - SHAP TreeExplainer for per-prediction explainability
  - joblib model persistence

PRD constraint: Cross-validated R² > 0.85 on Hardness and Dissolution_Rate.
                Must report both train and test R² — not just headline number.
"""

import sqlite3
import pandas as pd
import numpy as np
import json
import os
import sys
import joblib
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import shap

DB_PATH   = os.path.join(os.path.dirname(__file__), '..', 'db', 'golden_signature.db')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# 8 process parameter inputs
FEATURES = [
    'granulation_time', 'binder_amount', 'drying_temp', 'drying_time',
    'compression_force', 'machine_speed', 'lubricant_conc', 'moisture_content'
]

# 3 quality targets
TARGETS = ['hardness', 'dissolution_rate', 'friability']


def get_connection():
    return sqlite3.connect(DB_PATH)


def load_training_data() -> pd.DataFrame:
    """Load historical batches with non-null quality outcomes."""
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM batches WHERE source='historical'", conn
    )
    conn.close()
    # Keep only rows with complete features + targets
    required = FEATURES + TARGETS
    df = df.dropna(subset=required)
    return df


# ---------------------------------------------------------------------------
# Cross-Validation
# ---------------------------------------------------------------------------

def cross_validate(model, X: np.ndarray, y: np.ndarray,
                   n_splits: int = 5, label: str = '') -> dict:
    """
    5-fold CV — returns mean train R² and mean test R².
    Reports honestly: both scores on each fold.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_r2s, test_r2s = [], []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        model.fit(X_tr, y_tr)
        train_r2s.append(r2_score(y_tr, model.predict(X_tr)))
        test_r2s.append(r2_score(y_te, model.predict(X_te)))

    result = {
        'mean_train_r2': float(np.mean(train_r2s)),
        'std_train_r2':  float(np.std(train_r2s)),
        'mean_test_r2':  float(np.mean(test_r2s)),
        'std_test_r2':   float(np.std(test_r2s)),
        'fold_train_r2': [round(v, 4) for v in train_r2s],
        'fold_test_r2':  [round(v, 4) for v in test_r2s],
    }

    gap = result['mean_train_r2'] - result['mean_test_r2']
    flag = '⚠ OVERFIT' if gap > 0.15 else '✓'
    print(f"    {label}: train={result['mean_train_r2']:.4f}±{result['std_train_r2']:.4f} | "
          f"test={result['mean_test_r2']:.4f}±{result['std_test_r2']:.4f}  {flag}")

    return result


# ---------------------------------------------------------------------------
# Train All Models
# ---------------------------------------------------------------------------

def train_models(df: pd.DataFrame) -> dict:
    """
    Train XGBoost + Ridge for each of the 3 targets.
    Returns cv_results dict and saves models to disk.
    """
    X = df[FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Save scaler
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'feature_scaler.joblib'))

    xgb_params = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
        eval_metric='rmse'
    )
    ridge_params = dict(alpha=1.0)

    all_results = {}

    print(f"\n  {'Target':<22} Model    Train R²              Test R²")
    print(f"  {'-'*70}")

    for target in TARGETS:
        y = df[target].values
        all_results[target] = {}

        # --- XGBoost ---
        xgb = XGBRegressor(**xgb_params)
        print(f"\n  {target}:")
        xgb_cv = cross_validate(xgb, X_scaled, y, label='XGBoost')
        # Final fit on full data
        xgb.fit(X_scaled, y)
        joblib.dump(xgb, os.path.join(MODEL_DIR, f'xgb_{target}.joblib'))
        all_results[target]['xgboost'] = xgb_cv

        # --- Ridge baseline ---
        ridge = Ridge(**ridge_params)
        ridge_cv = cross_validate(ridge, X_scaled, y, label='Ridge  ')
        ridge.fit(X_scaled, y)
        joblib.dump(ridge, os.path.join(MODEL_DIR, f'ridge_{target}.joblib'))
        all_results[target]['ridge'] = ridge_cv

        # Gap analysis
        gap_xgb   = xgb_cv['mean_train_r2']   - xgb_cv['mean_test_r2']
        gap_ridge  = ridge_cv['mean_train_r2'] - ridge_cv['mean_test_r2']
        print(f"    Train–Test gap: XGBoost={gap_xgb:.4f} | Ridge={gap_ridge:.4f}")

    # Save summary JSON for API /model-metrics endpoint
    summary = {
        'model_version': 'xgb_v1',
        'n_samples': len(df),
        'features': FEATURES,
        'targets': TARGETS,
        'cv_results': all_results,
        'trained_at': datetime.utcnow().isoformat()
    }
    with open(os.path.join(MODEL_DIR, 'model_metrics.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)

    return all_results


# ---------------------------------------------------------------------------
# SHAP Explainability
# ---------------------------------------------------------------------------

def explain_prediction(batch_params: dict, target: str = 'hardness') -> dict:
    """
    Generate SHAP explanation for a single prediction.
    Returns top-3 features with their SHAP values.
    """
    scaler  = joblib.load(os.path.join(MODEL_DIR, 'feature_scaler.joblib'))
    model   = joblib.load(os.path.join(MODEL_DIR, f'xgb_{target}.joblib'))

    x_raw   = np.array([[batch_params.get(f, 0.0) for f in FEATURES]])
    x_scaled = scaler.transform(x_raw)
    pred     = float(model.predict(x_scaled)[0])

    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(x_scaled)[0]

    pairs = sorted(zip(FEATURES, shap_vals), key=lambda p: abs(p[1]), reverse=True)
    top3  = [{'feature': f, 'shap_value': round(v, 4)} for f, v in pairs[:3]]

    return {
        'target': target,
        'predicted_value': round(pred, 4),
        'top_3_features': top3,
    }


def predict_all_targets(batch_params: dict) -> dict:
    """Run XGBoost prediction for all 3 quality targets."""
    scaler = joblib.load(os.path.join(MODEL_DIR, 'feature_scaler.joblib'))
    x_raw  = np.array([[batch_params.get(f, 0.0) for f in FEATURES]])
    x_s    = scaler.transform(x_raw)

    results = {}
    for target in TARGETS:
        model = joblib.load(os.path.join(MODEL_DIR, f'xgb_{target}.joblib'))
        results[target] = round(float(model.predict(x_s)[0]), 4)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_phase3() -> dict:
    print("\n[Phase 3] Loading training data…")
    df = load_training_data()
    print(f"  {len(df)} complete historical batch rows for training")

    print("\n[Phase 3] Training XGBoost + Ridge models with 5-fold CV…")
    cv_results = train_models(df)

    # PRD success criteria check
    print(f"\n[Phase 3] Checking PRD success criteria (test R² > 0.85):")
    for target in ['hardness', 'dissolution_rate']:
        test_r2 = cv_results[target]['xgboost']['mean_test_r2']
        status = '✓ PASS' if test_r2 >= 0.85 else '✗ FAIL (below 0.85 threshold)'
        print(f"  {target:<22}: test R²={test_r2:.4f}  {status}")

    # Demo: explain a sample batch (Golden Signature T048)
    print("\n[Phase 3] SHAP demo — explaining T048 (Golden Signature):")
    conn = get_connection()
    t048 = pd.read_sql_query(
        "SELECT * FROM batches WHERE batch_id='T048'", conn
    ).iloc[0]
    conn.close()

    params = {f: float(t048[f]) for f in FEATURES if pd.notna(t048.get(f))}
    for target in TARGETS:
        exp = explain_prediction(params, target)
        print(f"  {target}: pred={exp['predicted_value']} | "
              f"top feature: {exp['top_3_features'][0]['feature']} ({exp['top_3_features'][0]['shap_value']:+.4f})")

    print("\n  ✓ Phase 3 complete. Models saved to models/")
    return cv_results


if __name__ == '__main__':
    run_phase3()
