"""
models/train_credit_risk.py
----------------------------
Trains a LightGBM credit default classifier on the UCI Credit Default dataset.
Saves: model, scaler pipeline, feature names, and training defaults to models/saved/
"""

import sys, os
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
import lightgbm as lgb


SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(SAVE_DIR, exist_ok=True)

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", "credit_default.csv")


def train():
    print("=" * 60)
    print("  TRAINING: Credit Default Risk Model (LightGBM)")
    print("=" * 60)

    # ── Load ──
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns")

    # ── Preprocess ──
    target_col = "default.payment.next.month"
    if target_col not in df.columns:
        # Try alternative name
        for alt in ["default", "DEFAULT", "default_payment"]:
            if alt in df.columns:
                target_col = alt
                break

    # Drop ID
    df = df.drop(columns=["ID"], errors="ignore")

    # Features & Target
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Ensure numeric
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    # Save training defaults
    training_defaults = X.median().to_dict()

    # ── Scale ──
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    # ── SMOTE ──
    print(f"  Class distribution before SMOTE: {dict(y.value_counts())}")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
    print(f"  Class distribution after SMOTE:  {{0: {(y_resampled==0).sum()}, 1: {(y_resampled==1).sum()}}}")

    # ── Train/Test Split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
    )

    # ── Train LightGBM ──
    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    # ── Evaluate ──
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, y_proba)

    print(f"\n  ROC-AUC: {roc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))

    # ── Save Artifacts ──
    with open(os.path.join(SAVE_DIR, "credit_model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(SAVE_DIR, "credit_pipeline.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(SAVE_DIR, "credit_features.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)
    with open(os.path.join(SAVE_DIR, "credit_training_defaults.pkl"), "wb") as f:
        pickle.dump(training_defaults, f)

    # ── Save training distributions for drift detection ──
    try:
        from ingestion.drift_detector import save_training_distributions
        X_train_df = pd.DataFrame(X_train, columns=feature_cols) if not isinstance(X_train, pd.DataFrame) else X_train
        save_training_distributions(X_train_df, "credit")
        print("  [OK] Training distributions saved for drift detection")
    except Exception as e:
        print(f"  [WARN] Could not save distributions: {e}")

    print(f"\n  [OK] All credit risk artifacts saved to {SAVE_DIR}")
    print("=" * 60)
    return roc


if __name__ == "__main__":
    train()
