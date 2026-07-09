"""
ingestion/drift_detector.py
-----------------------------
Data Drift Detection Engine.
Compares incoming batch data distributions against the original training
data distributions using Population Stability Index (PSI).
Alerts when model retraining may be needed.
"""

import os
import pickle
import numpy as np
import pandas as pd


MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "saved")


def _calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Calculate Population Stability Index (PSI) between two distributions.
    PSI < 0.1  => No significant drift
    PSI 0.1-0.25 => Moderate drift (monitor)
    PSI > 0.25 => Significant drift (retrain recommended)
    """
    # Create bins from expected distribution
    breakpoints = np.linspace(
        min(np.min(expected), np.min(actual)),
        max(np.max(expected), np.max(actual)),
        bins + 1,
    )

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    # Avoid division by zero with small epsilon
    eps = 1e-6
    expected_pct = (expected_counts + eps) / (expected_counts.sum() + eps * bins)
    actual_pct = (actual_counts + eps) / (actual_counts.sum() + eps * bins)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def save_training_distributions(df: pd.DataFrame, model_type: str):
    """
    Save the mean, std, and raw distribution statistics of the training data.
    Call this at the end of each training script.

    Args:
        df: The training DataFrame (numeric features only).
        model_type: 'churn', 'credit', or 'fraud'.
    """
    stats = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        col_data = df[col].dropna().values
        if len(col_data) == 0:
            continue
        stats[col] = {
            "mean": float(np.mean(col_data)),
            "std": float(np.std(col_data)),
            "min": float(np.min(col_data)),
            "max": float(np.max(col_data)),
            "median": float(np.median(col_data)),
            "sample": col_data[:5000].tolist(),  # Store sample for PSI
        }

    save_path = os.path.join(MODEL_DIR, f"{model_type}_training_distributions.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(stats, f)


def detect_drift(df_new: pd.DataFrame, model_type: str) -> dict:
    """
    Compare incoming batch data against saved training distributions.

    Args:
        df_new: The new incoming DataFrame (after mapping, before scaling).
        model_type: 'churn', 'credit', or 'fraud'.

    Returns:
        dict with:
          - overall_drift: 'none' | 'moderate' | 'significant'
          - overall_psi: float (average PSI across all features)
          - feature_drift: {col: {'psi': float, 'status': str, 'train_mean': float, 'new_mean': float}}
          - drifted_features: list of features with significant drift
          - message: human-readable summary
    """
    dist_path = os.path.join(MODEL_DIR, f"{model_type}_training_distributions.pkl")

    if not os.path.exists(dist_path):
        return {
            "overall_drift": "unknown",
            "overall_psi": 0.0,
            "feature_drift": {},
            "drifted_features": [],
            "message": "Training distributions not found. Run training scripts to enable drift detection.",
        }

    with open(dist_path, "rb") as f:
        train_stats = pickle.load(f)

    feature_drift = {}
    psi_values = []

    for col, stats in train_stats.items():
        if col not in df_new.columns:
            continue

        new_data = df_new[col].dropna().values
        if len(new_data) < 2:
            continue

        # Only compare numeric data
        try:
            new_data = new_data.astype(float)
        except (ValueError, TypeError):
            continue

        train_sample = np.array(stats["sample"])

        psi = _calculate_psi(train_sample, new_data)
        psi_values.append(psi)

        if psi > 0.25:
            status = "significant"
        elif psi > 0.1:
            status = "moderate"
        else:
            status = "stable"

        feature_drift[col] = {
            "psi": round(psi, 4),
            "status": status,
            "train_mean": round(stats["mean"], 4),
            "new_mean": round(float(np.mean(new_data)), 4),
            "train_std": round(stats["std"], 4),
            "new_std": round(float(np.std(new_data)), 4),
        }

    if not psi_values:
        return {
            "overall_drift": "unknown",
            "overall_psi": 0.0,
            "feature_drift": {},
            "drifted_features": [],
            "message": "No comparable features found for drift analysis.",
        }

    avg_psi = float(np.mean(psi_values))
    drifted = [col for col, info in feature_drift.items() if info["status"] == "significant"]
    moderate = [col for col, info in feature_drift.items() if info["status"] == "moderate"]

    if avg_psi > 0.25 or len(drifted) >= 3:
        overall = "significant"
        msg = (
            f"🚨 SIGNIFICANT DATA DRIFT DETECTED (Avg PSI: {avg_psi:.3f}). "
            f"{len(drifted)} feature(s) have drifted significantly: {', '.join(drifted[:5])}. "
            f"Model retraining is strongly recommended to maintain prediction accuracy."
        )
    elif avg_psi > 0.1 or len(drifted) >= 1:
        overall = "moderate"
        msg = (
            f"⚠️ Moderate data drift detected (Avg PSI: {avg_psi:.3f}). "
            f"{len(drifted)} significant + {len(moderate)} moderate drift features found. "
            f"Monitor prediction accuracy and consider retraining if performance degrades."
        )
    else:
        overall = "none"
        msg = (
            f"✅ No significant data drift detected (Avg PSI: {avg_psi:.3f}). "
            f"Incoming data distribution is consistent with training data."
        )

    return {
        "overall_drift": overall,
        "overall_psi": round(avg_psi, 4),
        "feature_drift": feature_drift,
        "drifted_features": drifted,
        "moderate_features": moderate,
        "message": msg,
    }
