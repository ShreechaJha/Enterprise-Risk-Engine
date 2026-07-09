"""
models/train_autoencoder.py
----------------------------
Trains a PyTorch Autoencoder for anomaly-based fraud detection
on the European Credit Card Fraud dataset.
Saves: model, scaler, threshold, feature names, and training defaults.
"""

import sys, os
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(SAVE_DIR, exist_ok=True)

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", "creditcard_fraud.csv")


class FraudAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 20),
            nn.ReLU(),
            nn.Linear(20, 14),
            nn.ReLU(),
            nn.Linear(14, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 14),
            nn.ReLU(),
            nn.Linear(14, 20),
            nn.ReLU(),
            nn.Linear(20, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def train():
    print("=" * 60)
    print("  TRAINING: Fraud Detection Autoencoder (PyTorch)")
    print("=" * 60)

    # ── Load ──
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns")
    print(f"  Fraud cases: {(df['Class']==1).sum():,} ({(df['Class']==1).mean():.4%})")

    # ── Features ──
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].copy()
    y = df["Class"].copy()

    # Save training defaults
    training_defaults = X.median().to_dict()

    # ── Scale ──
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Split: Train ONLY on legitimate transactions ──
    normal_mask = (y == 0)
    X_normal = X_scaled[normal_mask]
    X_fraud = X_scaled[~normal_mask]

    # Use 80% of normal for training, 20% + all fraud for testing
    n_train = int(len(X_normal) * 0.8)
    X_train = X_normal[:n_train]
    X_test_normal = X_normal[n_train:]
    X_test = np.vstack([X_test_normal, X_fraud])
    y_test = np.hstack([np.zeros(len(X_test_normal)), np.ones(len(X_fraud))])

    print(f"  Training on {len(X_train):,} legitimate transactions")
    print(f"  Testing on {len(X_test_normal):,} legitimate + {len(X_fraud):,} fraud")

    # ── PyTorch DataLoader ──
    train_tensor = torch.FloatTensor(X_train)
    train_dataset = TensorDataset(train_tensor, train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    # ── Model ──
    input_dim = X_train.shape[1]
    model = FraudAutoencoder(input_dim)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # ── Train ──
    epochs = 30
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_x, _ in train_loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  Loss: {avg_loss:.6f}")

    # ── Evaluate: Compute reconstruction error ──
    model.eval()
    with torch.no_grad():
        test_tensor = torch.FloatTensor(X_test)
        reconstructed = model(test_tensor).numpy()
        recon_errors = np.mean((X_test - reconstructed) ** 2, axis=1)

    # Find optimal threshold using percentile of training reconstruction errors
    with torch.no_grad():
        train_recon = model(train_tensor).numpy()
        train_errors = np.mean((X_train - train_recon) ** 2, axis=1)

    threshold = np.percentile(train_errors, 97)  # top 3% considered anomalous
    print(f"\n  Anomaly threshold (97th percentile): {threshold:.6f}")

    y_pred = (recon_errors > threshold).astype(int)
    roc = roc_auc_score(y_test, recon_errors)
    recall = (y_pred[y_test == 1]).sum() / max((y_test == 1).sum(), 1)

    print(f"  ROC-AUC: {roc:.4f}")
    print(f"  Fraud Recall: {recall:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

    # ── Save Artifacts ──
    # Save model state dict + architecture info
    model_artifact = {
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "threshold": threshold,
    }
    with open(os.path.join(SAVE_DIR, "fraud_model.pkl"), "wb") as f:
        pickle.dump(model_artifact, f)
    with open(os.path.join(SAVE_DIR, "fraud_pipeline.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(SAVE_DIR, "fraud_features.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)
    with open(os.path.join(SAVE_DIR, "fraud_training_defaults.pkl"), "wb") as f:
        pickle.dump(training_defaults, f)

    # ── Save training distributions for drift detection ──
    try:
        from ingestion.drift_detector import save_training_distributions
        X_train_df = pd.DataFrame(X_train, columns=feature_cols)
        save_training_distributions(X_train_df, "fraud")
        print("  [OK] Training distributions saved for drift detection")
    except Exception as e:
        print(f"  [WARN] Could not save distributions: {e}")

    print(f"\n  [OK] All fraud detection artifacts saved to {SAVE_DIR}")
    print("=" * 60)
    return roc


if __name__ == "__main__":
    train()
