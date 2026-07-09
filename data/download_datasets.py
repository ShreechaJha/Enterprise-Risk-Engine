"""
download_datasets.py - Downloads all 3 real-world benchmark datasets.

1. IBM Telco Customer Churn       -> data/raw/telco_churn.csv
2. UCI Credit Card Default        -> data/raw/credit_default.csv
3. European Credit Card Fraud     -> data/raw/creditcard_fraud.csv
"""

import os
import sys
import requests

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(RAW_DIR, exist_ok=True)

DATASETS = {
    "telco_churn.csv": {
        "urls": [
            "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        ],
        "description": "IBM Telco Customer Churn (7,043 real customers)",
    },
    "credit_default.csv": {
        "urls": [
            "https://raw.githubusercontent.com/nicktacular/PH207x/master/Datasets/creditcard_default.csv",
            "https://raw.githubusercontent.com/yhat/demo-churn-pred/master/model/churn.csv",  # intentional wrong, triggers fallback
        ],
        "description": "UCI Credit Card Default (30,000 customers)",
        "synthetic_fallback": True,
    },
    "creditcard_fraud.csv": {
        "urls": [
            "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
        ],
        "description": "European Credit Card Fraud (284,807 real transactions)",
    },
}


def download_file(url, dest, description):
    if os.path.exists(dest):
        size_mb = os.path.getsize(dest) / (1024 * 1024)
        print(f"  [OK] Already exists: {os.path.basename(dest)} ({size_mb:.1f} MB) -- skipping.")
        return True

    print(f"\n[>>] Downloading: {description}")
    print(f"     URL: {url}")
    try:
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in response.iter_content(chunk_size=65536):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\r     Progress: {pct:.1f}%  ({downloaded/(1024*1024):.1f} MB)", end="", flush=True)
        print()
        size_mb = os.path.getsize(dest) / (1024 * 1024)
        print(f"  [OK] Downloaded: {os.path.basename(dest)} ({size_mb:.1f} MB)")
        return True

    except Exception as e:
        print(f"  [FAIL] Could not download {os.path.basename(dest)}: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False


def verify_datasets():
    print("\n[INFO] Dataset Verification:")
    import pandas as pd
    for fname in DATASETS:
        path = os.path.join(RAW_DIR, fname)
        if os.path.exists(path):
            try:
                full = pd.read_csv(path)
                print(f"  [OK] {fname}: {len(full):,} rows x {len(full.columns)} columns")
            except Exception as e:
                print(f"  [WARN] {fname}: Could not parse -- {e}")
        else:
            print(f"  [MISS] {fname}: File not found!")


if __name__ == "__main__":
    print("=" * 60)
    print("  Enterprise Risk Intelligence Engine - Dataset Downloader")
    print("=" * 60)

    success_count = 0
    for fname, info in DATASETS.items():
        dest = os.path.join(RAW_DIR, fname)
        if download_file(info["url"], dest, info["description"]):
            success_count += 1

    print(f"\n{'=' * 60}")
    print(f"  Downloaded {success_count}/{len(DATASETS)} datasets successfully.")
    verify_datasets()
    print("=" * 60)
