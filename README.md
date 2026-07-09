# Enterprise Risk Engine: ML-Powered Prediction & Mitigation Platform

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-green)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Click%20Here-success?style=for-the-badge&logo=streamlit)](https://enterprise-risk-engine-i3zbesy3djlcamdwt266zf.streamlit.app/)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success)

## 📌 Overview
The **Enterprise Risk Engine** is an end-to-end Machine Learning Engineering (MLE) platform designed to predict, explain, and mitigate business-critical risks. 

Unlike standard "Jupyter Notebook" models, this engine simulates a true enterprise deployment. It handles messy real-world data constraints by employing an **O(1) Vectorized Semantic Auto-Mapper** for dynamic schema ingestion, **KNN Imputation** for sparse data handling, and an automated **Data Drift Detection** system to monitor model health in production.

It currently supports three core risk domains:
1.  **Customer Churn Prediction** (LightGBM)
2.  **Credit Default Risk** (LightGBM)
3.  **Financial Fraud Detection** (PyTorch Autoencoder - Unsupervised Anomaly Detection)

## ✨ Enterprise-Grade Features

*   **⚡ Vectorized Semantic Auto-Mapper:** Upload a CSV with *any* column names. A TF-IDF vectorizer combined with a Cosine Similarity Matrix instantly Maps your client's messy schema to the model's expected features via O(1) matrix multiplication. No manual configuration required.
*   **🧠 Intelligent Missing Data Imputation:** In production, data is rarely perfect. The engine detects missing numeric columns and applies a K-Nearest Neighbors (KNN) Imputer—calculating a highly personalized, mathematically accurate fill value based on the 5 most similar entities in the batch.
*   **📉 Automated Data Drift Detection:** Detects "Model Staleness" before it causes financial damage. During batch scoring, the system calculates the Population Stability Index (PSI) of the incoming data against the original training distribution. If drift exceeds 0.25, the system throws a "Significant Drift" alert.
*   **🔗 Smart Relational Ingestion:** Automatically detects when a user uploads multiple relational CSVs (e.g., Demographics and Billing) and intelligently performs a SQL-style Outer Join using fuzzy string matching on foreign keys.
*   **📊 SHAP Explainability:** "Black box" AI isn't acceptable in finance. The engine uses SHAP (SHapley Additive exPlanations) to break down *exactly* why an entity was flagged as high risk (e.g., "Tenure is too low, Monthly Charges are too high").
*   **📄 Automated PDF Reporting:** One-click generation of professional, downloadable PDF Risk Reports containing SHAP waterfall charts, risk mitigation strategies, and batch summary statistics using `fpdf2`.

## 🏗️ Architecture
```
Enterprise_Risk_Engine/
│
├── dashboard/                 # Streamlit UI & Orchestration
│   └── app.py                 # Main entry point
│
├── ingestion/                 # Data Pipeline & Transformation
│   ├── auto_mapper.py         # TF-IDF Schema Mapping & KNN Imputation
│   ├── smart_combiner.py      # Multi-CSV Relational Fusion
│   └── drift_detector.py      # PSI Data Drift Analysis
│
├── models/                    # Model Training Scripts
│   ├── train_churn.py         # LightGBM Classifier
│   ├── train_credit_risk.py   # LightGBM Classifier
│   ├── train_autoencoder.py   # PyTorch Unsupervised Anomaly Detection
│   └── saved/                 # Serialized .pkl artifacts and distributions
│
├── explainability/            # Model Interpretation
│   └── shap_engine.py         # SHAP value generation & plotting
│
└── reports/                   # Output Generation
    └── pdf_generator.py       # Automated PDF report compiler
```

## 🚀 Installation & Setup

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/Enterprise_Risk_Engine.git
cd Enterprise_Risk_Engine
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Train the Models (Generate Artifacts)**
Before running the dashboard, you must train the models locally to generate the `.pkl` state dictionaries and drift distribution files.
```bash
python models/train_churn.py
python models/train_credit_risk.py
python models/train_autoencoder.py
```

**4. Launch the Dashboard**
```bash
streamlit run dashboard/app.py
```

## 📈 Datasets Used
*   **Customer Churn:** IBM Telco Customer Churn dataset (7,043 records).
*   **Credit Default:** Default of Credit Card Clients Dataset, Taiwan (30,000 records).
*   **Fraud Detection:** Kaggle Credit Card Fraud Detection dataset (284,807 transactions). Imbalanced learning handled via PyTorch reconstruction error thresholding (97th percentile).

## 🛡️ License
This project is licensed under the MIT License.
