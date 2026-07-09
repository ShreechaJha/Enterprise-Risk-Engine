"""
ingestion/auto_mapper.py
-------------------------
Semantic Auto-Mapper v2: Uses TF-IDF Vectorization + Cosine Similarity
for blazing-fast column matching, and KNN Imputation for intelligent
missing-data handling. No manual schema configuration required.
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.impute import KNNImputer


# ─── Canonical concept definitions ───────────────────────────────
# Each key is the model's expected column name.
# Each value is a list of known aliases / semantic synonyms.

CHURN_ALIASES = {
    "customerID":       ["customerid", "customer_id", "cust_id", "account_no", "account_id", "client_id", "id"],
    "gender":           ["gender", "sex", "male_female"],
    "SeniorCitizen":    ["seniorcitizen", "senior_citizen", "is_senior", "senior", "elderly"],
    "Partner":          ["partner", "has_partner", "married", "spouse"],
    "Dependents":       ["dependents", "has_dependents", "children", "kids"],
    "tenure":           ["tenure", "months_with_us", "months_active", "account_age", "duration", "loyalty_months", "time_with_company"],
    "PhoneService":     ["phoneservice", "phone_service", "has_phone", "phone"],
    "MultipleLines":    ["multiplelines", "multiple_lines", "multi_line", "extra_lines"],
    "InternetService":  ["internetservice", "internet_service", "internet", "broadband", "connection_type", "net_service", "home_internet"],
    "OnlineSecurity":   ["onlinesecurity", "online_security", "cyber_protect", "security_addon", "net_security"],
    "OnlineBackup":     ["onlinebackup", "online_backup", "cloud_backup", "backup_service"],
    "DeviceProtection": ["deviceprotection", "device_protection", "device_insurance", "gadget_protect"],
    "TechSupport":      ["techsupport", "tech_support", "it_helpdesk", "support_plan", "technical_support"],
    "StreamingTV":      ["streamingtv", "streaming_tv", "tv_streaming", "live_tv"],
    "StreamingMovies":  ["streamingmovies", "streaming_movies", "movie_streaming", "video_on_demand"],
    "Contract":         ["contract", "plan_type", "contract_type", "subscription_type", "plan", "agreement", "agreement_type"],
    "PaperlessBilling": ["paperlessbilling", "paperless_billing", "ebilling", "digital_billing"],
    "PaymentMethod":    ["paymentmethod", "payment_method", "billing_type", "pay_method", "payment_type"],
    "MonthlyCharges":   ["monthlycharges", "monthly_charges", "recurring_charge", "monthly_fee", "monthly_bill", "monthly_amount", "monthly_cost", "monthly_subscription_fee"],
    "TotalCharges":     ["totalcharges", "total_charges", "lifetime_value", "total_revenue", "cumulative_charges", "total_spend", "total_amount", "total_billed_amount"],
    "Churn":            ["churn", "left_company", "churned", "is_churn", "attrition", "cancelled", "left", "exited"],
}

CREDIT_ALIASES = {
    "ID":                           ["id", "customer_id", "client_id", "account_id", "cust_id"],
    "LIMIT_BAL":                    ["limit_bal", "credit_limit", "credit_line", "max_credit", "limit", "balance_limit"],
    "SEX":                          ["sex", "gender", "male_female"],
    "EDUCATION":                    ["education", "education_level", "edu", "degree", "qualification"],
    "MARRIAGE":                     ["marriage", "marital_status", "married", "marital"],
    "AGE":                          ["age", "customer_age", "years_old", "cust_age"],
    "PAY_0":                        ["pay_0", "pay_status", "repayment_status_sep", "payment_sept"],
    "PAY_2":                        ["pay_2", "repayment_status_aug", "payment_aug"],
    "PAY_3":                        ["pay_3", "repayment_status_jul", "payment_jul"],
    "PAY_4":                        ["pay_4", "repayment_status_jun", "payment_jun"],
    "PAY_5":                        ["pay_5", "repayment_status_may", "payment_may"],
    "PAY_6":                        ["pay_6", "repayment_status_apr", "payment_apr"],
    "BILL_AMT1":                    ["bill_amt1", "bill_amount", "bill_sep", "bill_amount_1", "last_bill"],
    "BILL_AMT2":                    ["bill_amt2", "bill_aug", "bill_amount_2"],
    "BILL_AMT3":                    ["bill_amt3", "bill_jul", "bill_amount_3"],
    "BILL_AMT4":                    ["bill_amt4", "bill_jun", "bill_amount_4"],
    "BILL_AMT5":                    ["bill_amt5", "bill_may", "bill_amount_5"],
    "BILL_AMT6":                    ["bill_amt6", "bill_apr", "bill_amount_6"],
    "PAY_AMT1":                     ["pay_amt1", "payment_amount", "pay_sep", "pay_amount_1", "last_payment"],
    "PAY_AMT2":                     ["pay_amt2", "pay_aug", "pay_amount_2"],
    "PAY_AMT3":                     ["pay_amt3", "pay_jul", "pay_amount_3"],
    "PAY_AMT4":                     ["pay_amt4", "pay_jun", "pay_amount_4"],
    "PAY_AMT5":                     ["pay_amt5", "pay_may", "pay_amount_5"],
    "PAY_AMT6":                     ["pay_amt6", "pay_apr", "pay_amount_6"],
    "default.payment.next.month":   ["default", "defaulted", "default_payment", "is_default", "will_default", "credit_default"],
}

FRAUD_ALIASES = {
    "Time":   ["time", "seconds", "elapsed_time", "timestamp_sec"],
    "Amount": ["amount", "transaction_amount", "txn_amount", "value", "amt", "transaction_value"],
    "Class":  ["class", "is_fraud", "fraud", "fraud_flag", "label", "fraudulent"],
}
# V1-V28 are PCA components — no meaningful aliases, matched by pattern
for i in range(1, 29):
    FRAUD_ALIASES[f"V{i}"] = [f"v{i}", f"pca_{i}", f"component_{i}", f"feature_{i}"]


def _normalize(col_name: str) -> str:
    """Lowercase, strip whitespace, replace spaces/hyphens with underscores."""
    return re.sub(r"[\s\-]+", "_", col_name.strip().lower())


def _tokenize_column_name(name: str) -> str:
    """
    Break a column name into space-separated tokens for TF-IDF.
    E.g., 'MonthlyCharges' -> 'monthly charges'
          'total_billed_amount' -> 'total billed amount'
    """
    # Insert space before uppercase letters (camelCase splitting)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    # Replace underscores, hyphens, dots with spaces
    s = re.sub(r"[_\-\.]+", " ", s)
    return s.strip().lower()


def auto_map_columns(uploaded_columns: list, model_type: str, threshold: float = 0.55) -> dict:
    """
    Automatically map uploaded CSV columns to model-expected feature names
    using TF-IDF Vectorization + Cosine Similarity for O(1) matrix matching.

    Args:
        uploaded_columns: List of column names from the uploaded CSV.
        model_type: One of 'churn', 'credit', 'fraud'.
        threshold: Minimum cosine similarity score for matching (0.0-1.0).

    Returns:
        dict: {model_expected_col: uploaded_col} for all matched columns.
    """
    alias_map = {
        "churn":  CHURN_ALIASES,
        "credit": CREDIT_ALIASES,
        "fraud":  FRAUD_ALIASES,
    }
    aliases = alias_map.get(model_type, {})

    # ── Phase 1: Exact match (fast path) ──
    norm_uploaded = {_normalize(c): c for c in uploaded_columns}
    mapping = {}
    used_uploaded = set()
    remaining_model_cols = {}

    for model_col, known_aliases in aliases.items():
        matched = False
        for alias in known_aliases:
            norm_alias = _normalize(alias)
            if norm_alias in norm_uploaded and norm_uploaded[norm_alias] not in used_uploaded:
                mapping[model_col] = norm_uploaded[norm_alias]
                used_uploaded.add(norm_uploaded[norm_alias])
                matched = True
                break
        if not matched:
            remaining_model_cols[model_col] = known_aliases

    # ── Phase 2: TF-IDF Vectorized fuzzy matching for unmatched columns ──
    if remaining_model_cols:
        remaining_uploaded = [c for c in uploaded_columns if c not in used_uploaded]

        if remaining_uploaded:
            # Build corpus: each model feature's aliases as a single document,
            # plus each uploaded column as a document
            model_keys = list(remaining_model_cols.keys())
            model_docs = []
            for mk in model_keys:
                # Combine all aliases into one document string
                alias_tokens = " ".join([_tokenize_column_name(a) for a in remaining_model_cols[mk]])
                model_docs.append(alias_tokens)

            upload_docs = [_tokenize_column_name(c) for c in remaining_uploaded]

            # Combine all documents into one corpus
            all_docs = model_docs + upload_docs

            # Vectorize with character n-grams for robust partial matching
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            tfidf_matrix = vectorizer.fit_transform(all_docs)

            # Split back into model vectors and upload vectors
            model_vectors = tfidf_matrix[:len(model_docs)]
            upload_vectors = tfidf_matrix[len(model_docs):]

            # Compute cosine similarity matrix (model_features x uploaded_columns)
            sim_matrix = cosine_similarity(model_vectors, upload_vectors)

            # Greedy assignment: pick the highest similarity pairs first
            used_upload_idx = set()
            # Flatten and sort all (model_idx, upload_idx) pairs by score descending
            pairs = []
            for mi in range(sim_matrix.shape[0]):
                for ui in range(sim_matrix.shape[1]):
                    pairs.append((sim_matrix[mi, ui], mi, ui))
            pairs.sort(reverse=True, key=lambda x: x[0])

            for score, mi, ui in pairs:
                if score < threshold:
                    break
                if mi in {p[1] for p in pairs if p[1] in mapping} or ui in used_upload_idx:
                    continue
                model_key = model_keys[mi]
                if model_key in mapping:
                    continue
                mapping[model_key] = remaining_uploaded[ui]
                used_uploaded.add(remaining_uploaded[ui])
                used_upload_idx.add(ui)

    return mapping


def apply_mapping(df, mapping: dict, expected_features: list, fill_defaults: dict = None):
    """
    Apply column mapping and return a DataFrame with exactly the expected features.
    Uses KNN Imputation for intelligent missing-data handling when possible,
    falls back to training defaults for completely absent columns.

    Args:
        df: Uploaded DataFrame.
        mapping: {model_col: uploaded_col} from auto_map_columns.
        expected_features: List of feature names the model expects.
        fill_defaults: {feature_name: default_value} for imputation.

    Returns:
        DataFrame with columns == expected_features
    """
    if fill_defaults is None:
        fill_defaults = {}

    result = pd.DataFrame(index=df.index)
    numeric_cols = []
    completely_missing_cols = []

    for feat in expected_features:
        if feat in mapping and mapping[feat] in df.columns:
            col_data = df[mapping[feat]].copy()
            # Auto-convert currency strings ("$50.00") to float
            if col_data.dtype == object:
                cleaned = col_data.astype(str).str.replace(r"[\$,]", "", regex=True).str.strip()
                try:
                    converted = pd.to_numeric(cleaned, errors="coerce")
                    # If more than half converted successfully, use numeric version
                    if converted.notna().sum() > len(converted) * 0.5:
                        col_data = converted
                except Exception:
                    pass
            result[feat] = col_data

            # Track which numeric columns have NaN gaps (partial data)
            if result[feat].dtype in [np.float64, np.int64, float, int]:
                if result[feat].isna().any():
                    numeric_cols.append(feat)
        else:
            # Column is completely missing — mark for default fill
            result[feat] = fill_defaults.get(feat, 0)
            completely_missing_cols.append(feat)

    # ── KNN Imputation for partial NaN gaps in numeric columns ──
    # Only apply if we have enough data rows and numeric columns with gaps
    numeric_features_in_result = result.select_dtypes(include=[np.number]).columns.tolist()
    has_nans = result[numeric_features_in_result].isna().any().any() if numeric_features_in_result else False

    if has_nans and len(result) >= 5 and len(numeric_features_in_result) >= 2:
        try:
            knn = KNNImputer(n_neighbors=min(5, len(result) - 1), weights="distance")
            numeric_df = result[numeric_features_in_result]
            imputed = knn.fit_transform(numeric_df)
            result[numeric_features_in_result] = imputed
        except Exception:
            # Fallback to simple fill if KNN fails
            result = result.fillna(0)
    else:
        # Simple fill for small datasets or no numeric gaps
        result = result.fillna(0)

    return result


def get_mapping_report(mapping: dict, uploaded_columns: list, model_type: str) -> dict:
    """
    Generate a human-readable report of what was mapped and what was missed.
    """
    alias_map = {
        "churn":  CHURN_ALIASES,
        "credit": CREDIT_ALIASES,
        "fraud":  FRAUD_ALIASES,
    }
    aliases = alias_map.get(model_type, {})

    mapped = {k: v for k, v in mapping.items()}
    unmapped_model = [k for k in aliases if k not in mapping]
    unmapped_upload = [c for c in uploaded_columns if c not in mapping.values()]

    return {
        "mapped_count": len(mapped),
        "total_expected": len(aliases),
        "mapped": mapped,
        "unmapped_model_features": unmapped_model,
        "unused_uploaded_columns": unmapped_upload,
        "coverage_pct": round(len(mapped) / max(len(aliases), 1) * 100, 1),
    }
