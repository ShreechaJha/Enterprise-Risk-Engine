"""
ingestion/smart_combiner.py
----------------------------
Intelligent Multi-CSV Fusion Engine.
Automatically determines how to combine multiple uploaded CSVs:
  - Row-wise concatenation (appending) if schemas overlap significantly
  - Column-wise merging (SQL JOIN) if schemas differ and a shared key exists
"""

import re
import pandas as pd
import numpy as np
from difflib import SequenceMatcher


def _normalize(col: str) -> str:
    """Lowercase, strip, replace spaces/hyphens with underscores."""
    return re.sub(r"[\s\-]+", "_", col.strip().lower())


def _col_similarity(cols_a: list, cols_b: list) -> float:
    """
    Compute the Jaccard similarity between two sets of normalized column names.
    Returns 0.0 (completely different) to 1.0 (identical schemas).
    """
    set_a = {_normalize(c) for c in cols_a}
    set_b = {_normalize(c) for c in cols_b}
    if not set_a and not set_b:
        return 1.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def _find_join_key(cols_a: list, cols_b: list, threshold: float = 0.7) -> tuple:
    """
    Find the best candidate join key between two DataFrames by fuzzy-matching
    column names that look like identifiers (contain 'id', 'key', 'account', etc.).

    Returns: (col_from_a, col_from_b) or (None, None) if no match found.
    """
    id_keywords = ["id", "key", "account", "customer", "user", "client", "cust", "acct", "uid"]

    # Candidates: columns whose normalized name contains an ID-like keyword
    candidates_a = [c for c in cols_a if any(kw in _normalize(c) for kw in id_keywords)]
    candidates_b = [c for c in cols_b if any(kw in _normalize(c) for kw in id_keywords)]

    # If no ID-like columns found, try all columns
    if not candidates_a:
        candidates_a = cols_a
    if not candidates_b:
        candidates_b = cols_b

    best_pair = (None, None)
    best_score = 0.0

    for ca in candidates_a:
        for cb in candidates_b:
            score = SequenceMatcher(None, _normalize(ca), _normalize(cb)).ratio()
            if score > best_score:
                best_score = score
                best_pair = (ca, cb)

    if best_score >= threshold:
        return best_pair
    return (None, None)


def smart_combine(dataframes: list, filenames: list = None) -> tuple:
    """
    Intelligently combine multiple DataFrames.

    Args:
        dataframes: List of pandas DataFrames to combine.
        filenames:  Optional list of filenames (for reporting).

    Returns:
        (combined_df, report_dict)
        report_dict contains:
          - strategy: 'append' | 'join' | 'single' | 'mixed'
          - details: human-readable explanation
          - file_count: number of files combined
          - final_shape: (rows, cols) of combined result
    """
    if filenames is None:
        filenames = [f"File_{i+1}" for i in range(len(dataframes))]

    if len(dataframes) == 0:
        return pd.DataFrame(), {"strategy": "empty", "details": "No files provided.", "file_count": 0, "final_shape": (0, 0)}

    if len(dataframes) == 1:
        df = dataframes[0]
        return df, {
            "strategy": "single",
            "details": f"Single file loaded: {filenames[0]} ({len(df):,} rows x {len(df.columns)} cols)",
            "file_count": 1,
            "final_shape": df.shape,
        }

    # ── Determine strategy by comparing all pairs ──
    # Use the first file as reference
    ref_cols = list(dataframes[0].columns)
    similarities = []
    for i in range(1, len(dataframes)):
        sim = _col_similarity(ref_cols, list(dataframes[i].columns))
        similarities.append(sim)

    avg_similarity = np.mean(similarities)

    # ── Strategy 1: Row-wise Append (similar schemas, >60% overlap) ──
    if avg_similarity >= 0.6:
        # Concatenate all DataFrames vertically
        combined = pd.concat(dataframes, ignore_index=True, sort=False)
        details_parts = [f"  - {filenames[i]}: {len(dataframes[i]):,} rows" for i in range(len(dataframes))]
        details = (
            f"Row-wise Concatenation (Schema Similarity: {avg_similarity:.0%})\n"
            f"Files appended vertically:\n" + "\n".join(details_parts) +
            f"\nCombined: {len(combined):,} total rows x {len(combined.columns)} columns"
        )
        return combined, {
            "strategy": "append",
            "details": details,
            "file_count": len(dataframes),
            "final_shape": combined.shape,
            "similarity": round(avg_similarity, 3),
        }

    # ── Strategy 2: Column-wise JOIN (different schemas) ──
    # Try to find a common join key between pairs
    combined = dataframes[0].copy()
    join_log = [f"  - Base: {filenames[0]} ({len(dataframes[0]):,} rows x {len(dataframes[0].columns)} cols)"]
    join_success = True

    for i in range(1, len(dataframes)):
        key_left, key_right = _find_join_key(list(combined.columns), list(dataframes[i].columns))

        if key_left and key_right:
            # Ensure both key columns are strings for clean merging
            combined[key_left] = combined[key_left].astype(str).str.strip()
            df_right = dataframes[i].copy()
            df_right[key_right] = df_right[key_right].astype(str).str.strip()

            # Drop duplicate columns that already exist (except the key)
            overlapping = set(combined.columns) & set(df_right.columns) - {key_left, key_right}
            if overlapping:
                df_right = df_right.drop(columns=list(overlapping), errors="ignore")

            # Perform outer join to keep all records
            if key_left == key_right:
                combined = combined.merge(df_right, on=key_left, how="outer")
            else:
                combined = combined.merge(df_right, left_on=key_left, right_on=key_right, how="outer")
                # Drop the duplicate key column from the right
                if key_right in combined.columns and key_left in combined.columns and key_right != key_left:
                    combined = combined.drop(columns=[key_right], errors="ignore")

            join_log.append(f"  - Joined: {filenames[i]} on '{key_left}' = '{key_right}' ({len(dataframes[i]):,} rows)")
        else:
            # No join key found; fall back to appending
            combined = pd.concat([combined, dataframes[i]], ignore_index=True, sort=False)
            join_log.append(f"  - Appended: {filenames[i]} (no common join key found, {len(dataframes[i]):,} rows)")
            join_success = False

    strategy = "join" if join_success else "mixed"
    details = (
        f"{'Column-wise JOIN' if join_success else 'Mixed (JOIN + Append)'} "
        f"(Schema Similarity: {avg_similarity:.0%})\n" + "\n".join(join_log) +
        f"\nCombined: {len(combined):,} rows x {len(combined.columns)} columns"
    )

    return combined, {
        "strategy": strategy,
        "details": details,
        "file_count": len(dataframes),
        "final_shape": combined.shape,
        "similarity": round(avg_similarity, 3),
    }
