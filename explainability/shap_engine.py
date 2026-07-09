"""
shap_engine.py
--------------
Centralized SHAP explainability engine for all 3 models.
Returns matplotlib figures that can be embedded in the Streamlit dashboard.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


def explain_lgbm(model, X_input: pd.DataFrame, feature_names: list, plot_type: str = "waterfall"):
    """
    Generate SHAP explanation for a LightGBM prediction.

    Args:
        model:        Trained LightGBM model
        X_input:      Single-row DataFrame of features (already scaled)
        feature_names: List of feature names
        plot_type:    'waterfall' or 'bar'

    Returns:
        matplotlib Figure
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer(X_input)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    if plot_type == "waterfall":
        shap.plots.waterfall(shap_values[0], max_display=12, show=False)
    else:
        shap.plots.bar(shap_values[0], max_display=12, show=False)

    plt.tight_layout()
    return fig


def explain_lgbm_summary(model, X_test: pd.DataFrame, max_display: int = 15):
    """
    Global SHAP summary (beeswarm) plot for model-level insights.
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, max_display=max_display, show=False)
    plt.tight_layout()
    return fig


def get_top_risk_factors(model, X_input: pd.DataFrame, n: int = 5) -> list:
    """
    Returns top-N risk driving factors as a list of (feature, impact, direction) tuples.
    Used for the PDF report and dashboard cards.
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer(X_input)
    sv          = shap_values[0].values
    features    = shap_values[0].feature_names

    # Sort by absolute impact
    sorted_idx = np.argsort(np.abs(sv))[::-1][:n]
    factors = []
    for idx in sorted_idx:
        impact    = float(sv[idx])
        direction = "[+] Increases Risk" if impact > 0 else "[-] Decreases Risk"
        factors.append({
            "feature":   features[idx],
            "impact":    abs(impact),
            "direction": direction,
            "raw_value": float(X_input.iloc[0][features[idx]]),
        })
    return factors
