"""
pdf_generator.py
-----------------
Generates a professional downloadable PDF Risk Report for any customer.
Uses fpdf2 with proper Unicode sanitization — 100% local, no cloud dependency.
"""

import os
import unicodedata
from datetime import datetime
from fpdf import FPDF


def safe(text: str) -> str:
    """
    Convert any string to a Helvetica-safe (latin-1) string.
    Replaces common Unicode symbols with ASCII equivalents,
    then strips anything remaining outside latin-1.
    """
    replacements = {
        "↑": "(+)", "↓": "(-)", "→": "->", "←": "<-",
        "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
        "\u2014": "--", "\u2013": "-", "\u2022": "*",
        "✅": "[OK]", "🚨": "[!!]", "⚠️": "[!]",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    # Final pass: drop anything not encodable in latin-1
    return text.encode("latin-1", errors="ignore").decode("latin-1")


class RiskReport(FPDF):
    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=15)
        self.add_page()

    def header(self):
        self.set_fill_color(15, 20, 40)
        self.rect(0, 0, 210, 30, "F")
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(102, 126, 234)
        self.set_y(8)
        self.cell(0, 10, "Enterprise Risk Intelligence Engine", align="C")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(160, 160, 180)
        self.set_y(18)
        self.cell(0, 8, "Confidential Risk Assessment Report", align="C")
        self.ln(20)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Page {self.page_no()}", align="C")

    def section_title(self, title: str):
        self.set_fill_color(30, 35, 60)
        self.set_text_color(102, 126, 234)
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 10, safe(f"  {title}"), fill=True, ln=True)
        self.ln(2)

    def risk_badge(self, label: str, value: str, risk_level: str):
        colors = {
            "HIGH":   (255, 71, 87),
            "MEDIUM": (255, 165, 2),
            "LOW":    (46, 213, 115),
        }
        r, g, b = colors.get(risk_level.upper(), (100, 100, 100))
        self.set_fill_color(r, g, b)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11)
        self.cell(90, 12, safe(f"  {label}"), fill=True)
        self.cell(100, 12, safe(f"{value}  ({risk_level})"), fill=True, ln=True)
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def key_value_row(self, key: str, value: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(80, 80, 80)
        self.cell(70, 8, safe(str(key)))
        self.set_font("Helvetica", "", 10)
        self.set_text_color(20, 20, 20)
        self.cell(120, 8, safe(str(value)), ln=True)

    def risk_factor_row(self, rank: int, feature: str, direction: str, impact: float):
        feature   = safe(str(feature))
        direction = safe(str(direction))
        self.set_font("Helvetica", "", 10)
        color = (220, 53, 69) if any(x in direction for x in ["Increases", "[+]", "(+)"]) else (40, 167, 69)
        self.set_text_color(*color)
        self.cell(10, 8, f"{rank}.")
        self.set_text_color(20, 20, 20)
        self.cell(80, 8, feature)
        self.set_text_color(*color)
        self.cell(70, 8, direction)
        self.set_text_color(20, 20, 20)
        self.cell(30, 8, f"{impact:.4f}", ln=True)


def generate_risk_report(
    customer_data: dict,
    churn_score: float,
    credit_risk_score: float,
    fraud_flags: int,
    churn_factors: list,
    credit_factors: list,
    output_path: str = None,
) -> bytes:
    """
    Generate a full PDF risk report and return as bytes (for Streamlit download).
    """
    pdf = RiskReport()
    pdf.set_margins(15, 35, 15)

    # Customer Info
    pdf.section_title("Customer Profile")
    for k, v in customer_data.items():
        pdf.key_value_row(k.replace("_", " ").title(), str(v))
    pdf.ln(5)

    # Risk Scores
    pdf.section_title("Risk Assessment Summary")
    churn_level  = "HIGH" if churn_score >= 0.7 else ("MEDIUM" if churn_score >= 0.4 else "LOW")
    credit_level = "HIGH" if credit_risk_score >= 0.7 else ("MEDIUM" if credit_risk_score >= 0.4 else "LOW")
    fraud_level  = "HIGH" if fraud_flags > 0 else "LOW"

    pdf.risk_badge("Churn Probability",   f"{churn_score*100:.1f}%",       churn_level)
    pdf.risk_badge("Credit Default Risk", f"{credit_risk_score*100:.1f}%", credit_level)
    pdf.risk_badge("Fraud Transactions",  f"{fraud_flags} flagged",         fraud_level)
    pdf.ln(5)

    # SHAP Churn Factors
    if churn_factors:
        pdf.section_title("Top Churn Risk Drivers (SHAP)")
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(10, 8, "#")
        pdf.cell(80, 8, "Feature")
        pdf.cell(70, 8, "Direction")
        pdf.cell(30, 8, "SHAP Impact", ln=True)
        pdf.set_draw_color(200, 200, 200)
        pdf.line(15, pdf.get_y(), 195, pdf.get_y())
        pdf.ln(1)
        for i, f in enumerate(churn_factors, 1):
            pdf.risk_factor_row(i, f.get("feature", ""), f.get("direction", ""), f.get("impact", 0.0))
        pdf.ln(5)

    # SHAP Credit Factors
    if credit_factors:
        pdf.section_title("Top Credit Risk Drivers (SHAP)")
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(10, 8, "#")
        pdf.cell(80, 8, "Feature")
        pdf.cell(70, 8, "Direction")
        pdf.cell(30, 8, "SHAP Impact", ln=True)
        pdf.line(15, pdf.get_y(), 195, pdf.get_y())
        pdf.ln(1)
        for i, f in enumerate(credit_factors, 1):
            pdf.risk_factor_row(i, f.get("feature", ""), f.get("direction", ""), f.get("impact", 0.0))
        pdf.ln(5)

    # Recommendations
    pdf.section_title("Automated Recommendations")
    recs = []
    if churn_level == "HIGH":
        recs.append("* Initiate retention campaign -- offer loyalty discount or contract upgrade.")
    if credit_level in ["HIGH", "MEDIUM"]:
        recs.append("* Flag account for credit review. Consider reducing credit limit.")
    if fraud_flags > 0:
        recs.append(f"* {fraud_flags} anomalous transaction(s) detected -- manual review recommended.")
    if not recs:
        recs.append("* No immediate actions required. Customer is low-risk across all dimensions.")

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)
    for rec in recs:
        pdf.cell(0, 9, safe(rec), ln=True)

    pdf_bytes = pdf.output()
    if output_path:
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)
    return bytes(pdf_bytes)


def generate_batch_risk_report(
    df_out,
    model_type: str,
    chart_path: str,
    output_path: str = None
) -> bytes:
    """
    Generate a PDF risk report for batch upload results.
    """
    pdf = RiskReport()
    pdf.set_margins(15, 35, 15)

    # 1. Summary Metrics
    pdf.section_title(f"Batch Risk Assessment: {model_type.title().replace('_', ' ')}")
    total_records = len(df_out)
    pdf.key_value_row("Total Records Analyzed:", f"{total_records:,}")
    
    if model_type == "fraud":
        n_fraud = int(df_out["Fraud_Flag"].sum())
        n_legit = total_records - n_fraud
        pdf.key_value_row("Legitimate Transactions:", f"{n_legit:,}")
        pdf.key_value_row("Fraudulent Transactions:", f"{n_fraud:,}")
        fraud_rate = (n_fraud / max(total_records, 1)) * 100
        pdf.key_value_row("Overall Fraud Rate:", f"{fraud_rate:.2f}%")
        pdf.ln(5)
        pdf.risk_badge("Fraud Alert Level", f"{n_fraud} flagged", "HIGH" if n_fraud > 0 else "LOW")
    else:
        high = int((df_out["Risk_Level"] == "HIGH").sum())
        med = int((df_out["Risk_Level"] == "MEDIUM").sum())
        low = int((df_out["Risk_Level"] == "LOW").sum())
        pdf.key_value_row("High Risk Customers:", f"{high:,}")
        pdf.key_value_row("Medium Risk Customers:", f"{med:,}")
        pdf.key_value_row("Low Risk Customers:", f"{low:,}")
        pdf.ln(5)
        overall = "HIGH" if high > (total_records * 0.1) else ("MEDIUM" if high > 0 else "LOW")
        pdf.risk_badge("Portfolio Risk Exposure", f"{high} high-risk profiles", overall)

    pdf.ln(10)
    
    # 2. Visualization
    pdf.section_title("Risk Distribution Analysis")
    if os.path.exists(chart_path):
        # Insert image centered
        pdf.image(chart_path, x=15, w=180)
    else:
        pdf.cell(0, 10, "Distribution chart could not be loaded.", ln=True)
        
    pdf.ln(10)
    
    # 3. Top High-Risk Entities
    pdf.section_title("Top 10 Highest Risk Entities")
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(15, 8, "Rank")
    if model_type == "fraud":
        pdf.cell(90, 8, "Transaction Amount")
        pdf.cell(75, 8, "Anomaly Score", ln=True)
    else:
        # Try to find an identifier column, else use index
        id_col = None
        for col in df_out.columns:
            if "id" in col.lower():
                id_col = col
                break
        id_header = id_col if id_col else "Record Index"
        pdf.cell(90, 8, safe(id_header))
        pdf.cell(75, 8, "Risk Score", ln=True)

    pdf.set_draw_color(200, 200, 200)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(1)
    
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 30, 30)
    
    if model_type == "fraud":
        top_10 = df_out.sort_values("Anomaly_Score", ascending=False).head(10)
        for i, (_, row) in enumerate(top_10.iterrows(), 1):
            pdf.cell(15, 8, str(i))
            amt = safe(str(row.get("Amount", "N/A")))
            pdf.cell(90, 8, f"${amt}")
            pdf.cell(75, 8, f"{row.get('Anomaly_Score', 0.0):.4f}", ln=True)
    else:
        top_10 = df_out.sort_values("Risk_Score", ascending=False).head(10)
        for i, (idx, row) in enumerate(top_10.iterrows(), 1):
            pdf.cell(15, 8, str(i))
            id_val = str(row[id_col]) if id_col else str(idx)
            pdf.cell(90, 8, safe(id_val))
            pdf.cell(75, 8, f"{row.get('Risk_Score', 0.0):.2f}%", ln=True)

    pdf_bytes = pdf.output()
    if output_path:
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)
    return bytes(pdf_bytes)
