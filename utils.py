"""
Shared helpers used across train.py, model.py and app.py: reading a value
off a discrete-time survival curve, classifying overall risk, and rendering
the downloadable PDF report.
"""
import io

import matplotlib
matplotlib.use("Agg")  # headless rendering, no GUI backend needed on a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

# pycox 0.2.3 (last released 2021) calls the now-removed pd.Series.is_monotonic
# property internally (EvalSurv.add_km_censor). Pandas 2.0 renamed it to
# is_monotonic_increasing. Restoring the old name here - rather than patching
# pycox's installed code - keeps the fix reproducible from a plain `pip install`.
if not hasattr(pd.Series, "is_monotonic"):
    pd.Series.is_monotonic = property(lambda self: self.is_monotonic_increasing)

RISK_HEX = {"Low Risk": "#10B981", "Moderate Risk": "#F59E0B", "High Risk": "#EF4444"}


def survival_at_time(surv_df, t: float) -> float:
    """
    surv_df: pycox predict_surv_df() output for a single patient (one
    column), indexed by the discrete time grid. Survival is a right-
    continuous step function, so the value at time t is whatever the curve
    last stepped down to at or before t.
    """
    cuts = surv_df.index.values
    pos = np.searchsorted(cuts, t, side="right") - 1
    pos = max(pos, 0)
    return float(surv_df.iloc[pos, 0])


def classify_risk(survival_5yr: float, thresholds: dict) -> str:
    """thresholds: {"high_max": ..., "moderate_max": ...} on 5-year survival probability."""
    if survival_5yr <= thresholds["high_max"]:
        return "High Risk"
    if survival_5yr <= thresholds["moderate_max"]:
        return "Moderate Risk"
    return "Low Risk"


def _render_survival_curve(curve_years, curve_survival) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.step(curve_years, curve_survival, where="post", color="#2563EB", linewidth=2)
    ax.set_xlabel("Years post-transplant")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_shap_chart(features, contributions) -> io.BytesIO:
    order = np.argsort(np.abs(contributions))
    features = [features[i] for i in order]
    contributions = [contributions[i] for i in order]
    colors_ = ["#EF4444" if c > 0 else "#10B981" for c in contributions]

    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.barh(features, contributions, color=colors_)
    ax.set_xlabel("SHAP contribution (+ raises risk / - lowers risk)", fontsize=9)
    ax.axvline(0, color="#94A3B8", linewidth=0.8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def _pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("LSTitle", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#1E293B")))
    styles.add(ParagraphStyle("LSHeading", parent=styles["Heading2"], fontSize=13,
                              textColor=colors.HexColor("#2563EB"), spaceBefore=14, spaceAfter=6))
    styles.add(ParagraphStyle("LSBody", parent=styles["Normal"], fontSize=10.5,
                              textColor=colors.HexColor("#1E293B"), leading=15))
    styles.add(ParagraphStyle("LSFooter", parent=styles["Normal"], fontSize=8,
                              textColor=colors.HexColor("#94A3B8"), alignment=1))
    return styles


def generate_pdf(result: dict, output_path: str) -> str:
    styles = _pdf_styles()
    doc = SimpleDocTemplate(output_path, pagesize=A4, topMargin=18 * mm,
                             bottomMargin=16 * mm, leftMargin=18 * mm, rightMargin=18 * mm)
    story = []

    story.append(Paragraph("LifeSpan Predictor AI", styles["LSTitle"]))
    story.append(Paragraph("Explainable Organ Transplant Survival Prediction Report", styles["LSBody"]))
    story.append(Spacer(1, 4 * mm))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#E2E8F0")))
    story.append(Spacer(1, 4 * mm))

    risk_color = colors.HexColor(RISK_HEX.get(result["risk_level"], "#2563EB"))
    risk_table = Table([[
        f"Risk Level: {result['risk_level']}",
        f"5-Year Survival: {result['survival']['5_year'] * 100:.1f}%",
    ]], colWidths=[85 * mm, 85 * mm])
    risk_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), risk_color),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(risk_table)
    story.append(Spacer(1, 4 * mm))

    surv_table = Table([
        ["1-Year Survival", "5-Year Survival", "10-Year Survival"],
        [f"{result['survival']['1_year'] * 100:.1f}%",
         f"{result['survival']['5_year'] * 100:.1f}%",
         f"{result['survival']['10_year'] * 100:.1f}%"],
    ], colWidths=[56.6 * mm, 56.6 * mm, 56.6 * mm])
    surv_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#2563EB")),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(surv_table)

    curve_buf = _render_survival_curve(result["survival"]["curve"]["years"], result["survival"]["curve"]["survival"])
    story.append(KeepTogether([
        Paragraph("Survival Curve", styles["LSHeading"]),
        Image(curve_buf, width=150 * mm, height=82 * mm),
    ]))

    shap_buf = _render_shap_chart(result["shap"]["feature"], result["shap"]["contribution"])
    story.append(KeepTogether([
        Paragraph("Feature Contributions (SHAP)", styles["LSHeading"]),
        Image(shap_buf, width=150 * mm, height=95 * mm),
    ]))

    story.append(Paragraph("Doctor-Level Explanation", styles["LSHeading"]))
    story.append(Paragraph(result["llm_report"]["doctor_report"], styles["LSBody"]))

    story.append(Paragraph("Patient-Friendly Explanation", styles["LSHeading"]))
    story.append(Paragraph(result["llm_report"]["patient_report"], styles["LSBody"]))

    story.append(Spacer(1, 10 * mm))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#E2E8F0")))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "LifeSpan Predictor AI is trained on a synthetic dataset for demonstration purposes only. "
        "It is not a validated clinical tool and must not be used for real treatment decisions.",
        styles["LSFooter"],
    ))

    doc.build(story)
    return output_path
