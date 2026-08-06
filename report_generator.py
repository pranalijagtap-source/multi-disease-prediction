"""
PDF Health Report Generator
Builds a purple-themed PDF summarizing all completed disease risk predictions.
"""

import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT

PURPLE = colors.HexColor("#7C3AED")
PURPLE_DARK = colors.HexColor("#5B21B6")
PURPLE_LIGHT = colors.HexColor("#EDE9FE")
GREEN = colors.HexColor("#16A34A")
AMBER = colors.HexColor("#D97706")
RED = colors.HexColor("#DC2626")

SPECIALIST_MAP = {
    "diabetes": "Endocrinologist",
    "heart": "Cardiologist",
    "liver": "Hepatologist / Gastroenterologist",
    "kidney": "Nephrologist",
}


def _risk_label_color(proba):
    if proba < 0.3:
        return "Low Risk", GREEN
    elif proba < 0.6:
        return "Moderate Risk", AMBER
    else:
        return "High Risk", RED


def generate_health_report(patient_info, results, output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    os.makedirs(output_dir, exist_ok=True)
    filename = f"health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    filepath = os.path.join(output_dir, filename)

    doc = SimpleDocTemplate(filepath, pagesize=A4,
                             topMargin=20 * mm, bottomMargin=20 * mm,
                             leftMargin=18 * mm, rightMargin=18 * mm)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("TitleStyle", parent=styles["Title"],
                                  textColor=PURPLE_DARK, fontSize=20, spaceAfter=4)
    subtitle_style = ParagraphStyle("SubtitleStyle", parent=styles["Normal"],
                                     textColor=colors.grey, fontSize=10, spaceAfter=14)
    section_style = ParagraphStyle("SectionStyle", parent=styles["Heading2"],
                                    textColor=PURPLE_DARK, fontSize=13, spaceBefore=14, spaceAfter=6)
    body_style = ParagraphStyle("BodyStyle", parent=styles["Normal"], fontSize=10, leading=14)
    disclaimer_style = ParagraphStyle("DisclaimerStyle", parent=styles["Normal"],
                                       fontSize=8, textColor=colors.grey, leading=11)

    elements = []

    # Header
    elements.append(Paragraph("AI-Powered Multi-Disease Prediction — Health Report", title_style))
    elements.append(Paragraph(
        f"Generated on {datetime.now().strftime('%d %B %Y, %I:%M %p')}", subtitle_style))
    elements.append(HRFlowable(width="100%", color=PURPLE, thickness=1.2))
    elements.append(Spacer(1, 10))

    # Patient info table
    elements.append(Paragraph("Patient Information", section_style))
    patient_table_data = [
        ["Name", patient_info.get("name") or "—"],
        ["Age", str(patient_info.get("age") or "—")],
        ["Gender", patient_info.get("gender") or "—"],
    ]
    t = Table(patient_table_data, colWidths=[40 * mm, 120 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PURPLE_LIGHT),
        ("TEXTCOLOR", (0, 0), (0, -1), PURPLE_DARK),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 10))

    # Results section
    elements.append(Paragraph("Risk Prediction Summary", section_style))
    results_data = [["Condition", "Risk Level", "Probability", "Tested On"]]
    row_colors = []
    for disease, res in results.items():
        label, color = _risk_label_color(res["probability"])
        results_data.append([
            disease.capitalize(), label, f"{res['probability']*100:.1f}%", res["timestamp"]
        ])
        row_colors.append(color)

    rt = Table(results_data, colWidths=[40 * mm, 40 * mm, 35 * mm, 45 * mm])
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), PURPLE_DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ]
    for i, c in enumerate(row_colors, start=1):
        style_cmds.append(("TEXTCOLOR", (1, i), (1, i), c))
    rt.setStyle(TableStyle(style_cmds))
    elements.append(rt)
    elements.append(Spacer(1, 12))

    # Top contributing factors per disease
    elements.append(Paragraph("Key Contributing Factors", section_style))
    for disease, res in results.items():
        elements.append(Paragraph(f"<b>{disease.capitalize()}</b>", body_style))
        sorted_contrib = sorted(res["contributions"].items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        factor_lines = []
        for feat, val in sorted_contrib:
            direction = "increases" if val > 0 else "decreases"
            factor_lines.append(f"• {feat} {direction} predicted risk")
        elements.append(Paragraph("<br/>".join(factor_lines), body_style))
        elements.append(Spacer(1, 6))

    # Specialist recommendations
    high_risk = [(d, r) for d, r in results.items() if r["probability"] >= 0.5]
    if high_risk:
        elements.append(Paragraph("Recommended Specialist Consultation", section_style))
        for disease, res in high_risk:
            elements.append(Paragraph(
                f"• {SPECIALIST_MAP.get(disease, 'General Physician')} — "
                f"for {disease} risk ({res['probability']*100:.1f}%)", body_style))
        elements.append(Spacer(1, 10))

    # Disclaimer
    elements.append(Spacer(1, 8))
    elements.append(HRFlowable(width="100%", color=colors.HexColor("#D1D5DB"), thickness=0.7))
    elements.append(Spacer(1, 6))
    elements.append(Paragraph(
        "<b>Disclaimer:</b> This report is generated by an academic machine learning project "
        "and is intended for educational demonstration purposes only. It is not a certified "
        "medical diagnosis. Predictions are based on statistical patterns learned from public "
        "clinical datasets and may not reflect your actual health status. Please consult a "
        "qualified healthcare professional for accurate diagnosis and treatment.",
        disclaimer_style))

    doc.build(elements)
    return filepath
