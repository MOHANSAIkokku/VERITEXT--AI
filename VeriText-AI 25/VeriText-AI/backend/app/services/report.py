"""PDF report generation with ReportLab (built in memory, nothing written to disk)."""
from __future__ import annotations

import io
from datetime import datetime
from typing import Dict
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#0f1b3d")
BLUE = colors.HexColor("#3b6cf6")
PURPLE = colors.HexColor("#7c5cf0")
GREY = colors.HexColor("#5b6478")
LIGHT = colors.HexColor("#eef2fb")

MAX_REPORT_SENTENCES = 250
LIMITATIONS = [
    "AI-text detectors are probabilistic. Results are model estimates, not proof of authorship.",
    "False positives (human text flagged as AI) and false negatives (AI text missed) both occur.",
    "Accuracy drops for short texts, edited or paraphrased AI text, translated text and mixed-origin documents.",
    "The model was trained on ChatGPT-style answers and may perform differently on other AI systems or domains.",
    "Sentence-level scores use only a single sentence of context and are less reliable than the document score.",
    "Do not use this report as the sole basis for academic or disciplinary decisions.",
]


def _fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return iso or "-"


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 10 * mm, "VeriText AI - model estimate, not proof of authorship")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_report(data: Dict) -> bytes:
    """Build a PDF from an AnalysisResponse-shaped dict (sentence list may be missing)."""
    base = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=base["Title"], textColor=NAVY, fontSize=22, alignment=0, spaceAfter=2)
    sub = ParagraphStyle("sub", parent=base["Normal"], textColor=GREY, fontSize=10)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], textColor=BLUE, fontSize=13, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("body", parent=base["Normal"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)

    pred = data.get("prediction") or {}
    doc_info = data.get("document") or {}
    stats = data.get("statistics") or {}
    sentences = data.get("sentence_analysis") or []

    buf = io.BytesIO()
    pdf = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
        title="VeriText AI Analysis Report", author="VeriText AI",
    )
    story = [
        Paragraph("VeriText AI", h1),
        Paragraph("AI-Generated Text Detection Report", sub),
        Spacer(1, 8),
    ]

    def kv_table(rows, col0=55 * mm):
        t = Table([[Paragraph(f"<b>{escape(str(k))}</b>", body), Paragraph(escape(str(v)), body)] for k, v in rows],
                  colWidths=[col0, 175 * mm - col0])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), LIGHT),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5dbea")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    story.append(kv_table([
        ("Project", "VeriText AI"),
        ("Analysis date/time", _fmt_time(data.get("analyzed_at", ""))),
        ("Document", doc_info.get("filename") or "Pasted text"),
        ("Analysis ID", data.get("analysis_id") or "-"),
    ]))

    story.append(Paragraph("Overall result (model estimate)", h2))
    story.append(kv_table([
        ("Classification", pred.get("classification", "-")),
        ("AI-generated probability", f"{pred.get('ai_probability', 0):.1f}%"),
        ("Human-written probability", f"{pred.get('human_probability', 0):.1f}%"),
        ("Model certainty", f"{pred.get('confidence', 0):.1f}%"
                            + (f" ({pred['confidence_level']})" if pred.get("confidence_level") else "")),
        ("Chunks analysed", pred.get("chunks_analyzed", "-")),
        ("Aggregation", pred.get("aggregation", "-")),
        ("Model", (data.get("detector") or {}).get("name", "-")),
    ]))

    story.append(Paragraph("Text statistics", h2))
    story.append(kv_table([
        ("Total words", stats.get("total_words", doc_info.get("word_count", "-"))),
        ("Total characters", stats.get("total_characters", doc_info.get("character_count", "-"))),
        ("Total sentences", stats.get("total_sentences", doc_info.get("sentence_count", "-"))),
        ("Average sentence length", f"{stats['average_sentence_length']} words" if "average_sentence_length" in stats else "-"),
        ("Paragraph count", stats.get("paragraph_count", "-")),
    ]))

    if data.get("summary"):
        story.append(Paragraph("Summary", h2))
        story.append(Paragraph(escape(data["summary"]), body))

    story.append(Paragraph("Sentence-level results", h2))
    if sentences:
        shown = sentences[:MAX_REPORT_SENTENCES]
        rows = [[Paragraph("<b>#</b>", small), Paragraph("<b>Sentence</b>", small),
                 Paragraph("<b>AI %</b>", small), Paragraph("<b>Class</b>", small)]]
        for s in shown:
            text = s.get("sentence", "")
            text = text if len(text) <= 260 else text[:257] + "..."
            note = "" if s.get("reliable", True) else " (short)"
            rows.append([
                Paragraph(str(s.get("index", 0) + 1), small),
                Paragraph(escape(text), small),
                Paragraph(f"{s.get('ai_probability', 0):.1f}", small),
                Paragraph(escape(s.get("classification", "") + note), small),
            ])
        table = Table(rows, colWidths=[9 * mm, 112 * mm, 16 * mm, 38 * mm], repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d5dbea")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]
        for i, s in enumerate(shown, start=1):
            ai = s.get("ai_probability", 0)
            if ai >= 60:
                style.append(("BACKGROUND", (2, i), (2, i), colors.HexColor("#ffe1e1")))
            elif ai <= 40:
                style.append(("BACKGROUND", (2, i), (2, i), colors.HexColor("#ddf5e6")))
            else:
                style.append(("BACKGROUND", (2, i), (2, i), colors.HexColor("#fff3d6")))
        table.setStyle(TableStyle(style))
        story.append(table)
        if len(sentences) > len(shown):
            story.append(Paragraph(f"Showing the first {len(shown)} of {len(sentences)} sentences.", small))
    else:
        story.append(Paragraph(
            "Sentence-level results are not stored in history (submitted text is never saved), "
            "so they are unavailable for this report. Re-run the analysis to generate them.", body))

    story.append(Paragraph("Detection limitations", h2))
    for item in LIMITATIONS:
        story.append(Paragraph("&bull; " + escape(item), body))
    story.append(Spacer(1, 6))
    story.append(Paragraph(escape(data.get("disclaimer", "")), small))

    pdf.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
