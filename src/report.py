"""Builds the downloadable PDF report with ReportLab.

On purpose the report has NO day-by-day survival figures and no line graph (project guide's request).
It shows a pie chart of survival versus death over the study's follow-up period instead."""
import io
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .config import BINARY_LABELS, FIELD_INFO
from .extras import describe, urgent_symptoms

NAVY, BLUE, RED, GREY = "#0e2f4a", "#25628d", "#c8423b", "#566878"
ORDER = ["age", "sex", "smoking", "ejection_fraction", "serum_creatinine", "serum_sodium",
         "creatinine_phosphokinase", "platelets", "anaemia", "diabetes", "high_blood_pressure"]
GROUP_TEXT = {"High": "highest-risk third", "Moderate": "middle third", "Low": "lowest-risk third"}
DISCLAIMER = ("This report gives statistical estimates from a model trained on 299 patients. It has not been clinically "
              "validated, it does not diagnose any condition, and it does not replace a doctor’s advice.")


def safe(text) -> str:
    """Standard PDF fonts only cover Latin letters, so other scripts become '?'. Also escapes markup."""
    return escape(str(text).encode("cp1252", "replace").decode("cp1252"))


def label_of(key):
    return FIELD_INFO[key][0] if key in FIELD_INFO else BINARY_LABELS[key]


def format_value(key, v):
    if key == "sex":
        return "Male" if v == 1 else "Female"
    if key in BINARY_LABELS:
        return "Yes" if v == 1 else "No"
    return f"{v:,.2f}".rstrip("0").rstrip(".") + f" {FIELD_INFO[key][1]}"


def pie_drawing(survive: float) -> Drawing:
    d = Drawing(440, 180)
    pie = Pie()
    pie.x, pie.y, pie.width, pie.height = 30, 15, 150, 150
    pie.data = [survive, 1 - survive]
    pie.startAngle, pie.direction = 90, "clockwise"
    pie.slices[0].fillColor, pie.slices[1].fillColor = colors.HexColor(BLUE), colors.HexColor(RED)
    pie.slices.strokeColor, pie.slices.strokeWidth = colors.white, 1.5
    d.add(pie)
    legend = Legend()
    legend.x, legend.y, legend.fontName, legend.fontSize, legend.dxTextSpace = 215, 110, "Helvetica", 10, 6
    legend.colorNamePairs = [(colors.HexColor(BLUE), f"Estimated to survive: {survive * 100:.1f}%"),
                             (colors.HexColor(RED), f"Estimated death: {(1 - survive) * 100:.1f}%")]
    d.add(legend)
    return d


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(GREY))
    canvas.drawString(20 * mm, 11 * mm, "CardioSurvFormer · statistical estimate, not a diagnosis")
    canvas.drawRightString(190 * mm, 11 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_report(res: dict, guidance: str) -> bytes:
    """`res` is the result stored by the app: pred, explain, clean, patient, extras and optionally doctors."""
    p, clean, extras = res["pred"], res["clean"], res.get("extras", {})
    survive = p["horizons"]["hybrid"][250]       # end of the study follow-up window (never printed as a number of days)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=colors.HexColor("#17252f"))
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=12, textColor=colors.HexColor(GREY))
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=colors.HexColor(NAVY))
    h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=17,
                        textColor=colors.HexColor(NAVY), spaceBefore=12, spaceAfter=5)

    def grid(rows, widths, header=None):
        data = ([header] if header else []) + [[Paragraph(safe(c), body) for c in r] for r in rows]
        if header:
            data[0] = [Paragraph(f"<b>{safe(c)}</b>", body) for c in header]
        t = Table(data, colWidths=widths)
        style = [("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e2ea")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9f0f5")))
        t.setStyle(TableStyle(style))
        return t

    story = [Paragraph("CardioSurvFormer", h1), Paragraph("Heart failure risk report", body),
             Paragraph(f"Generated on {datetime.now(timezone.utc):%d %B %Y, %H:%M} UTC", small), Spacer(1, 8)]

    urgent = urgent_symptoms(extras)
    if urgent:
        box = Table([[Paragraph(f"<b>Get medical help straight away.</b> You reported: {safe(', '.join(urgent))}. "
                                "These symptoms need urgent medical care whatever this report says.", body)]], colWidths=[170 * mm])
        box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, colors.HexColor(RED)),
                                 ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdf1f0")),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story += [box, Spacer(1, 6)]

    if res.get("age_note"):
        note = Table([[Paragraph("<b>Age outside the study range.</b> " + safe(res["age_note"]), body)]], colWidths=[170 * mm])
        note.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#8A4B00")),
                                  ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff4e6")),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story += [note, Spacer(1, 6)]

    patient_rows = [["Name", res["patient"].get("name") or "Not given"]]
    patient_rows += [[l, t] for l, t in describe(extras) if l not in ("Symptoms reported", "City or area")]
    story += [Paragraph("Patient", h2), grid(patient_rows, [55 * mm, 115 * mm])]

    story.append(KeepTogether([Paragraph("Result", h2),
              Paragraph(f"Risk group: <b>{safe(p['risk_group'])}</b>. This record falls in the "
                        f"{GROUP_TEXT[p['risk_group']]} of the past patients in the study, judged by their results. "
                        "It is a comparison with those study patients, not a medical grading.", body),
              Spacer(1, 4), pie_drawing(survive),
              Paragraph("The pie chart shows the model’s estimate of the chance of survival compared with the chance of death over "
                        "the follow-up period of the study it was trained on (roughly the first eight months after assessment). "
                        "It is based on records of past heart-failure patients.", small)]))

    vals = sorted(res["explain"]["values"].items(), key=lambda kv: -abs(kv[1]))[:6]
    story += [Paragraph("Main factors in this estimate", h2),
              grid([[label_of(k), format_value(k, clean[k]), "Raised the risk estimate" if v > 0 else "Lowered the risk estimate"]
                    for k, v in vals], [65 * mm, 45 * mm, 60 * mm], header=["Factor", "Value", "Effect"]),
              Paragraph("These are the results that mattered most for this estimate. They do not show what causes the outcome.", small),
              Paragraph("Values used by the model", h2),
              grid([[label_of(k), format_value(k, clean[k])] for k in ORDER], [85 * mm, 85 * mm], header=["Measurement", "Value"])]

    if extras.get("symptoms"):
        story += [Paragraph("Symptoms reported", h2), Paragraph(safe(", ".join(extras["symptoms"])), body),
                  Paragraph("Symptoms were not used by the prediction model.", small)]

    doctors = res.get("doctors") or []
    if doctors:
        story.append(Paragraph("Cardiology clinics and hospitals found near you", h2))
        for d in doctors:
            line = [d["kind"]] + ([f"{d['distance_km']} km away"] if d.get("distance_km") is not None else []) + [d.get("address", "")]
            story.append(Paragraph(f"<b>{safe(d['name'])}</b><br/>{safe(' · '.join(x for x in line if x))}", body))
            story.append(Spacer(1, 4))
        story.append(Paragraph("Found with Geoapify using OpenStreetMap data, which can be incomplete. This is a search result, not a "
                               "recommendation. Please check qualifications and book through the clinic. Map data © OpenStreetMap contributors.", small))

    story += [Paragraph("Next steps", h2), Paragraph(safe(guidance), body),
              Paragraph("Please talk through these results with a doctor. Healthy habits such as balanced food, suitable activity and "
                        "not smoking support treatment but do not replace it. Seek immediate medical care for chest pain, severe "
                        "difficulty breathing, fainting or other sudden serious symptoms.", body),
              Spacer(1, 10), Paragraph(DISCLAIMER, small)]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
                      title="CardioSurvFormer report", author="CardioSurvFormer").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
